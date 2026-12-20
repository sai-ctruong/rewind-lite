"""Áp dụng kết quả review của MỘT người lên file nhãn (file gốc không bị ghi đè).

Khác với `label_review merge` (đòi >= 2 reviewer độc lập và ghi "Independent human
review"), module này ghi đúng sự thật: chỉ một người xem lại, nên KHÔNG có kappa
giữa người với người. Mỗi nhãn được ghi rõ ai review, bằng cách nào, và có khác
với bản tiền kiểm của AI hay không.

Quy tắc áp dụng cho từng dòng review:
  OK  -> giữ nhãn, ghi người review.
  SUA -> thay câu truy vấn và/hoặc khoảng thời gian bằng bản người sửa.
  SAI -> loại khỏi file nhãn (vẫn còn trong log); nhãn sai không được đo.
  trống + có câu/khoảng sửa -> coi là SUA (người đã sửa nhưng quên chọn kết luận).
  trống + không có gì       -> giữ OK mặc định, nhưng KHÔNG ghi là đã được người
                               review: giữ nguyên thông tin review cũ và đánh dấu
                               human_review.status = "not_reviewed_default_ok".

Đầu ra: file nhãn mới, file nhãn vắng mặt mới, log CSV 90 dòng, summary JSON.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import date
from pathlib import Path
from typing import Mapping, Sequence

from evaluation.label_review import (VERDICTS, ReviewError, ensure_utf8_output,
                                     format_windows, parse_windows, read_csv,
                                     write_csv)

DEFAULT_INDEPENDENCE_NOTE = "chưa xác nhận"

LOG_FIELDS = [
    "query_id", "kind", "split", "video_id", "category",
    "original_query", "original_windows",
    "human_verdict", "applied_verdict", "human_reviewed",
    "applied_query", "applied_windows", "outcome", "human_note",
    "ai_verdict", "ai_note", "disagrees_with_ai", "needs_recheck",
    "recheck_reason", "translation_stale",
]


def _field(row: Mapping, name: str) -> str:
    """Đọc cột `name` hoặc cột có tiền tố (vd. `huy_verdict`)."""
    if name in row:
        return (row[name] or "").strip()
    for key, value in row.items():
        if key.endswith("_" + name) and not key.startswith("ai_"):
            return (value or "").strip()
    return ""


def _first_upper(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:]


def _review_method(reviewer: str, independence_note: str) -> str:
    return (f"Một thành viên ({reviewer}) xem lại video bằng công cụ review ngoại "
            "tuyến (artifacts/review/review_tool.html); không phải review kép độc "
            "lập nên không có kappa giữa người với người. Độc lập với bản tiền "
            f"kiểm AI: {independence_note}.")


def _decide(row: Mapping, qid: str) -> tuple[str, str, bool]:
    """-> (kết luận người chọn, kết luận áp dụng, người đã review thật hay không)."""
    raw = _field(row, "verdict").upper()
    if raw and raw not in VERDICTS:
        raise ReviewError(f"{qid}: kết luận {raw!r} không hợp lệ; dùng {'/'.join(VERDICTS)}")
    if raw:
        return raw, raw, True
    if _field(row, "fixed_query") or _field(row, "fixed_windows"):
        return "", "SUA", True
    return "", "OK", False


def apply_single_review(labels: Sequence[Mapping], absent: Sequence[Mapping],
                        review_rows: Sequence[Mapping], *, reviewer: str,
                        reviewed_at: str,
                        independence_note: str = DEFAULT_INDEPENDENCE_NOTE,
                        ai_rows: Sequence[Mapping] = (),
                        recheck: Sequence[Mapping] = ()) -> dict:
    by_id: dict[str, Mapping] = {}
    for row in review_rows:
        qid = row.get("query_id", "")
        if qid in by_id:
            raise ReviewError(f"{qid}: xuất hiện hai lần trong file review")
        by_id[qid] = row
    known = {row["query_id"] for row in (*labels, *absent)}
    missing, extra = sorted(known - by_id.keys()), sorted(by_id.keys() - known)
    if missing or extra:
        raise ReviewError(f"file review không khớp nhãn; thiếu {missing}, thừa {extra}")

    ai = {row["query_id"]: row for row in ai_rows}
    rechecks = {row["query_id"]: row.get("reason", "") for row in recheck}
    method = _review_method(reviewer, independence_note)

    out_labels: list[dict] = []
    out_absent: list[dict] = []
    log: list[dict] = []
    for kind, rows, sink in (("present", labels, out_labels), ("absent", absent, out_absent)):
        for label in rows:
            qid = label["query_id"]
            review = by_id[qid]
            raw, applied, human = _decide(review, qid)
            fixed_query = _first_upper(_field(review, "fixed_query"))
            fixed_windows = parse_windows(_field(review, "fixed_windows"), query_id=qid)
            if kind == "absent" and fixed_windows:
                raise ReviewError(f"{qid}: nhãn vắng mặt không được có khoảng thời gian")

            new = copy.deepcopy(dict(label))
            old_query = label["query"]
            old_windows = [list(w) for w in label.get("time_windows", [])]
            if applied == "SUA":
                if fixed_query:
                    new["query"] = fixed_query
                if fixed_windows:
                    new["time_windows"] = fixed_windows
            changed = (new["query"] != old_query
                       or [list(w) for w in new.get("time_windows", [])] != old_windows)

            ai_verdict = _field(ai.get(qid, {}), "ai_verdict")
            disagrees = (applied != ai_verdict) if (ai_verdict and human) else None
            needs_recheck = qid in rechecks
            if human:
                new["previous_review"] = {"reviewer": label["reviewer"],
                                          "reviewed_at": label["reviewed_at"],
                                          "review_method": label["review_method"]}
                new["review_status"] = "verified"
                new["reviewer"] = f"{reviewer} (human review, single reviewer)"
                new["reviewed_at"] = reviewed_at
                new["review_method"] = method
            if changed:
                new["original_query"] = old_query
                if kind == "present":
                    new["original_time_windows"] = old_windows
            new["human_review"] = {
                "status": "reviewed" if human else "not_reviewed_default_ok",
                "reviewer": reviewer if human else None,
                "verdict": applied,
                "disagrees_with_ai_prereview": disagrees,
                "needs_recheck": needs_recheck,
                "recheck_reason": rechecks.get(qid, ""),
            }

            if applied == "SAI":
                outcome = "excluded"
            else:
                sink.append(new)
                outcome = "modified" if changed else "kept"
            log.append({
                "query_id": qid, "kind": kind, "split": label["split"],
                "video_id": label["video_id"], "category": label["category"],
                "original_query": old_query,
                "original_windows": format_windows(old_windows),
                "human_verdict": raw, "applied_verdict": applied,
                "human_reviewed": "yes" if human else "no",
                "applied_query": "" if applied == "SAI" else new["query"],
                "applied_windows": ("" if applied == "SAI"
                                    else format_windows(new.get("time_windows", []))),
                "outcome": outcome, "human_note": _field(review, "note"),
                "ai_verdict": ai_verdict, "ai_note": _field(ai.get(qid, {}), "ai_note"),
                "disagrees_with_ai": "" if disagrees is None else ("yes" if disagrees else "no"),
                "needs_recheck": "yes" if needs_recheck else "no",
                "recheck_reason": rechecks.get(qid, ""),
                "translation_stale": "yes" if (changed and new["query"] != old_query) else "no",
            })

    return {"labels": out_labels, "absent": out_absent, "log": log,
            "summary": _summarise(log, reviewer, reviewed_at, method)}


def _summarise(log: Sequence[Mapping], reviewer: str, reviewed_at: str,
               method: str) -> dict:
    def ids(predicate) -> list[str]:
        return [r["query_id"] for r in log if predicate(r)]

    per_split: dict[str, dict] = {}
    for split in sorted({r["split"] for r in log}):
        rows = [r for r in log if r["split"] == split]
        per_split[split] = {
            "n_input": len(rows),
            "n_present_kept": sum(r["kind"] == "present" and r["outcome"] != "excluded"
                                  for r in rows),
            "n_absent_kept": sum(r["kind"] == "absent" and r["outcome"] != "excluded"
                                 for r in rows),
            "n_modified": sum(r["outcome"] == "modified" for r in rows),
            "n_excluded": sum(r["outcome"] == "excluded" for r in rows),
            "n_not_human_reviewed": sum(r["human_reviewed"] == "no" for r in rows),
        }
    return {
        "reviewer": reviewer, "reviewed_at": reviewed_at, "method": method,
        "agreement_with_ai_is_not_inter_annotator_kappa": True,
        "per_split": per_split,
        "excluded": ids(lambda r: r["outcome"] == "excluded"),
        "modified": ids(lambda r: r["outcome"] == "modified"),
        "not_human_reviewed_default_ok": ids(lambda r: r["human_reviewed"] == "no"),
        "inferred_sua_from_fix": ids(lambda r: not r["human_verdict"]
                                     and r["human_reviewed"] == "yes"),
        "disagrees_with_ai": ids(lambda r: r["disagrees_with_ai"] == "yes"),
        "needs_recheck": ids(lambda r: r["needs_recheck"] == "yes"),
        "translation_stale": ids(lambda r: r["translation_stale"] == "yes"),
    }


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    ensure_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", type=Path, required=True,
                        help="CSV người review đã điền (cột *_verdict, *_fixed_query, ...)")
    parser.add_argument("--reviewer", required=True, help="tên người đã review thật")
    parser.add_argument("--reviewed-at", default=date.today().isoformat())
    parser.add_argument("--independence-note", default=DEFAULT_INDEPENDENCE_NOTE,
                        help="người review có độc lập với bản tiền kiểm AI không "
                             "(vd. 'có đối chiếu sau khi chấm')")
    parser.add_argument("--labels", type=Path,
                        default=Path("data/annotations/corpus_v3_labels.json"))
    parser.add_argument("--absent", type=Path,
                        default=Path("data/annotations/corpus_v3_absent.json"))
    parser.add_argument("--ai-prereview", type=Path)
    parser.add_argument("--recheck", type=Path, help="CSV query_id,reason")
    parser.add_argument("--out-labels", type=Path, default=Path(
        "data/annotations/corpus_v3_labels_single_review.json"))
    parser.add_argument("--out-absent", type=Path, default=Path(
        "data/annotations/corpus_v3_absent_single_review.json"))
    parser.add_argument("--out-log", type=Path, default=Path(
        "data/annotations/reviews/corpus_v3_review_log.csv"))
    parser.add_argument("--out-summary", type=Path, default=Path(
        "data/annotations/reviews/corpus_v3_review_summary.json"))
    args = parser.parse_args(argv)
    try:
        result = apply_single_review(
            _load(args.labels), _load(args.absent), read_csv(args.review),
            reviewer=args.reviewer, reviewed_at=args.reviewed_at,
            independence_note=args.independence_note,
            ai_rows=read_csv(args.ai_prereview) if args.ai_prereview else (),
            recheck=read_csv(args.recheck) if args.recheck else ())
    except ReviewError as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    _dump(args.out_labels, result["labels"])
    _dump(args.out_absent, result["absent"])
    write_csv(args.out_log, LOG_FIELDS, result["log"])
    _dump(args.out_summary, result["summary"])
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"nhãn dương: {len(result['labels'])} -> {args.out_labels}")
    print(f"nhãn vắng mặt: {len(result['absent'])} -> {args.out_absent}")
    print(f"log: {args.out_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
