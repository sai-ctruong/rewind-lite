"""Nhánh dịch Việt→Anh cho RQ1: dịch truy vấn MỘT lần, lưu file, benchmark chỉ đọc file.

Vì sao dịch trước rồi lưu file thay vì dịch lúc benchmark:
  * tái lập: cùng một bản dịch cho mọi lần chạy, ghi rõ model + revision + tham số;
  * kiểm soát chất lượng: thành viên đọc và sửa bản dịch (cột en_reviewed) để tách lỗi
    của bước dịch khỏi lỗi của bước tìm kiếm;
  * an toàn dữ liệu: nếu nhãn tiếng Việt đổi sau khi review, bản dịch cũ bị phát hiện
    là lỗi thời (StaleTranslationError) chứ không bị dùng nhầm.

    dịch        python -m evaluation.translate_queries translate
    xuất CSV    python -m evaluation.translate_queries export-csv
    nạp bản sửa python -m evaluation.translate_queries import-csv --csv <file>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from evaluation.label_review import ensure_utf8_output, read_csv, write_csv

# Helsinki-NLP/opus-mt-vi-en chỉ có trọng số .bin ở nhánh chính, mà torch 2.5.1 bị
# transformers từ chối nạp .bin (CVE-2025-32434). Dùng commit safetensors do bot chuyển
# đổi chính thức của Hugging Face (SFconvertbot, PR #3) và pin đúng commit để tái lập.
DEFAULT_MODEL = "Helsinki-NLP/opus-mt-vi-en"
DEFAULT_REVISION = "5611f34634b72de0608b1238a4e02845ca285f3e"
NUM_BEAMS = 4
MAX_LENGTH = 128
SCHEMA_VERSION = 1

FIELDS = {"en-machine": "en_machine", "en-reviewed": "en_reviewed"}
CSV_FIELDS = ["query_id", "split", "vi", "en_machine", "en_reviewed", "note"]


class StaleTranslationError(ValueError):
    """Bản dịch không còn khớp với nhãn hiện tại."""


def collect_queries(*label_sets: Sequence[Mapping]) -> dict[str, dict]:
    """query_id -> {vi, split}. query_id phải duy nhất giữa các tập nhãn."""
    out: dict[str, dict] = {}
    for rows in label_sets:
        for row in rows:
            qid = row["query_id"]
            if qid in out:
                raise ValueError(f"query_id trùng nhau giữa các tập nhãn: {qid}")
            out[qid] = {"vi": row["query"], "split": row["split"]}
    return out


def fingerprint(queries: Mapping[str, Mapping]) -> str:
    payload = json.dumps(sorted((qid, q["vi"]) for qid, q in queries.items()),
                         ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_translation_file(queries: Mapping[str, Mapping],
                           translate: Callable[[list[str]], list[str]], *,
                           meta: Mapping, existing: Mapping | None = None) -> dict:
    """Chỉ dịch câu mới hoặc câu có nội dung tiếng Việt đã đổi; giữ nguyên en_reviewed
    của câu không đổi, để không mất công sức sửa tay khi chạy lại."""
    old = (existing or {}).get("translations", {})
    entries: dict[str, dict] = {}
    pending: list[str] = []
    for qid, q in queries.items():
        prev = old.get(qid)
        if prev and prev.get("vi") == q["vi"] and prev.get("en_machine"):
            entries[qid] = {"vi": q["vi"], "split": q["split"],
                            "en_machine": prev["en_machine"],
                            "en_reviewed": prev.get("en_reviewed")}
        else:
            pending.append(qid)
    if pending:
        results = translate([queries[qid]["vi"] for qid in pending])
        if len(results) != len(pending):
            raise ValueError("số bản dịch trả về khác số câu đầu vào")
        for qid, text in zip(pending, results):
            text = (text or "").strip()
            if not text:
                raise ValueError(f"bản dịch rỗng cho {qid}")
            entries[qid] = {"vi": queries[qid]["vi"], "split": queries[qid]["split"],
                            "en_machine": text, "en_reviewed": None}
    # review_log là bằng chứng AI hay người đã soạn en_reviewed: không được mất khi dịch lại.
    return {"schema_version": SCHEMA_VERSION, "source_language": "vi",
            "target_language": "en", **meta, "n_translated_this_run": len(pending),
            "input_sha256": fingerprint(queries),
            "review_log": list((existing or {}).get("review_log", [])),
            "translations": entries}


def load_translations(path: Path, queries: Mapping[str, Mapping],
                      field: str) -> tuple[dict[str, str], dict]:
    """Trả (query_id -> câu tiếng Anh, thông tin nguồn). Báo lỗi rõ nếu lỗi thời.

    en-reviewed: dùng bản người sửa nếu có, câu chưa sửa lấy lại bản máy (ghi số lượng).
    """
    if field not in FIELDS:
        raise ValueError(f"nguồn truy vấn không hợp lệ: {field}")
    data = json.loads(path.read_text(encoding="utf-8"))
    table = data["translations"]
    out: dict[str, str] = {}
    n_reviewed = 0
    for qid, q in queries.items():
        entry = table.get(qid)
        if entry is None:
            raise StaleTranslationError(
                f"{qid}: chưa có bản dịch. Chạy lại: python -m evaluation.translate_queries translate")
        if entry["vi"] != q["vi"]:
            raise StaleTranslationError(
                f"{qid}: nhãn tiếng Việt đã đổi sau khi dịch. Chạy lại lệnh translate "
                "(bản en_reviewed của câu không đổi được giữ nguyên).")
        text = entry.get("en_machine")
        if field == "en-reviewed" and (entry.get("en_reviewed") or "").strip():
            text = entry["en_reviewed"].strip()
            n_reviewed += 1
        if not text:
            raise StaleTranslationError(f"{qid}: bản dịch rỗng")
        out[qid] = text
    info = {"source": field, "translations_file": str(path),
            "translations_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model": data.get("model"), "review_log": data.get("review_log", []),
            "n_queries": len(out),
            "n_reviewed_edits": n_reviewed if field == "en-reviewed" else 0}
    return out, info


def import_reviewed(data: dict, rows: Sequence[Mapping], *, reviewer: str | None = None,
                    reviewed_at: str | None = None) -> tuple[dict, int]:
    """Nạp cột en_reviewed từ CSV. Chỉ ghi đè khi người review thật sự điền khác bản máy.

    `reviewer` được ghi vào review_log để biết CHÍNH XÁC ai đã sửa (người hay AI).
    Không bao giờ ghi tên một người nếu người đó chưa thật sự đọc và sửa.
    """
    changed = 0
    for row in rows:
        qid = row.get("query_id")
        entry = data["translations"].get(qid)
        if entry is None:
            raise ValueError(f"query_id không có trong file dịch: {qid!r}")
        text = (row.get("en_reviewed") or "").strip()
        if text and text != entry["en_machine"]:
            if entry.get("en_reviewed") != text:
                changed += 1
            entry["en_reviewed"] = text
        elif not text:
            entry["en_reviewed"] = None
    if reviewer:
        data.setdefault("review_log", []).append({
            "reviewer": reviewer, "date": reviewed_at or date.today().isoformat(),
            "n_changed": changed})
    return data, changed


def make_marian_translator(model_id: str, revision: str, device: str,
                           batch_size: int = 16) -> Callable[[list[str]], list[str]]:
    import torch
    from transformers import MarianMTModel, MarianTokenizer

    tokenizer = MarianTokenizer.from_pretrained(model_id, revision=revision)
    model = MarianMTModel.from_pretrained(model_id, revision=revision).to(device).eval()

    def translate(texts: list[str]) -> list[str]:
        out: list[str] = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], return_tensors="pt",
                              padding=True, truncation=True, max_length=MAX_LENGTH)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad():
                generated = model.generate(**batch, num_beams=NUM_BEAMS,
                                           max_length=MAX_LENGTH)
            out.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        return out

    return translate


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_translate(args) -> int:
    queries = collect_queries(_load(args.labels), _load(args.absent))
    existing = _load(args.out) if args.out.exists() else None
    needs_model = existing is None or any(
        existing["translations"].get(q, {}).get("vi") != v["vi"]
        or not existing["translations"].get(q, {}).get("en_machine")
        for q, v in queries.items())
    if existing is not None and existing.get("model") != {
            "id": args.model, "revision": args.revision}:
        print("LỖI: file dịch hiện có dùng model/revision khác; đổi tên hoặc xóa nó "
              "nếu muốn dịch lại toàn bộ bằng model mới.", file=sys.stderr)
        return 2
    translate = (make_marian_translator(args.model, args.revision, args.device)
                 if needs_model else (lambda texts: []))
    meta = {"model": {"id": args.model, "revision": args.revision},
            "generation": {"num_beams": NUM_BEAMS, "max_length": MAX_LENGTH},
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    data = build_translation_file(queries, translate, meta=meta, existing=existing)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"{len(queries)} câu, dịch mới {data['n_translated_this_run']} -> {args.out}")
    return 0


def cmd_export_csv(args) -> int:
    data = _load(args.out)
    rows = [{"query_id": qid, "split": e["split"], "vi": e["vi"],
             "en_machine": e["en_machine"], "en_reviewed": e.get("en_reviewed") or "",
             "note": ""} for qid, e in data["translations"].items()]
    write_csv(args.csv, CSV_FIELDS, rows)
    print(f"{args.csv}: {len(rows)} dòng")
    return 0


def cmd_import_csv(args) -> int:
    data, changed = import_reviewed(_load(args.out), read_csv(args.csv),
                                    reviewer=args.reviewer, reviewed_at=args.reviewed_at)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"đã nạp {changed} bản dịch sửa tay -> {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path,
                        default=Path("data/annotations/corpus_v3_queries_en_single_review.json"))
    tr = sub.add_parser("translate", parents=[common], help="dịch truy vấn Việt→Anh")
    tr.add_argument("--labels", type=Path,
                    default=Path("data/annotations/corpus_v3_labels_single_review.json"))
    tr.add_argument("--absent", type=Path,
                    default=Path("data/annotations/corpus_v3_absent_single_review.json"))
    tr.add_argument("--model", default=DEFAULT_MODEL)
    tr.add_argument("--revision", default=DEFAULT_REVISION)
    tr.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    tr.set_defaults(func=cmd_translate)
    ex = sub.add_parser("export-csv", parents=[common], help="xuất CSV để người đọc lại")
    ex.add_argument("--csv", type=Path, default=Path("artifacts/review/translations.csv"))
    ex.set_defaults(func=cmd_export_csv)
    im = sub.add_parser("import-csv", parents=[common], help="nạp bản dịch đã sửa")
    im.add_argument("--csv", type=Path, default=Path("artifacts/review/translations.csv"))
    im.add_argument("--reviewer", required=True,
                    help="tên người đã thật sự đọc và sửa; ghi vào review_log")
    im.add_argument("--reviewed-at", help="YYYY-MM-DD, mặc định là hôm nay")
    im.set_defaults(func=cmd_import_csv)
    args = parser.parse_args(argv)
    ensure_utf8_output()
    try:
        return args.func(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
