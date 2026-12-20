"""Quy trình review nhãn bởi người thật: xuất CSV -> thành viên review -> gộp.

Vì sao có module này: toàn bộ nhãn hiện tại do Codex soạn và tự review, nên chưa
phải ground truth độc lập. Module này chia nhãn cho các thành viên, mỗi nhãn do
HAI người review độc lập (để đo độ đồng thuận), rồi gộp thành file nhãn mới.
File nhãn gốc không bao giờ bị ghi đè.

    export  -> artifacts/review/review_<tên>.csv  (mỗi người một file)
    merge   -> nhãn đã review + conflicts.csv + agreement.json

Loại truy vấn (RQ2) được gắn song song: T = có yếu tố thời gian,
K = quan hệ không gian, N = nhiều thực thể, 0 = không loại nào.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

QUERY_TYPES = ("temporal_cue", "spatial_relation", "multi_entity")
_TYPE_CODES = {"T": "temporal_cue", "K": "spatial_relation", "N": "multi_entity"}
_CODE_OF = {v: k for k, v in _TYPE_CODES.items()}
VERDICTS = ("OK", "SUA", "SAI")

REVIEW_FIELDS = ["query_id", "kind", "split", "video_id", "video_file", "duration_s",
                 "category", "query", "windows", "suggested_types",
                 "reviewer", "verdict", "fixed_query", "fixed_windows",
                 "query_types", "note"]
CONFLICT_FIELDS = ["query_id", "split", "video_id", "query", "windows", "reviews",
                   "final_verdict", "final_query", "final_windows", "final_types"]

_NUM = r"-?\d+(?:\.\d+)?"
_WINDOW_RE = re.compile(rf"\[\s*({_NUM})\s*,\s*({_NUM})\s*\]")


class ReviewError(ValueError):
    """Dữ liệu review không hợp lệ (nêu rõ query_id để người dùng sửa)."""


# --------------------------------------------------------------------------- #
# Gợi ý loại truy vấn (chỉ là gợi ý; người review quyết định)
# --------------------------------------------------------------------------- #
def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _has_any(text: str, words: Sequence[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text) for w in words)


_TEMPORAL_WORDS = ("rồi", "sau đó", "sau khi", "trước khi", "đầu tiên", "cuối đoạn",
                   "cuối cùng", "bắt đầu", "kết thúc", "vừa", "khi", "lúc",
                   "tiếp theo", "xong")
_SPATIAL_WORDS = ("bên trái", "bên phải", "cạnh", "bên cạnh", "phía trước", "phía sau",
                  "trước mặt", "giữa", "gần", "đối diện", "trên", "dưới", "sang bên")
_MULTI_WORDS = ("và", "cùng", "với", "nhiều", "những", "các", "hai", "ba", "bốn")


def suggest_types(query: str) -> list[str]:
    """Gợi ý theo từ khóa tiếng Việt. Sai số là bình thường: chỉ để đỡ gõ tay."""
    text = _norm(query)
    found: list[str] = []
    if _has_any(text, _TEMPORAL_WORDS):
        found.append("temporal_cue")
    if _has_any(text, _SPATIAL_WORDS):
        found.append("spatial_relation")
    if _has_any(text, _MULTI_WORDS) or len(re.findall(r"(?<!\w)người(?!\w)", text)) >= 2:
        found.append("multi_entity")
    return found


def format_types(types: Sequence[str]) -> str:
    return ";".join(_CODE_OF[t] for t in QUERY_TYPES if t in types) or "0"


def parse_types(text: str, *, query_id: str = "?") -> frozenset[str] | None:
    """T;K;N hoặc tên đầy đủ; '0'/'none' = không loại nào; rỗng -> None (chưa điền)."""
    text = (text or "").strip()
    if not text:
        return None
    out: set[str] = set()
    for token in re.split(r"[;,+\s/|]+", text):
        token = token.strip()
        if not token:
            continue
        if token.lower() in {"0", "none", "khong", "không"}:
            continue
        if token.upper() in _TYPE_CODES:
            out.add(_TYPE_CODES[token.upper()])
        elif token.lower() in QUERY_TYPES:
            out.add(token.lower())
        else:
            raise ReviewError(f"{query_id}: loại truy vấn không hợp lệ {token!r} "
                              "(dùng T, K, N hoặc 0)")
    return frozenset(out)


# --------------------------------------------------------------------------- #
# Khoảng thời gian
# --------------------------------------------------------------------------- #
def _num(value: float) -> int | float:
    value = float(value)
    return int(value) if value.is_integer() else value


def format_windows(windows: Sequence[Sequence[float]]) -> str:
    return "; ".join(f"[{_num(a)}, {_num(b)}]" for a, b in windows)


def parse_windows(text: str, *, query_id: str = "?") -> list[list[float]] | None:
    """'[26, 29]; [40, 45]' -> [[26, 29], [40, 45]]; rỗng -> None (giữ nguyên)."""
    text = (text or "").strip()
    if not text:
        return None
    found = _WINDOW_RE.findall(text)
    leftover = _WINDOW_RE.sub("", text)
    if not found or re.search(r"[^\s;,]", leftover):
        raise ReviewError(f"{query_id}: khoảng thời gian sai định dạng {text!r}; "
                          "dùng '[26, 29]; [40, 45]' (giây, dấu chấm cho số lẻ)")
    windows = [[_num(a), _num(b)] for a, b in found]
    for lo, hi in windows:
        if lo < 0 or lo >= hi:
            raise ReviewError(f"{query_id}: khoảng [{lo}, {hi}] không hợp lệ")
    ordered = sorted(windows)
    if any(b[0] < a[1] for a, b in zip(ordered, ordered[1:])):
        raise ReviewError(f"{query_id}: các khoảng chồng lên nhau: {text!r}")
    return ordered


# --------------------------------------------------------------------------- #
# Xuất CSV
# --------------------------------------------------------------------------- #
def assign_reviewers(video_ids: Sequence[str], reviewers: Sequence[str]
                     ) -> dict[str, tuple[str, str]]:
    """Mỗi video giao cho HAI người khác nhau (xoay vòng) -> mọi nhãn có 2 review."""
    if len(reviewers) < 2 or len(set(reviewers)) != len(reviewers):
        raise ValueError("cần ít nhất 2 reviewer, tên không trùng nhau")
    n = len(reviewers)
    return {vid: (reviewers[i % n], reviewers[(i + 1) % n])
            for i, vid in enumerate(video_ids)}


def build_review_rows(manifest: Mapping, labels: Sequence[Mapping],
                      absent: Sequence[Mapping], reviewers: Sequence[str]
                      ) -> dict[str, list[dict]]:
    sources = {v["video_id"]: v for v in manifest["videos"]}
    rows = [("present", row) for row in labels] + [("absent", row) for row in absent]
    video_ids = sorted({row["video_id"] for _, row in rows},
                       key=lambda v: (len(v), v))
    assignment = assign_reviewers(video_ids, list(reviewers))
    out: dict[str, list[dict]] = {name: [] for name in reviewers}
    for kind, row in rows:
        source = sources[row["video_id"]]
        base = {
            "query_id": row["query_id"], "kind": kind, "split": row["split"],
            "video_id": row["video_id"], "video_file": Path(source["path"]).name,
            "duration_s": source["duration_s"], "category": row["category"],
            "query": row["query"],
            "windows": format_windows(row["time_windows"]) if kind == "present" else "",
            "suggested_types": format_types(suggest_types(row["query"])),
            "verdict": "", "fixed_query": "", "fixed_windows": "",
            "query_types": "", "note": "",
        }
        for name in assignment[row["video_id"]]:
            out[name].append({**base, "reviewer": name})
    for rows_of in out.values():
        rows_of.sort(key=lambda r: (len(r["video_id"]), r["video_id"], r["query_id"]))
    return out


def write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping], *,
              delimiter: str = ",") -> None:
    """delimiter=';' cho file người dùng mở thẳng bằng Excel tiếng Việt (dấu tách cột là ';')."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig để Excel mở đúng tiếng Việt.
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n",
                                delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    """Đọc CSV do Excel lưu: chấp nhận BOM và dấu phân cách , ; hoặc tab."""
    text = path.read_text(encoding="utf-8-sig")
    header = text.splitlines()[0] if text.strip() else ""
    delimiter = max(",;\t", key=header.count)
    return [{k.strip(): (v or "").strip() for k, v in row.items() if k}
            for row in csv.DictReader(io.StringIO(text), delimiter=delimiter)]


# --------------------------------------------------------------------------- #
# Độ đồng thuận
# --------------------------------------------------------------------------- #
def cohen_kappa(pairs: Sequence[tuple[object, object]]) -> float | None:
    """Cohen's kappa cho các cặp nhãn (người 1, người 2). None nếu không xác định."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if expected >= 1.0:
        return None  # cả hai luôn chọn cùng một nhãn: kappa không xác định
    return (observed - expected) / (1.0 - expected)


# --------------------------------------------------------------------------- #
# Gộp review
# --------------------------------------------------------------------------- #
@dataclass
class _Review:
    reviewer: str
    verdict: str
    fixed_query: str | None
    fixed_windows: list | None
    types: frozenset

    def key(self) -> tuple:
        windows = tuple(map(tuple, self.fixed_windows)) if self.fixed_windows else None
        return (self.verdict, self.fixed_query, windows, self.types)

    def summary(self) -> str:
        if self.verdict == "SAI":
            return f"{self.reviewer}: SAI"
        parts = [self.reviewer + ": " + self.verdict]
        if self.fixed_query:
            parts.append(f"sửa câu={self.fixed_query!r}")
        if self.fixed_windows:
            parts.append(f"sửa khoảng={format_windows(self.fixed_windows)}")
        parts.append("loại=" + format_types(sorted(self.types)))
        return " ".join(parts)


@dataclass
class MergeResult:
    labels: list[dict] = field(default_factory=list)
    absent: list[dict] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    incomplete: dict[str, str] = field(default_factory=dict)
    agreement: dict = field(default_factory=dict)


def _parse_review(row: Mapping, *, kind: str) -> _Review | None:
    """None nếu người này chưa điền (verdict rỗng). Lỗi định dạng -> ReviewError."""
    qid = row.get("query_id", "?")
    verdict = (row.get("verdict") or "").strip().upper()
    if not verdict:
        return None
    if verdict not in VERDICTS:
        raise ReviewError(f"{qid}: verdict {verdict!r} không hợp lệ (OK/SUA/SAI)")
    types = parse_types(row.get("query_types", ""), query_id=qid)
    fixed_query = (row.get("fixed_query") or "").strip() or None
    fixed_windows = (parse_windows(row.get("fixed_windows", ""), query_id=qid)
                     if kind == "present" else None)
    if verdict == "SAI":
        return _Review(row["reviewer"], verdict, None, None, frozenset())
    if types is None:
        raise ReviewError(f"{qid}: {row['reviewer']} chưa điền query_types "
                          "(dùng T, K, N hoặc 0)")
    if verdict == "OK":
        fixed_query = fixed_windows = None
    elif not fixed_query and not fixed_windows:
        raise ReviewError(f"{qid}: verdict SUA nhưng không có fixed_query/fixed_windows")
    return _Review(row["reviewer"], verdict, fixed_query, fixed_windows, types)


def _apply(label: Mapping, final: _Review, reviewers: Sequence[str],
           reviewed_at: str) -> dict:
    out = dict(label)
    if final.fixed_query and final.fixed_query != label["query"]:
        out["original_query"] = label["query"]
        out["query"] = final.fixed_query
    if final.fixed_windows and final.fixed_windows != label.get("time_windows"):
        out["original_time_windows"] = label["time_windows"]
        out["time_windows"] = final.fixed_windows
    out["query_types"] = [t for t in QUERY_TYPES if t in final.types]
    out["review_status"] = "verified"
    out["reviewer"] = f"{', '.join(sorted(reviewers))} (human review)"
    out["reviewed_at"] = reviewed_at
    out["review_method"] = (f"Independent human review by {len(reviewers)} members "
                            "watching the source video; label first drafted by Codex")
    return out


def merge_reviews(labels: Sequence[Mapping], absent: Sequence[Mapping],
                  review_rows: Sequence[Mapping], *, reviewed_at: str,
                  resolutions: Sequence[Mapping] = (), min_reviews: int = 2
                  ) -> MergeResult:
    """Gộp review của các thành viên. Nhãn chưa đủ review hoặc còn xung đột bị loại
    khỏi đầu ra và được báo cáo, không bao giờ được ngầm chấp nhận."""
    result = MergeResult()
    by_id = {row["query_id"]: ("present", row) for row in labels}
    by_id.update({row["query_id"]: ("absent", row) for row in absent})
    raw: dict[str, list[Mapping]] = defaultdict(list)
    for row in review_rows:
        if row.get("query_id") not in by_id:
            raise ReviewError(f"query_id không tồn tại trong nhãn: {row.get('query_id')!r}")
        raw[row["query_id"]].append(row)
    resolved = {r["query_id"]: r for r in resolutions
                if (r.get("final_verdict") or "").strip()}
    verdict_pairs: list[tuple[str, str]] = []
    type_pairs: dict[str, list[tuple[bool, bool]]] = {t: [] for t in QUERY_TYPES}

    for qid, (kind, label) in by_id.items():
        reviews: list[_Review] = []
        for row in raw.get(qid, []):
            parsed = _parse_review(row, kind=kind)
            if parsed is not None:
                reviews.append(parsed)
        names = sorted({r.reviewer for r in reviews})
        if len(reviews) < min_reviews or len(names) < min_reviews:
            result.incomplete[qid] = f"mới có {len(reviews)}/{min_reviews} review"
            continue
        for a, b in combinations(reviews, 2):
            verdict_pairs.append((a.verdict, b.verdict))
            if a.verdict != "SAI" and b.verdict != "SAI":
                for t in QUERY_TYPES:
                    type_pairs[t].append((t in a.types, t in b.types))

        if qid in resolved:
            res = resolved[qid]
            verdict = res["final_verdict"].strip().upper()
            if verdict not in VERDICTS:
                raise ReviewError(f"{qid}: final_verdict {verdict!r} không hợp lệ")
            if verdict == "SAI":
                result.rejected.append(qid)
                continue
            types = parse_types(res.get("final_types", ""), query_id=qid)
            if types is None:
                raise ReviewError(f"{qid}: thiếu final_types")
            final = _Review("final", verdict,
                            (res.get("final_query") or "").strip() or None,
                            parse_windows(res.get("final_windows", ""), query_id=qid)
                            if kind == "present" else None, types)
            if verdict == "SUA" and not final.fixed_query and not final.fixed_windows:
                raise ReviewError(f"{qid}: SUA nhưng không có final_query/final_windows")
        elif len({r.key() for r in reviews}) == 1:
            final = reviews[0]
            if final.verdict == "SAI":
                result.rejected.append(qid)
                continue
        else:
            result.conflicts.append({
                "query_id": qid, "split": label["split"], "video_id": label["video_id"],
                "query": label["query"],
                "windows": format_windows(label["time_windows"]),
                "reviews": " | ".join(r.summary() for r in reviews),
                "final_verdict": "", "final_query": "", "final_windows": "",
                "final_types": ""})
            continue
        out = _apply(label, final, names, reviewed_at)
        (result.labels if kind == "present" else result.absent).append(out)

    result.agreement = {
        "n_pairs": len(verdict_pairs),
        "verdict_percent_agreement": (sum(a == b for a, b in verdict_pairs)
                                      / len(verdict_pairs)) if verdict_pairs else None,
        "verdict_kappa": cohen_kappa(verdict_pairs),
        "types": {t: {"n_pairs": len(p),
                      "percent_agreement": (sum(a == b for a, b in p) / len(p))
                      if p else None,
                      "kappa": cohen_kappa(p)} for t, p in type_pairs.items()},
        "n_kept": len(result.labels) + len(result.absent),
        "n_conflicts": len(result.conflicts),
        "n_rejected": len(result.rejected),
        "n_incomplete": len(result.incomplete),
    }
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def ensure_utf8_output() -> None:
    """Windows chuyển tiếp qua pipe dùng cp1252 và làm hỏng tiếng Việt khi in."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_export(args) -> int:
    reviewers = [name.strip() for name in args.reviewers.split(",") if name.strip()]
    per_reviewer = build_review_rows(_load(args.manifest), _load(args.labels),
                                     _load(args.absent), reviewers)
    for name, rows in per_reviewer.items():
        path = args.out_dir / f"review_{name}.csv"
        write_csv(path, REVIEW_FIELDS, rows)
        print(f"{path}: {len(rows)} dòng")
    return 0


def _write_conflicts(review_dir: Path, conflicts: Sequence[Mapping], *,
                     resolving: bool) -> Path:
    """Không bao giờ ghi đè quyết định mà nhóm đã điền trong conflicts.csv."""
    path = review_dir / "conflicts.csv"
    if resolving:  # conflicts.csv đang là file quyết định: ghi phần còn lại sang file khác
        path = review_dir / "conflicts_remaining.csv"
    elif path.exists() and any(r.get("final_verdict") for r in read_csv(path)):
        backup = path.with_name(f"conflicts.da-dien-{datetime.now():%Y%m%d-%H%M%S}.csv")
        path.rename(backup)
        print(f"giữ lại file quyết định đã điền: {backup}")
    write_csv(path, CONFLICT_FIELDS, conflicts)
    return path


def cmd_merge(args) -> int:
    rows: list[dict] = []
    files = sorted(args.review_dir.glob("review_*.csv"))
    if not files:
        print(f"không có file review_*.csv trong {args.review_dir}", file=sys.stderr)
        return 2
    for path in files:
        for row in read_csv(path):
            if not row.get("reviewer"):
                row["reviewer"] = path.stem.removeprefix("review_")
            rows.append(row)
    resolutions = read_csv(args.resolutions) if args.resolutions else []
    try:
        result = merge_reviews(_load(args.labels), _load(args.absent), rows,
                               reviewed_at=args.reviewed_at, resolutions=resolutions)
    except ReviewError as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    for path, data in ((args.out_labels, result.labels), (args.out_absent, result.absent)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    conflicts_path = _write_conflicts(args.review_dir, result.conflicts,
                                      resolving=args.resolutions is not None)
    report = {**result.agreement, "rejected": result.rejected,
              "incomplete": result.incomplete}
    report_path = args.review_dir / "agreement.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(result.agreement, ensure_ascii=False, indent=2))
    print(f"nhãn dương: {len(result.labels)} -> {args.out_labels}")
    print(f"nhãn vắng mặt: {len(result.absent)} -> {args.out_absent}")
    print(f"xung đột cần cả nhóm quyết định: {len(result.conflicts)} -> {conflicts_path}")
    print(f"bị loại (SAI): {len(result.rejected)}; chưa đủ review: {len(result.incomplete)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--labels", type=Path,
                        default=Path("data/annotations/corpus_v3_labels.json"))
    common.add_argument("--absent", type=Path,
                        default=Path("data/annotations/corpus_v3_absent.json"))
    exp = sub.add_parser("export", parents=[common], help="xuất CSV cho từng thành viên")
    exp.add_argument("--manifest", type=Path,
                     default=Path("data/annotations/corpus_v2_manifest.json"))
    exp.add_argument("--reviewers", default="A,B,C",
                     help="tên các thành viên, cách nhau bằng dấu phẩy (ít nhất 2)")
    exp.add_argument("--out-dir", type=Path, default=Path("artifacts/review"))
    exp.set_defaults(func=cmd_export)
    mrg = sub.add_parser("merge", parents=[common], help="gộp các file review đã điền")
    mrg.add_argument("--review-dir", type=Path, default=Path("artifacts/review"))
    mrg.add_argument("--resolutions", type=Path,
                     help="conflicts.csv đã điền các cột final_*")
    mrg.add_argument("--reviewed-at", default=date.today().isoformat())
    mrg.add_argument("--out-labels", type=Path, default=Path(
        "data/annotations/corpus_v3_labels_reviewed.json"))
    mrg.add_argument("--out-absent", type=Path, default=Path(
        "data/annotations/corpus_v3_absent_reviewed.json"))
    mrg.set_defaults(func=cmd_merge)
    args = parser.parse_args(argv)
    ensure_utf8_output()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
