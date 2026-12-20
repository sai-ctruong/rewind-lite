"""So sánh THEO CẶP hai lần chạy benchmark corpus trên cùng bộ truy vấn.

Dùng cho RQ1 (tiếng Việt trực tiếp / bản dịch / encoder đa ngữ), RQ3 (các biến thể
tiền xử lý) và RQ2 (tách theo loại truy vấn bằng --group-by).

Quy tắc trung thực: p >= 0,05 nghĩa là "chưa phân biệt được", không phải "như nhau".
Truy vấn cùng video/người có tương quan nên p-value chỉ mang tính tham khảo.

    python -m evaluation.compare_runs A.json B.json --split dev --group-by category

Phân tích độ nhạy (bỏ các nhãn còn bị nghi ngờ rồi so lại; kết luận có đổi không?):

    python -m evaluation.compare_runs A.json B.json --split dev \\
        --exclude-review-flag needs_recheck --exclude-review-flag not_human_reviewed_default_ok
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Collection, Mapping, Sequence

from evaluation.metrics import mcnemar_paired, wilson_interval

# tên chỉ số -> (khối trong báo cáo, khóa trong từng dòng truy vấn)
BINARY_METRICS = {
    "keyframe_hit@1": ("keyframe", "hit@1"),
    "keyframe_hit@5": ("keyframe", "hit@5"),
    "temporal_r@1_tiou0.5": ("temporal", "r@1_tiou_0.5"),
    "temporal_r@5_tiou0.5": ("temporal", "r@5_tiou_0.5"),
    "temporal_r@5_tiou0.3": ("temporal", "r@5_tiou_0.3"),
}


class IncomparableRunsError(ValueError):
    """Hai báo cáo không so sánh theo cặp được (khác nhãn hoặc khác bộ truy vấn)."""


def _rows(report: Mapping, block: str) -> dict[str, Mapping]:
    return {row["query_id"]: row for row in report[block]["per_query"]}


def check_comparable(a: Mapping, b: Mapping) -> None:
    sha_a, sha_b = a.get("input_sha256", {}), b.get("input_sha256", {})
    for key in ("manifest", "labels", "absent"):
        if sha_a.get(key) != sha_b.get(key):
            raise IncomparableRunsError(
                f"hai báo cáo dùng file '{key}' khác nhau (checksum không khớp)")
    if a["config"].get("split") != b["config"].get("split"):
        raise IncomparableRunsError("hai báo cáo chạy trên split khác nhau")


def _summarise(a_vals: Sequence[float], b_vals: Sequence[float]) -> dict:
    n = len(a_vals)
    a_hit, b_hit = int(sum(a_vals)), int(sum(b_vals))
    out = {"n": n, "a_correct": a_hit, "b_correct": b_hit,
           "a_rate": a_hit / n if n else None, "b_rate": b_hit / n if n else None,
           "a_ci95": list(wilson_interval(a_hit, n)) if n else None,
           "b_ci95": list(wilson_interval(b_hit, n)) if n else None}
    out.update(mcnemar_paired(a_vals, b_vals) if n else {})
    return out


def compare_reports(a: Mapping, b: Mapping, *, split: str = "all",
                    groups: Mapping[str, Sequence[str]] | None = None,
                    exclude: Collection[str] = ()) -> dict:
    """groups: query_id -> danh sách nhãn nhóm (một truy vấn có thể thuộc nhiều nhóm).

    exclude: query_id bỏ khỏi phép so sánh (phân tích độ nhạy: kết luận có đổi không nếu
    bỏ những nhãn còn bị nghi ngờ). Kết quả ghi lại chính xác những id đã bị bỏ."""
    check_comparable(a, b)
    if split not in {"all", "dev", "test"}:
        raise ValueError("split phải là all, dev hoặc test")
    skipped = set(exclude)
    result: dict = {"split": split, "metrics": {}, "groups": {}}
    keyframe_a, keyframe_b = _rows(a, "keyframe"), _rows(b, "keyframe")
    temporal_a, temporal_b = _rows(a, "temporal"), _rows(b, "temporal")
    split_rows = {"keyframe": (keyframe_a, keyframe_b), "temporal": (temporal_a, temporal_b)}
    for block, (ra, rb) in split_rows.items():
        if set(ra) != set(rb):
            raise IncomparableRunsError(
                f"hai báo cáo có bộ truy vấn {block} khác nhau "
                f"({len(set(ra) ^ set(rb))} truy vấn lệch)")

    def selected(rows: Mapping[str, Mapping]) -> list[str]:
        return sorted(q for q, r in rows.items()
                      if (split == "all" or r["split"] == split) and q not in skipped)

    result["n_queries"] = len(selected(keyframe_a))
    result["excluded_query_ids"] = sorted(
        q for q, r in keyframe_a.items()
        if q in skipped and (split == "all" or r["split"] == split))
    for name, (block, key) in BINARY_METRICS.items():
        ra, rb = split_rows[block]
        ids = selected(ra)
        result["metrics"][name] = _summarise([ra[q][key] for q in ids],
                                             [rb[q][key] for q in ids])
        if groups:
            for label in sorted({g for q in ids for g in groups.get(q, ())}):
                sub = [q for q in ids if label in groups.get(q, ())]
                result["groups"].setdefault(label, {})[name] = _summarise(
                    [ra[q][key] for q in sub], [rb[q][key] for q in sub])
    ids = selected(temporal_a)
    diffs = [temporal_b[q]["miou"] - temporal_a[q]["miou"] for q in ids]
    result["metrics"]["temporal_miou_top1"] = {
        "n": len(ids),
        "a_mean": statistics.mean(temporal_a[q]["miou"] for q in ids) if ids else None,
        "b_mean": statistics.mean(temporal_b[q]["miou"] for q in ids) if ids else None,
        "mean_diff_b_minus_a": statistics.mean(diffs) if ids else None}
    return result


def to_markdown(result: Mapping, name_a: str, name_b: str) -> str:
    def pct(x):
        return "–" if x is None else f"{100 * x:.1f}%"

    def row(title, m):
        return (f"| {title} | {m['n']} | {m['a_correct']} ({pct(m['a_rate'])}) | "
                f"{m['b_correct']} ({pct(m['b_rate'])}) | "
                f"{m.get('b01_only_b_correct', '–')} / {m.get('b10_only_a_correct', '–')} | "
                f"{m.get('p_value', '–')} |")

    head = (f"| Chỉ số | N | A: {name_a} | B: {name_b} | chỉ B đúng / chỉ A đúng | p (McNemar) |\n"
            "|---|---:|---:|---:|---:|---:|")
    dropped = result.get("excluded_query_ids") or []
    note = f" (đã loại {len(dropped)}: {', '.join(dropped)})" if dropped else ""
    lines = [f"Split: {result['split']}, {result['n_queries']} truy vấn{note}", "", head]
    lines += [row(k, v) for k, v in result["metrics"].items() if "a_correct" in v]
    miou = result["metrics"]["temporal_miou_top1"]
    lines += ["", f"mIoU top 1: A {miou['a_mean']:.3f} → B {miou['b_mean']:.3f} "
                  f"(B−A = {miou['mean_diff_b_minus_a']:+.3f})"]
    for label, metrics in result["groups"].items():
        lines += ["", f"### Nhóm: {label}", "", head]
        lines += [row(k, v) for k, v in metrics.items()]
    lines += ["", "p ≥ 0,05 nghĩa là chưa phân biệt được, không phải hai bên như nhau."]
    return "\n".join(lines)


def load_groups(labels_path: Path, field: str) -> dict[str, list[str]]:
    """Nhóm theo một trường vô hướng (category) hoặc danh sách (query_types)."""
    groups: dict[str, list[str]] = {}
    for row in json.loads(labels_path.read_text(encoding="utf-8")):
        value = row.get(field)
        if value is None:
            continue
        groups[row["query_id"]] = list(value) if isinstance(value, list) else [str(value)]
        if isinstance(value, list) and not value:
            groups[row["query_id"]] = ["(không loại nào)"]
    return groups


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report_a", type=Path)
    parser.add_argument("report_b", type=Path)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="dev")
    parser.add_argument("--group-by", help="trường nhóm trong file nhãn, vd category, query_types")
    parser.add_argument("--labels", type=Path,
                        default=Path("data/annotations/corpus_v3_labels_single_review.json"))
    parser.add_argument("--name-a", default="A")
    parser.add_argument("--name-b", default="B")
    parser.add_argument("--output", type=Path, help="lưu JSON kết quả")
    parser.add_argument("--types-file", type=Path,
                        help="file loại truy vấn (evaluation.query_types); nếu có, dùng nó để "
                             "chia nhóm thay cho --group-by")
    parser.add_argument("--exclude-query-id", action="append", default=[],
                        help="bỏ truy vấn này khỏi phép so sánh (lặp lại được)")
    parser.add_argument("--exclude-review-flag", action="append", default=[],
                        help="bỏ mọi truy vấn trong danh sách này của file tóm tắt review, "
                             "vd needs_recheck (lặp lại được)")
    parser.add_argument("--review-summary", type=Path, default=Path(
        "data/annotations/reviews/corpus_v3_review_summary.json"))
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        a = json.loads(args.report_a.read_text(encoding="utf-8"))
        b = json.loads(args.report_b.read_text(encoding="utf-8"))
        if args.types_file:
            from evaluation.query_types import load_type_groups
            groups = load_type_groups(args.types_file)
        else:
            groups = load_groups(args.labels, args.group_by) if args.group_by else None
        exclude = set(args.exclude_query_id)
        if args.exclude_review_flag:
            summary = json.loads(args.review_summary.read_text(encoding="utf-8"))
            for flag in args.exclude_review_flag:
                if not isinstance(summary.get(flag), list):
                    raise ValueError(f"file tóm tắt review không có danh sách '{flag}'")
                exclude.update(summary[flag])
        result = compare_reports(a, b, split=args.split, groups=groups, exclude=exclude)
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    sys.stdout.buffer.write((to_markdown(result, args.name_a, args.name_b) + "\n")
                            .encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
