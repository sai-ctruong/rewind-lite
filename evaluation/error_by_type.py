"""Bảng kết quả theo loại truy vấn cho RQ2 (phân tích lỗi), từ các báo cáo benchmark có sẵn.

Không chạy lại mô hình: chỉ đọc `per_query` trong báo cáo. Mỗi truy vấn có thể thuộc nhiều
loại nên các nhóm CHỒNG LẤN; nhóm "(không loại nào)" là các truy vấn không thuộc loại nào.
Chỉ tả (số đếm và khoảng tin cậy Wilson 95%), không có p-value giữa các loại vì nhóm nhỏ,
chồng lấn và truy vấn cùng video có tương quan.

    python -m evaluation.error_by_type --report vi=dev-vi.json --report en=dev-en.json \\
        --types data/annotations/corpus_v3_query_types.json --split dev
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Mapping, Sequence

from evaluation.compare_runs import BINARY_METRICS
from evaluation.metrics import wilson_interval
from evaluation.query_types import load_type_groups

ALL = "(tất cả)"
SHORT = {"keyframe_hit@1": "Hit@1", "keyframe_hit@5": "Hit@5",
         "temporal_r@1_tiou0.5": "R@1 tIoU≥0,5", "temporal_r@5_tiou0.5": "R@5 tIoU≥0,5",
         "temporal_r@5_tiou0.3": "R@5 tIoU≥0,3"}
ORDER = ("temporal_cue", "spatial_relation", "multi_entity", "(không loại nào)")


def _rows(report: Mapping, block: str) -> dict[str, Mapping]:
    return {r["query_id"]: r for r in report[block]["per_query"]}


WINDOW_BINS = ((0, 5, "dưới 5 s"), (5, 10, "5 đến dưới 10 s"), (10, float("inf"), "từ 10 s"))


def _duration(row: Mapping) -> float:
    return float(sum(b - a for a, b in row["time_windows"]))


def group_table(reports: Mapping[str, Mapping], groups: Mapping[str, Sequence[str]], *,
                split: str = "dev", category: str | None = None) -> dict:
    """category: chỉ giữ truy vấn thuộc category này (vd "action") để kiểm soát một phần việc
    loại truy vấn lẫn với dạng truy vấn (hành động ngắn so với trạng thái tĩnh dài)."""
    names = list(reports)
    base = {n: (_rows(r, "keyframe"), _rows(r, "temporal")) for n, r in reports.items()}
    first_keyframe = base[names[0]][0]
    in_scope = lambda r: r["split"] == split and (category is None or r.get("category") == category)
    ids = sorted(q for q, r in first_keyframe.items() if in_scope(r))
    if not ids:
        raise ValueError(f"không có truy vấn nào ở split {split!r}, category {category!r}")
    for n in names[1:]:
        if sorted(q for q, r in base[n][0].items() if in_scope(r)) != ids:
            raise ValueError(f"báo cáo {n} có bộ truy vấn khác báo cáo {names[0]}")
    untyped = [q for q in ids if q not in groups]
    if untyped:
        raise ValueError(f"{len(untyped)} truy vấn chưa có loại: {untyped[:5]}")
    labels = {ALL: ids}
    for q in ids:
        for g in groups[q]:
            labels.setdefault(g, []).append(q)
    ordered = [ALL] + [g for g in ORDER if g in labels] + sorted(
        g for g in labels if g != ALL and g not in ORDER)
    out: dict = {"split": split, "category": category, "conditions": names, "groups": {},
                 "failures": {}, "by_window_length": {}}
    for g in ordered:
        members = labels[g]
        durations = [_duration(first_keyframe[q]) for q in members]
        cell: dict = {"n": len(members), "conditions": {},
                      "window_seconds_median": statistics.median(durations)}
        for n in names:
            kf, tp = base[n]
            metrics = {}
            for metric, (block, key) in BINARY_METRICS.items():
                rows = kf if block == "keyframe" else tp
                k = int(sum(rows[q][key] for q in members))
                metrics[metric] = {"correct": k, "rate": k / len(members),
                                   "ci95": list(wilson_interval(k, len(members)))}
            metrics["miou"] = statistics.mean(tp[q]["miou"] for q in members)
            cell["conditions"][n] = metrics
        out["groups"][g] = cell
        kf, tp = base[names[0]]
        out["failures"][g] = {
            "keyframe_hit@5": [q for q in members if not kf[q]["hit@5"]],
            "temporal_r@5_tiou0.3": [q for q in members if not tp[q]["r@5_tiou_0.3"]]}
    kf, tp = base[names[0]]
    for lo, hi, title in WINDOW_BINS:
        members = [q for q in ids if lo <= _duration(first_keyframe[q]) < hi]
        out["by_window_length"][title] = {
            "n": len(members),
            "keyframe_hit@5": int(sum(kf[q]["hit@5"] for q in members)),
            "temporal_r@5_tiou0.3": int(sum(tp[q]["r@5_tiou_0.3"] for q in members)),
            "temporal_r@1_tiou0.5": int(sum(tp[q]["r@1_tiou_0.5"] for q in members))}
    return out


def to_markdown(result: Mapping) -> str:
    names = result["conditions"]
    scope = f", chỉ category `{result['category']}`" if result.get("category") else ""
    lines = [f"Split: {result['split']}{scope}. Nhóm chồng lấn (một truy vấn có thể thuộc nhiều loại). "
             "Mỗi ô là số truy vấn đúng / N (tỉ lệ).", ""]
    for metric, title in SHORT.items():
        lines += [f"### {title}", "", "| Loại | N | " + " | ".join(names) + " |",
                  "|---|---:|" + "---:|" * len(names)]
        for g, cell in result["groups"].items():
            cols = [f"{cell['conditions'][n][metric]['correct']}/{cell['n']} "
                    f"({100 * cell['conditions'][n][metric]['rate']:.0f}%)" for n in names]
            lines.append(f"| {g} | {cell['n']} | " + " | ".join(cols) + " |")
        lines.append("")
    lines += ["### mIoU top 1", "", "| Loại | N | " + " | ".join(names) + " |",
              "|---|---:|" + "---:|" * len(names)]
    for g, cell in result["groups"].items():
        lines.append(f"| {g} | {cell['n']} | " + " | ".join(
            f"{cell['conditions'][n]['miou']:.3f}" for n in names) + " |")
    first = names[0]
    lines += ["", f"### Khoảng tin cậy Wilson 95% của điều kiện `{first}`", "",
              "| Loại | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |", "|---|---:|---:|---:|---:|"]
    for g, cell in result["groups"].items():
        def ci(metric):
            m = cell["conditions"][first][metric]
            return f"{100 * m['rate']:.0f}% [{100 * m['ci95'][0]:.0f}–{100 * m['ci95'][1]:.0f}]"
        lines.append(f"| {g} | {cell['n']} | {ci('keyframe_hit@5')} | "
                     f"{ci('temporal_r@5_tiou0.3')} | {ci('temporal_r@1_tiou0.5')} |")
    lines += ["", "### Độ dài cửa sổ đáp án theo loại (trung vị, giây)", "",
              "| Loại | N | Trung vị |", "|---|---:|---:|"]
    lines += [f"| {g} | {cell['n']} | {cell['window_seconds_median']:.1f} |"
              for g, cell in result["groups"].items()]
    lines += ["", f"### Kết quả của `{first}` theo độ dài cửa sổ đáp án (tIoU dễ đạt hơn với cửa sổ dài)",
              "", "| Độ dài cửa sổ | N | Hit@5 | R@5 tIoU≥0,3 | R@1 tIoU≥0,5 |", "|---|---:|---:|---:|---:|"]
    for title, b in result["by_window_length"].items():
        lines.append(f"| {title} | {b['n']} | {b['keyframe_hit@5']}/{b['n']} | "
                     f"{b['temporal_r@5_tiou0.3']}/{b['n']} | {b['temporal_r@1_tiou0.5']}/{b['n']} |")
    lines += ["", f"### Truy vấn sai của điều kiện `{first}`", ""]
    for g, fails in result["failures"].items():
        lines.append(f"- **{g}**: Hit@5 sai {len(fails['keyframe_hit@5'])}: "
                     f"{', '.join(fails['keyframe_hit@5']) or '–'}")
        lines.append(f"  R@5 tIoU≥0,3 sai {len(fails['temporal_r@5_tiou0.3'])}: "
                     f"{', '.join(fails['temporal_r@5_tiou0.3']) or '–'}")
    lines += ["", "Chỉ là mô tả: nhóm nhỏ, chồng lấn, và các truy vấn cùng video có tương quan; "
                  "khoảng tin cậy rộng chồng nhau không cho phép kết luận loại nào khó hơn."]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="append", required=True, metavar="TÊN=FILE",
                        help="báo cáo benchmark; cái đầu tiên là điều kiện chính (lặp lại được)")
    parser.add_argument("--types", type=Path,
                        default=Path("data/annotations/corpus_v3_query_types.json"))
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--category", help="chỉ phân tích truy vấn thuộc category này (vd action)")
    parser.add_argument("--output", type=Path, help="lưu JSON kết quả")
    parser.add_argument("--markdown", type=Path,
                        help="lưu bảng markdown (UTF-8); không cần chuyển hướng stdout")
    parser.add_argument("--quiet", action="store_true",
                        help="không in bảng ra màn hình (dùng cùng --markdown/--output)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        reports = {}
        for item in args.report:
            name, _, path = item.partition("=")
            if not name or not path:
                raise ValueError(f"--report cần dạng TÊN=FILE, nhận {item!r}")
            reports[name] = json.loads(Path(path).read_text(encoding="utf-8"))
        result = group_table(reports, load_type_groups(args.types), split=args.split,
                             category=args.category)
        status = json.loads(args.types.read_text(encoding="utf-8"))["status"]
        result["types_status"] = status
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    note = ("" if status == "human_verified" else
            f"> Trạng thái loại truy vấn: **{status}** (chưa được người xác nhận hoàn toàn).\n\n")
    markdown = note + to_markdown(result) + "\n"
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding="utf-8")
    if not args.quiet:
        sys.stdout.buffer.write(markdown.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
