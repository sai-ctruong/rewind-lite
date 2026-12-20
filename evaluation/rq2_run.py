"""Chạy trọn bước RQ2 bằng một lệnh, sau khi người đã điền cột human_types.

    python -m evaluation.rq2_run --reviewer "Tên người đã điền"

Làm lần lượt: (1) build file loại truy vấn từ CSV đã điền; (2) bảng lỗi theo loại cho cả bốn
điều kiện của lần chạy Kaggle đã review nhãn (dev); (3) cùng bảng nhưng chỉ category action.
Kết quả ghi vào docs/benchmark-results/rq2-dev-*.json|md (UTF-8). Không chạy lại mô hình và
không đụng tới split test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from evaluation import error_by_type, query_types

# Điều kiện đầu tiên là điều kiện chính (Việt trực tiếp).
CONDITIONS = (("vi", "rq1-kaggle-t4-reviewed-dev-vi.json"),
              ("en-machine", "rq1-kaggle-t4-reviewed-dev-en-machine.json"),
              ("en-reviewed", "rq1-kaggle-t4-reviewed-dev-en-reviewed.json"),
              ("multilingual-vi", "rq1-kaggle-t4-reviewed-dev-multilingual-vi.json"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reviewer", required=True,
                        help="tên người đã thật sự điền cột human_types")
    parser.add_argument("--reviewed-at", help="YYYY-MM-DD; mặc định là hôm nay")
    parser.add_argument("--review", type=Path,
                        default=Path("data/annotations/reviews/query_types_review.csv"))
    parser.add_argument("--types", type=Path,
                        default=Path("data/annotations/corpus_v3_query_types.json"))
    parser.add_argument("--results-dir", type=Path, default=Path("docs/benchmark-results"),
                        help="thư mục chứa báo cáo Kaggle và nơi ghi kết quả RQ2")
    args = parser.parse_args(argv)

    build = ["build", "--review", str(args.review), "--out", str(args.types),
             "--reviewer", args.reviewer]
    if args.reviewed_at:
        build += ["--reviewed-at", args.reviewed_at]
    code = query_types.main(build)
    if code:
        return code

    reports: list[str] = []
    for name, filename in CONDITIONS:
        path = args.results_dir / filename
        if not path.is_file():
            print(f"LỖI: không thấy báo cáo {path}", file=sys.stderr)
            return 2
        reports += ["--report", f"{name}={path}"]
    for label, extra in (("tất cả category", []), ("chỉ category action", ["--category", "action"])):
        stem = "rq2-dev-action-only-by-query-type" if extra else "rq2-dev-by-query-type"
        code = error_by_type.main(reports + ["--split", "dev", "--types", str(args.types), *extra,
                                             "--output", str(args.results_dir / f"{stem}.json"),
                                             "--markdown", str(args.results_dir / f"{stem}.md"),
                                             "--quiet"])
        if code:
            return code
        print(f"{label}: {args.results_dir / (stem + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
