"""Chạy test cuối (split `test`) MỘT lần duy nhất: dành cho Kaggle, sau khi đã chốt cấu hình.

Bốn điều kiện của RQ1, chạy với `--split all` (dev và test trong cùng một báo cáo, cùng mã, cùng
GPU). Số dev trong lượt này phải TRÙNG số dev của RQ1; đó là phép kiểm tra rằng môi trường chạy
đúng như các lần trước. Test chỉ có 9 truy vấn có đáp án, nên chỉ là số mô tả, không kiểm định.

    vi               truy vấn tiếng Việt  -> SigLIP2
    en-machine       bản dịch máy         -> SigLIP2
    en-reviewed      bản dịch có sửa      -> SigLIP2
    multilingual-vi  truy vấn tiếng Việt  -> SigLIP đa ngữ

Chỉ chạy được khi (a) có data/annotations/test_freeze.json còn khớp mã nguồn và dữ liệu hiện tại
(xem evaluation/final_test_freeze.py), (b) có cờ --confirm-final-test-run, (c) có GPU, (d) chạy đủ cả
bốn điều kiện. Kế hoạch, quy tắc chạy một lần và cách báo cáo: docs/test-run-plan.md.

    python scripts/kaggle_test.py --dry-run                       # chỉ in các lệnh, luôn được phép
    python scripts/kaggle_test.py --confirm-final-test-run         # CHẠY THẬT, tính là đã chạy test
"""
from __future__ import annotations

import argparse
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                  # chạy kiểu `python scripts/kaggle_test.py`
    sys.path.insert(0, str(ROOT))

from evaluation import final_test_freeze as freeze_mod  # noqa: E402
from scripts import kaggle_rq1 as rq1  # noqa: E402

TAG = "final-test"
PREFIX = freeze_mod.REPORT_PREFIX
FORBIDDEN_ON_REAL_RUN = ("--only", "--allow-cpu")


def preflight(results_dir: Path, *, confirmed: bool, root: Path = ROOT) -> str | None:
    """Trả về lý do dừng, hoặc None nếu được phép chạy thật."""
    if not confirmed:
        return ("đây là lần chạy test cuối và chỉ được làm một lần; thêm --confirm-final-test-run "
                "nếu đã đọc docs/test-run-plan.md và chắc chắn. (--dry-run để chỉ xem lệnh)")
    try:
        freeze = freeze_mod.load_freeze(root)
    except FileNotFoundError as error:
        return str(error)
    problems = freeze_mod.verify(root, freeze, check_plan=False)
    if problems:
        return "cấu hình hiện tại không khớp bản đã chốt: " + "; ".join(problems[:5])
    if list(freeze["conditions"]) != list(rq1.CONDITIONS):
        return "danh sách điều kiện trong file chốt khác danh sách của script này"
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / freeze_mod.FREEZE_FILE, results_dir / "test_freeze.json")
    return None


def _uses(argv: Sequence[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--confirm-final-test-run", action="store_true")
    known, rest = pre.parse_known_args(argv)
    if not _uses(rest, "--dry-run"):
        bad = [flag for flag in FORBIDDEN_ON_REAL_RUN if _uses(rest, flag)]
        if bad:
            print(f"LỖI: không dùng {bad} khi chạy test cuối: phải chạy đủ cả bốn điều kiện, "
                  "trên GPU.", file=sys.stderr)
            return 2
    return rq1.run_experiment(
        rest, tag=TAG, doc=__doc__, conditions=rq1.CONDITIONS, comparisons=rq1.COMPARISONS,
        make_command=partial(rq1.benchmark_command, split="all", prefix=PREFIX),
        make_compare=partial(rq1.compare_command, split="test", prefix=PREFIX, group_by=None),
        preflight=lambda results_dir: preflight(results_dir, confirmed=known.confirm_final_test_run))


if __name__ == "__main__":
    raise SystemExit(main())
