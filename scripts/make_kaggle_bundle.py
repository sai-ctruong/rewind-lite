"""Đóng gói mọi thứ cần upload lên Kaggle: mã nguồn (zip), video (zip) và notebook mẫu.

    python scripts/make_kaggle_bundle.py                 # -> artifacts/kaggle/
    python scripts/make_kaggle_bundle.py --videos-dir Videos

Mã nguồn lấy từ THƯ MỤC LÀM VIỆC (gồm cả file mới chưa commit), loại những gì Git ignore và
những thư mục không cần cho thí nghiệm (docs, tests, .venv, artifacts, video).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                  # chạy kiểu `python scripts/make_kaggle_bundle.py`
    sys.path.insert(0, str(ROOT))
CODE_ZIP = "rewind-lite-code.zip"
VIDEOS_ZIP = "rewind-lite-videos.zip"
EXCLUDE_PREFIXES = ("docs/", "tests/", ".github/", ".venv/", "artifacts/", "Videos/",
                    "data/videos/", ".pytest_cache/")
REQUIRED = ("scripts/kaggle_rq1.py", "scripts/kaggle_rq3.py", "evaluation/corpus_v2_benchmark.py",
            "evaluation/compare_runs.py", "evaluation/translate_queries.py",
            "evaluation/vi_preprocess.py", "data/annotations/corpus_v3_queries_vi_variants.json",
            "ui/lite_app.py", "retrieval/lite_core.py", "ingestion/embed_siglip.py",
            "data/annotations/corpus_v2_manifest.json",
            "data/annotations/corpus_v3_labels_single_review.json",
            "data/annotations/corpus_v3_absent_single_review.json",
            "data/annotations/corpus_v3_queries_en_single_review.json")
# Chỉ cần (và chỉ kiểm tra) khi đóng gói cho test cuối: `--final-test`.
REQUIRED_FINAL_TEST = ("scripts/kaggle_test.py", "evaluation/final_test_freeze.py",
                       "data/annotations/test_freeze.json")
FORBIDDEN_SUFFIXES = (".mp4", ".pyc", ".pkl", ".npy", ".env")


def select_files(paths: Iterable[str]) -> list[str]:
    """Giữ file cần cho thí nghiệm; không bao giờ đóng gói video, bytecode hay bí mật."""
    keep = []
    for raw in paths:
        path = raw.replace("\\", "/")
        if path.startswith(EXCLUDE_PREFIXES) or path.endswith(FORBIDDEN_SUFFIXES):
            continue
        if Path(path).name in {".env", "credentials.json"}:
            continue
        keep.append(path)
    return sorted(set(keep))


def list_candidate_files(root: Path) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=root, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p and (root / p).is_file()]


def build_code_zip(root: Path, out: Path, *, extra_required: Sequence[str] = ()) -> list[str]:
    files = select_files(list_candidate_files(root))
    missing = [r for r in (*REQUIRED, *extra_required) if r not in files]
    if missing:
        raise FileNotFoundError(f"thiếu file bắt buộc để chạy thí nghiệm: {missing}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(root / path, path)
    return files


def build_videos_zip(videos_dir: Path, out: Path) -> int:
    videos = sorted(videos_dir.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"không có file .mp4 trong {videos_dir}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as bundle:   # mp4 đã nén sẵn
        for video in videos:
            bundle.write(video, video.name)
    return len(videos)


SETUP_CELL = '''\
# Ô 1/3: giải nén mã nguồn và cài gói. Chạy một lần.
# Không pin protobuf: Kaggle có sẵn TensorFlow cần protobuf 6.x, pin bản cũ làm TensorFlow sập.
import shutil, subprocess, sys, zipfile
from pathlib import Path

WORK, INPUT = Path("/kaggle/working/rewind-lite"), Path("/kaggle/input")
if WORK.exists():
    shutil.rmtree(WORK)
# Kaggle có thể đã tự giải nén zip, hoặc vẫn để nguyên file zip: xử lý cả hai, không gõ cứng đường dẫn.
extracted = next((m.parents[1] for m in INPUT.rglob("corpus_v2_benchmark.py")), None)
if extracted:
    shutil.copytree(extracted, WORK)
else:
    zips = list(INPUT.rglob("rewind-lite-code.zip"))
    assert zips, "Không thấy mã nguồn: bấm Add Input và thêm Dataset chứa rewind-lite-code.zip"
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(WORK)
assert (WORK / "scripts/kaggle_rq1.py").exists(), "mã nguồn không đầy đủ"
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.57.3", "sentencepiece",
                "faiss-cpu", "rank-bm25", "opencv-python-headless", "pillow", "pyyaml",
                "flask", "psutil"], check=True)
print("Xong. Mã nguồn ở", WORK)
'''
RUN_CELL = '''\
# Ô 2/3: chạy cả 4 điều kiện trên split dev (cần bật GPU và Internet).
!cd /kaggle/working/rewind-lite && USE_TORCH=1 USE_TF=0 python scripts/kaggle_rq1.py
'''
SHOW_CELL = '''\
# Ô 3/3: xem bảng so sánh. File đầy đủ nằm trong /kaggle/working/rq1-results.zip (tab Output).
from pathlib import Path
for md in sorted(Path("/kaggle/working/results").glob("compare-*.md")):
    print("=" * 100, "\\n", md.name, "\\n", sep="")
    print("\\n".join(md.read_text(encoding="utf-8").splitlines()[:14]))
'''
RUN_CELL_RQ3 = '''\
# Ô 2/3: chạy 8 điều kiện RQ3 trên split dev (2 encoder x 4 dạng truy vấn; cần bật GPU và Internet).
!cd /kaggle/working/rewind-lite && USE_TORCH=1 USE_TF=0 python scripts/kaggle_rq3.py
'''
SHOW_CELL_RQ3 = '''\
# Ô 3/3: xem bảng so sánh. File đầy đủ nằm trong /kaggle/working/rq3-results.zip (tab Output).
from pathlib import Path
for md in sorted(Path("/kaggle/working/results-rq3").glob("compare-*.md")):
    print("=" * 100, "\\n", md.name, "\\n", sep="")
    print("\\n".join(md.read_text(encoding="utf-8").splitlines()[:14]))
'''


RUN_CELL_FINAL = '''\
# Ô 2/3: TEST CUỐI. Chỉ chạy MỘT lần (xem docs/test-run-plan.md). Cần GPU và Internet.
# Nếu lệnh dừng với "DỪNG: ..." thì chưa có số test nào được tạo; đọc lý do, không sửa mã tại chỗ.
!cd /kaggle/working/rewind-lite && USE_TORCH=1 USE_TF=0 python scripts/kaggle_test.py --confirm-final-test-run
'''
SHOW_CELL_FINAL = '''\
# Ô 3/3: xem bảng. File đầy đủ nằm trong /kaggle/working/final-test-results.zip (tab Output).
from pathlib import Path
for md in sorted(Path("/kaggle/working/results-final-test").glob("compare-*.md")):
    print("=" * 100, "\\n", md.name, "\\n", sep="")
    print("\\n".join(md.read_text(encoding="utf-8").splitlines()[:14]))
'''


def notebook(kind: str = "rq1") -> dict:
    run_cell, show_cell = {"rq1": (RUN_CELL, SHOW_CELL), "rq3": (RUN_CELL_RQ3, SHOW_CELL_RQ3),
                           "final": (RUN_CELL_FINAL, SHOW_CELL_FINAL)}[kind]

    def cell(source: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None,
                "outputs": [], "source": source.splitlines(keepends=True)}
    return {"cells": [cell(SETUP_CELL), cell(run_cell), cell(show_cell)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                        "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts/kaggle")
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "Videos")
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--final-test", action="store_true",
                        help="thêm notebook test cuối; bắt buộc đã chốt (evaluation.final_test_freeze) "
                             "và mọi thứ còn khớp bản đã chốt")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):      # Windows + pipe dùng cp1252 làm hỏng tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.final_test:
        from evaluation import final_test_freeze as freeze_mod
        try:
            problems = freeze_mod.verify(ROOT, freeze_mod.load_freeze(ROOT))
        except FileNotFoundError as error:
            problems = [str(error)]
        if problems:
            print("Không đóng gói test cuối vì cấu hình không khớp bản đã chốt:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 1
    files = build_code_zip(ROOT, args.out_dir / CODE_ZIP,
                           extra_required=REQUIRED_FINAL_TEST if args.final_test else ())
    print(f"{args.out_dir / CODE_ZIP}: {len(files)} file, "
          f"{(args.out_dir / CODE_ZIP).stat().st_size / 1e6:.1f} MB")
    if not args.skip_videos:
        n = build_videos_zip(args.videos_dir, args.out_dir / VIDEOS_ZIP)
        print(f"{args.out_dir / VIDEOS_ZIP}: {n} video, "
              f"{(args.out_dir / VIDEOS_ZIP).stat().st_size / 1e6:.1f} MB")
    for kind in ("rq1", "rq3", *(("final",) if args.final_test else ())):
        notebook_path = args.out_dir / ("final_test_kaggle.ipynb" if kind == "final"
                                       else f"{kind}_kaggle.ipynb")
        notebook_path.write_text(json.dumps(notebook(kind), ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")
        print(f"{notebook_path}: notebook 3 ô")
    return 0


if __name__ == "__main__":
    sys.exit(main())
