"""Chạy toàn bộ thí nghiệm RQ1 (split dev) bằng một lệnh: dành cho Kaggle/Colab, chạy được cả ở máy local.

Bốn điều kiện đo trên CÙNG nhãn, CÙNG phần cứng (quan trọng: encoder chạy fp16 trên GPU và fp32
trên CPU nên số hai nơi có thể lệch vài truy vấn; mọi điều kiện của một lần so sánh phải chạy cùng
một máy):

    vi               truy vấn tiếng Việt  -> SigLIP2
    en-machine       bản dịch máy         -> SigLIP2
    en-reviewed      bản dịch có sửa      -> SigLIP2
    multilingual-vi  truy vấn tiếng Việt  -> SigLIP đa ngữ

Split `test` KHÔNG bao giờ được chạy ở đây: nó chỉ được chạy một lần ở cuối, thủ công.

    python scripts/kaggle_rq1.py --videos-search /kaggle/input
    python scripts/kaggle_rq1.py --dry-run          # chỉ in các lệnh, không chạy gì
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "data/annotations/corpus_v2_manifest.json"
# Nhãn SAU khi một thành viên review (xem evaluation/apply_single_review.py); không dùng nhãn gốc
# corpus_v3_labels.json vì ~28% nhãn dev trong đó bị review phát hiện là sai/lệch.
LABELS = "data/annotations/corpus_v3_labels_single_review.json"
ABSENT = "data/annotations/corpus_v3_absent_single_review.json"
TRANSLATIONS = "data/annotations/corpus_v3_queries_en_single_review.json"
MULTILINGUAL_MODEL = "google/siglip-base-patch16-256-multilingual"
MULTILINGUAL_REVISION = "8952a4eafcde3cb7ab46b1dd629b33f8784ca9c6"

# tên điều kiện -> (nguồn truy vấn, nhóm index). Nhóm index dùng chung giữa các điều kiện
# cùng encoder để chỉ dựng index một lần.
CONDITIONS: dict[str, dict] = {
    "vi": {"source": "vi", "index": "siglip2", "model": None},
    "en-machine": {"source": "en-machine", "index": "siglip2", "model": None},
    "en-reviewed": {"source": "en-reviewed", "index": "siglip2", "model": None},
    "multilingual-vi": {"source": "vi", "index": "multilingual",
                        "model": (MULTILINGUAL_MODEL, MULTILINGUAL_REVISION)},
}
COMPARISONS = [("vi", "en-machine"), ("vi", "en-reviewed"),
               ("en-machine", "en-reviewed"), ("vi", "multilingual-vi")]


def benchmark_command(name: str, *, python: str, device: str, results_dir: Path,
                      index_roots: Mapping[str, Path], split: str = "dev",
                      prefix: str = "dev") -> list[str]:
    """`split`/`prefix` chỉ đổi khi chạy test cuối (scripts/kaggle_test.py); mặc định luôn là dev."""
    spec = CONDITIONS[name]
    cmd = [python, "-m", "evaluation.corpus_v2_benchmark",
           "--device", device, "--split", split,
           "--manifest", MANIFEST, "--labels", LABELS, "--absent", ABSENT,
           "--translations", TRANSLATIONS,
           "--keyframe-min-gap-s", "5", "--query-source", spec["source"],
           "--index-root", str(index_roots[spec["index"]]),
           "--output", str(results_dir / f"{prefix}-{name}.json")]
    if spec["model"]:
        cmd += ["--model-id", spec["model"][0], "--revision", spec["model"][1]]
    return cmd


def compare_command(a: str, b: str, *, python: str, results_dir: Path,
                    split: str = "dev", prefix: str = "dev",
                    group_by: str | None = "category") -> list[str]:
    cmd = [python, "-m", "evaluation.compare_runs",
           str(results_dir / f"{prefix}-{a}.json"), str(results_dir / f"{prefix}-{b}.json"),
           "--split", split, "--labels", LABELS, "--name-a", a, "--name-b", b,
           "--output", str(results_dir / f"compare-{a}-vs-{b}.json")]
    if group_by:
        cmd += ["--group-by", group_by]
    return cmd


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_videos(search_dirs: Sequence[Path], dest: Path, manifest: Mapping) -> dict:
    """Tìm đủ video theo manifest (đệ quy, vì đường dẫn /kaggle/input có thể thay đổi),
    chép vào `dest` và XÁC MINH checksum. Thiếu hoặc sai checksum là lỗi dừng ngay."""
    found: dict[str, Path] = {}
    for base in search_dirs:
        if base.is_dir():
            for path in base.rglob("*.mp4"):
                found.setdefault(path.name, path)
    dest.mkdir(parents=True, exist_ok=True)
    copied = reused = 0
    missing: list[str] = []
    for video in manifest["videos"]:
        name = Path(video["path"]).name
        target = dest / name
        if target.exists() and _sha256(target) == video["sha256"]:
            reused += 1
            continue
        source = found.get(name)
        if source is None:
            missing.append(name)
            continue
        shutil.copyfile(source, target)
        if _sha256(target) != video["sha256"]:
            target.unlink()
            raise ValueError(f"{name}: checksum không khớp manifest (file video khác bản gốc)")
        copied += 1
    if missing:
        raise FileNotFoundError(
            f"thiếu {len(missing)} video trong {[str(d) for d in search_dirs]}: "
            f"{missing[:5]}{'...' if len(missing) > 5 else ''}")
    return {"copied": copied, "already_present": reused, "total": copied + reused}


def environment_report() -> dict:
    info: dict = {"python": sys.version.split()[0], "platform": platform.platform()}
    for package in ("torch", "transformers", "numpy", "faiss-cpu", "opencv-python-headless",
                    "Pillow", "sentencepiece", "protobuf", "Flask"):
        try:
            info[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            info[package] = None
    try:
        import torch
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as error:  # noqa: BLE001 - chỉ để báo cáo môi trường
        info["cuda_available"], info["gpu"] = False, f"lỗi khi kiểm tra torch: {error}"
    return info


def child_env(base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Môi trường cho tiến trình con.

    USE_TORCH=1 / USE_TF=0: Kaggle cài sẵn TensorFlow (biên dịch với protobuf 6.x); nếu để mặc định
    `transformers` sẽ tự nạp TensorFlow và sập vì lệch phiên bản protobuf, dù ta chỉ dùng PyTorch.
    """
    return {**(os.environ if base is None else base),
            "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
            "USE_TORCH": "1", "USE_TF": "0", "USE_FLAX": "0"}


def _run(cmd: list[str], log_path: Path, *, stdout_to: Path | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = child_env()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n\n")
        log.flush()
        if stdout_to is not None:
            with stdout_to.open("w", encoding="utf-8") as out:
                return subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, stderr=log).returncode
        process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                   errors="replace")
        for line in process.stdout:  # type: ignore[union-attr]
            log.write(line)
            if line.startswith("[") or "status" in line or "Error" in line or "error" in line:
                print("   ", line.rstrip(), flush=True)
        return process.wait()


def run_experiment(argv: Sequence[str] | None, *, tag: str, doc: str | None,
                   conditions: Mapping[str, dict], comparisons: Sequence[tuple[str, str]],
                   make_command, make_compare, preflight=None) -> int:
    """Vòng chạy chung cho các thí nghiệm trên Kaggle (RQ1, RQ3 trên dev; test cuối): dựng lệnh
    từng điều kiện, chạy, so sánh theo cặp, đóng gói kết quả. `tag` đặt tên thư mục và file zip.

    `preflight(results_dir)` (tùy chọn) chạy sau --dry-run và trước khi chạy thật; trả về thông báo
    lỗi (str) để dừng, hoặc None để tiếp tục. Dùng cho test cuối: chỉ chạy khi cấu hình đã chốt."""
    parser = argparse.ArgumentParser(description=doc, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos-search", type=Path, nargs="+",
                        default=[Path("/kaggle/input"), ROOT / "Videos"],
                        help="thư mục để tìm 62 file video (tìm đệ quy)")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="mặc định /kaggle/working/results nếu có, không thì artifacts/rq1-results")
    parser.add_argument("--index-root-siglip2", type=Path)
    parser.add_argument("--index-root-multilingual", type=Path)
    parser.add_argument("--only", help="danh sách điều kiện cách nhau bằng dấu phẩy")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="cho phép chạy khi không có GPU (rất chậm, dùng để thử)")
    parser.add_argument("--dry-run", action="store_true", help="chỉ in các lệnh")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):      # Windows + pipe dùng cp1252 làm hỏng tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    on_kaggle = Path("/kaggle/working").is_dir()
    base = Path("/kaggle/working") if on_kaggle else ROOT / "artifacts"
    default_name = ("results" if tag == "rq1" else f"results-{tag}") if on_kaggle \
        else f"{tag}-results"
    results_dir = (args.results_dir or base / default_name).resolve()
    index_roots = {
        "siglip2": (args.index_root_siglip2 or base / "idx-siglip2").resolve(),
        "multilingual": (args.index_root_multilingual or base / "idx-multilingual").resolve()}
    names = [n.strip() for n in args.only.split(",")] if args.only else list(conditions)
    unknown = [n for n in names if n not in conditions]
    if unknown:
        parser.error(f"điều kiện không tồn tại: {unknown}; hợp lệ: {list(conditions)}")

    env = environment_report()
    device = "cuda" if env["cuda_available"] else "cpu"
    print(f"Môi trường: python {env['python']}, torch {env['torch']}, "
          f"transformers {env['transformers']}, GPU: {env['gpu']}")
    if device == "cpu" and not (args.allow_cpu or args.dry_run):
        print("LỖI: không thấy GPU. Trên Kaggle: Settings > Accelerator > GPU. "
              "Muốn chạy bằng CPU để thử thì thêm --allow-cpu.", file=sys.stderr)
        return 2

    commands = [(n, make_command(n, python=sys.executable, device=device,
                                 results_dir=results_dir, index_roots=index_roots))
                for n in names]
    if args.dry_run:
        for name, cmd in commands:
            print(f"[{name}] " + " ".join(cmd))
        for a, b in comparisons:
            if a in names and b in names:
                print(f"[{a} vs {b}] " + " ".join(make_compare(
                    a, b, python=sys.executable, results_dir=results_dir)))
        return 0

    if preflight is not None:
        problem = preflight(results_dir)
        if problem:
            print(f"DỪNG: {problem}", file=sys.stderr)
            return 3

    manifest = json.loads((ROOT / MANIFEST).read_text(encoding="utf-8"))
    try:
        stats = stage_videos(args.videos_search, ROOT / "data/videos/corpus_v2", manifest)
    except (OSError, ValueError) as error:
        print(f"LỖI video: {error}", file=sys.stderr)
        return 2
    print(f"Video: {stats}")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "environment.json").write_text(
        json.dumps({**env, "device_used": device}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    failures: list[str] = []
    for name, cmd in commands:
        started = time.perf_counter()
        print(f"\n== Điều kiện {name} ==", flush=True)
        code = _run(cmd, results_dir / "logs" / f"{name}.log")
        elapsed = time.perf_counter() - started
        print(f"== {name}: {'xong' if code == 0 else f'LỖI (mã {code})'} sau {elapsed:.0f}s ==")
        if code != 0:
            failures.append(name)
    for a, b in comparisons:
        if a in names and b in names and a not in failures and b not in failures:
            md = results_dir / f"compare-{a}-vs-{b}.md"
            code = _run(make_compare(a, b, python=sys.executable, results_dir=results_dir),
                        results_dir / "logs" / f"compare-{a}-vs-{b}.log", stdout_to=md)
            if code != 0:
                failures.append(f"compare {a} vs {b}")

    archive = results_dir.parent / f"{tag}-results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(results_dir.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(results_dir.parent))
    print(f"\nKết quả: {archive}")
    if failures:
        print(f"CÓ LỖI ở: {failures}. Xem {results_dir / 'logs'}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run_experiment(argv, tag="rq1", doc=__doc__, conditions=CONDITIONS,
                          comparisons=COMPARISONS, make_command=benchmark_command,
                          make_compare=compare_command)


if __name__ == "__main__":
    raise SystemExit(main())
