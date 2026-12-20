"""Chạy toàn bộ thí nghiệm RQ3 (tiền xử lý truy vấn tiếng Việt, split dev) bằng một lệnh.

Hai encoder x bốn dạng truy vấn tiếng Việt, cùng nhãn, cùng phần cứng, chạy trong MỘT lượt (các điều
kiện gốc `vi` và `multilingual-vi` chạy lại ở đây để mọi báo cáo dùng cùng checksum nhãn và cùng GPU):

    vi / multilingual-vi                  câu gốc (đã ở dạng NFC)
    vi-nfd / multilingual-vi-nfd          Unicode phân rã (đầu vào chưa chuẩn hóa)
    vi-nodiac / multilingual-vi-nodiac    bỏ dấu (gõ không dấu)
    vi-seg / multilingual-vi-seg          tách từ underthesea, nối âm tiết bằng '_'

Biến thể được tính sẵn ở máy local (data/annotations/corpus_v3_queries_vi_variants.json), Kaggle không
cần cài underthesea. Chuẩn hóa NFC không chạy riêng vì NFC(NFD(x)) trả đúng câu gốc (file có kiểm tra).
Thiết kế và giả thuyết đặt trước: docs/rq3-vi-preprocessing.md. Split `test` KHÔNG bao giờ chạy ở đây.

    python scripts/kaggle_rq3.py --videos-search /kaggle/input
    python scripts/kaggle_rq3.py --dry-run          # chỉ in các lệnh, không chạy gì
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                  # chạy kiểu `python scripts/kaggle_rq3.py`
    sys.path.insert(0, str(ROOT))

from scripts import kaggle_rq1 as rq1  # noqa: E402

VARIANTS_FILE = "data/annotations/corpus_v3_queries_vi_variants.json"
VARIANT_NAMES = ("nfd", "nodiac", "seg")
ENCODERS = {"": {"index": "siglip2", "model": None, "raw": "vi"},
            "multilingual-": {"index": "multilingual",
                              "model": (rq1.MULTILINGUAL_MODEL, rq1.MULTILINGUAL_REVISION),
                              "raw": "multilingual-vi"}}

# tên điều kiện -> {variant (None = câu gốc), index, model}
CONDITIONS: dict[str, dict] = {}
COMPARISONS: list[tuple[str, str]] = []
for prefix, enc in ENCODERS.items():
    CONDITIONS[enc["raw"]] = {"variant": None, "index": enc["index"], "model": enc["model"]}
    for variant in VARIANT_NAMES:
        name = f"{prefix}vi-{variant}"
        CONDITIONS[name] = {"variant": variant, "index": enc["index"], "model": enc["model"]}
        COMPARISONS.append((enc["raw"], name))        # mỗi biến thể so với câu gốc, cùng encoder


def benchmark_command(name: str, *, python: str, device: str, results_dir: Path,
                      index_roots: Mapping[str, Path]) -> list[str]:
    spec = CONDITIONS[name]
    cmd = [python, "-m", "evaluation.corpus_v2_benchmark",
           "--device", device, "--split", "dev",
           "--manifest", rq1.MANIFEST, "--labels", rq1.LABELS, "--absent", rq1.ABSENT,
           "--keyframe-min-gap-s", "5", "--query-source", "vi",
           "--index-root", str(index_roots[spec["index"]]),
           "--output", str(results_dir / f"dev-{name}.json")]
    if spec["variant"]:
        cmd += ["--query-variant", spec["variant"], "--query-variants-file", VARIANTS_FILE]
    if spec["model"]:
        cmd += ["--model-id", spec["model"][0], "--revision", spec["model"][1]]
    return cmd


def main(argv: Sequence[str] | None = None) -> int:
    return rq1.run_experiment(argv, tag="rq3", doc=__doc__, conditions=CONDITIONS,
                              comparisons=COMPARISONS, make_command=benchmark_command,
                              make_compare=rq1.compare_command)


if __name__ == "__main__":
    raise SystemExit(main())
