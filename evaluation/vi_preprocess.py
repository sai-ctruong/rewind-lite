"""RQ3: biến thể tiền xử lý truy vấn tiếng Việt, tính sẵn thành file để chạy lại và kiểm chứng được.

Ba biến thể (mỗi biến thể biến đổi CHÍNH câu tiếng Việt trong nhãn, không dùng bản dịch):

    nfd      Unicode phân rã: mỗi dấu thanh/dấu mũ tách thành ký tự riêng. Mô phỏng đầu vào chưa
             chuẩn hóa (gõ hoặc dán từ nguồn khác). Chuẩn hóa NFC đưa về đúng câu gốc (kiểm tra
             trong file), nên bước "chuẩn hóa NFC" không cần chạy riêng.
    nodiac   Bỏ toàn bộ dấu (và đ thành d). Mô phỏng người dùng gõ không dấu.
    seg      Tách từ bằng underthesea, nối các âm tiết của một từ ghép bằng dấu gạch dưới
             (định dạng kiểu PhoBERT: "hộp_ngũ_cốc").

Tách từ chạy ở máy local một lần (cần `pip install underthesea`, nên cài trong môi trường riêng để
không làm lệch torch/numpy của dự án); Kaggle chỉ đọc file đã tính, không cần cài gì thêm.

    python -m evaluation.vi_preprocess build      # tính lại file biến thể từ nhãn hiện hành
    python -m evaluation.vi_preprocess check      # kiểm tra file còn khớp nhãn
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import unicodedata
from pathlib import Path
from typing import Callable, Mapping, Sequence

from evaluation.translate_queries import collect_queries, fingerprint

SCHEMA_VERSION = 1
LABELS = Path("data/annotations/corpus_v3_labels_single_review.json")
ABSENT = Path("data/annotations/corpus_v3_absent_single_review.json")
VARIANTS_FILE = Path("data/annotations/corpus_v3_queries_vi_variants.json")

VARIANTS: dict[str, str] = {
    "nfd": "Unicode phân rã (NFD): dấu tách thành ký tự riêng; mô phỏng đầu vào chưa chuẩn hóa",
    "nodiac": "bỏ toàn bộ dấu, đ thành d; mô phỏng gõ không dấu",
    "seg": "tách từ underthesea, âm tiết của từ ghép nối bằng '_' (định dạng kiểu PhoBERT)",
}
DETERMINISTIC = ("nfd", "nodiac")        # có thể tính lại bằng thư viện chuẩn để kiểm tra file


class StaleVariantError(ValueError):
    """File biến thể không còn khớp nhãn hiện hành (hoặc đã bị sửa tay)."""


def to_nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def to_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def strip_diacritics(text: str) -> str:
    """Bỏ dấu thanh, dấu mũ, dấu móc; đ/Đ thành d/D (đ không phân rã được trong Unicode)."""
    kept = "".join(ch for ch in to_nfd(text) if unicodedata.category(ch) != "Mn")
    return to_nfc(kept.replace("đ", "d").replace("Đ", "D"))


def _expected(variant: str, vi: str) -> str:
    return {"nfd": to_nfd, "nodiac": strip_diacritics}[variant](vi)


def _same_words(segmented: str, vi: str) -> bool:
    """Tách từ chỉ được thêm '_' giữa các âm tiết: bỏ '_' thì phải ra đúng câu gốc."""
    return " ".join(segmented.replace("_", " ").split()) == " ".join(vi.split())


def underthesea_segmenter() -> tuple[Callable[[str], str], dict]:
    try:
        from underthesea import word_tokenize
    except ImportError as error:
        raise RuntimeError("cần cài underthesea để tính biến thể 'seg' (nên cài trong môi trường "
                           "riêng): pip install underthesea") from error
    info = {"name": "underthesea", "version": importlib.metadata.version("underthesea"),
            "call": "word_tokenize(text, format='text')"}
    return (lambda text: word_tokenize(text, format="text")), info


def build_variants_file(queries: Mapping[str, Mapping], *, segment: Callable[[str], str],
                        segmenter: Mapping) -> dict:
    entries: dict[str, dict] = {}
    for qid, q in queries.items():
        vi = q["vi"]
        seg = segment(vi).strip()
        if not _same_words(seg, vi):
            raise ValueError(f"{qid}: tách từ làm đổi chữ ngoài dấu '_': {vi!r} -> {seg!r}")
        entry = {"vi": vi, "split": q["split"], "nfd": to_nfd(vi),
                 "nodiac": strip_diacritics(vi), "seg": seg}
        if to_nfc(entry["nfd"]) != vi:
            raise ValueError(f"{qid}: NFC(NFD(x)) không trả về câu gốc (câu không ở dạng NFC?)")
        entries[qid] = entry
    return {"schema_version": SCHEMA_VERSION, "source_language": "vi",
            "input_sha256": fingerprint(queries), "variants": dict(VARIANTS),
            "segmenter": dict(segmenter), "n_queries": len(entries),
            "nfc_restores_original": True, "queries": entries}


def load_variant(path: Path, queries: Mapping[str, Mapping], variant: str
                 ) -> tuple[dict[str, str], dict]:
    """Trả (query_id -> câu đã biến đổi, thông tin nguồn). Báo lỗi rõ nếu file lỗi thời."""
    if variant not in VARIANTS:
        raise ValueError(f"biến thể không hợp lệ: {variant}; hợp lệ: {sorted(VARIANTS)}")
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    table = data["queries"]
    out: dict[str, str] = {}
    for qid, q in queries.items():
        entry = table.get(qid)
        if entry is None:
            raise StaleVariantError(f"{qid}: chưa có trong file biến thể. Chạy lại: "
                                    "python -m evaluation.vi_preprocess build")
        if entry["vi"] != q["vi"]:
            raise StaleVariantError(f"{qid}: nhãn tiếng Việt đã đổi sau khi tính biến thể. "
                                    "Chạy lại: python -m evaluation.vi_preprocess build")
        text = (entry.get(variant) or "").strip()
        if not text:
            raise StaleVariantError(f"{qid}: biến thể {variant} rỗng")
        if variant in DETERMINISTIC and text != _expected(variant, q["vi"]):
            raise StaleVariantError(f"{qid}: biến thể {variant} không khớp phép biến đổi "
                                    "(file bị sửa tay?)")
        if variant == "seg" and not _same_words(text, q["vi"]):
            raise StaleVariantError(f"{qid}: biến thể seg làm đổi chữ ngoài dấu '_'")
        out[qid] = text
    info = {"source": "vi", "variant": variant, "variant_description": VARIANTS[variant],
            "variants_file": str(path),
            "variants_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "segmenter": data.get("segmenter") if variant == "seg" else None,
            "n_queries": len(out),
            "n_changed_vs_original": sum(out[qid] != q["vi"] for qid, q in queries.items())}
    return out, info


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_build(args) -> int:
    queries = collect_queries(_load_json(args.labels), _load_json(args.absent))
    segment, info = underthesea_segmenter()
    data = build_variants_file(queries, segment=segment, segmenter=info)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    changed = {v: sum(e[v] != e["vi"] for e in data["queries"].values()) for v in VARIANTS}
    print(f"{args.out}: {len(queries)} truy vấn, {info['name']} {info['version']}; "
          f"số câu bị đổi: {changed}")
    return 0


def cmd_check(args) -> int:
    queries = collect_queries(_load_json(args.labels), _load_json(args.absent))
    for variant in VARIANTS:
        _, info = load_variant(args.file, queries, variant)
        print(f"{variant}: {info['n_queries']} truy vấn, {info['n_changed_vs_original']} câu khác gốc")
    extra = set(_load_json(args.file)["queries"]) - set(queries)
    if extra:
        print(f"LỖI: file có {len(extra)} truy vấn không còn trong nhãn: {sorted(extra)[:5]}",
              file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func, help_text in (("build", cmd_build, "tính file biến thể (cần underthesea)"),
                                  ("check", cmd_check, "kiểm tra file khớp nhãn hiện hành")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--labels", type=Path, default=LABELS)
        p.add_argument("--absent", type=Path, default=ABSENT)
        p.set_defaults(func=func)
        if name == "build":
            p.add_argument("--out", type=Path, default=VARIANTS_FILE)
        else:
            p.add_argument("--file", type=Path, default=VARIANTS_FILE)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
