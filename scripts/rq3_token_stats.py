"""RQ3: đo CƠ CHẾ của từng biến thể ở mức token, không chạy benchmark và không đụng tới kết quả nào.

Với mỗi encoder (tokenizer) và mỗi dạng truy vấn: số token trung bình/lớn nhất, số câu vượt 64 token
(giới hạn của encoder văn bản, vượt là bị cắt) và số câu có dãy token KHÁC câu gốc. Câu "khác 0/80" nghĩa
là biến thể đó không thể làm đổi kết quả của encoder ấy (phép kiểm soát âm tính).

    python scripts/rq3_token_stats.py --siglip2-dir <thư mục snapshot siglip2> \\
        --multilingual-dir <thư mục có tokenizer của siglip-base-patch16-256-multilingual>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
VARIANTS_FILE = ROOT / "data/annotations/corpus_v3_queries_vi_variants.json"
FORMS = ("vi", "nfd", "nodiac", "seg")
MAX_TOKENS = 64


def token_stats(tokenizer, queries: dict) -> dict:
    """queries: query_id -> {vi, nfd, nodiac, seg}."""
    ids = {form: {qid: tokenizer(q[form])["input_ids"] for qid, q in queries.items()}
           for form in FORMS}
    out = {}
    for form in FORMS:
        lengths = [len(v) for v in ids[form].values()]
        out[form] = {
            "mean_tokens": round(sum(lengths) / len(lengths), 1), "max_tokens": max(lengths),
            f"n_over_{MAX_TOKENS}": sum(n > MAX_TOKENS for n in lengths),
            "n_different_from_original": sum(ids[form][qid] != ids["vi"][qid] for qid in queries)}
    underscore = sum(any("_" in t for t in tokenizer.convert_ids_to_tokens(i))
                     for i in ids["seg"].values())
    out["seg"]["n_with_underscore_token"] = underscore
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--siglip2-dir", type=Path, required=True)
    parser.add_argument("--multilingual-dir", type=Path, required=True)
    parser.add_argument("--variants", type=Path, default=VARIANTS_FILE)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/benchmark-results/rq3-token-stats.json")
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    data = json.loads(args.variants.read_text(encoding="utf-8"))
    result = {"n_queries": data["n_queries"], "variants_file": str(args.variants.name),
              "segmenter": data["segmenter"], "encoders": {}}
    for name, directory in (("siglip2", args.siglip2_dir), ("multilingual", args.multilingual_dir)):
        tokenizer = AutoTokenizer.from_pretrained(directory)
        result["encoders"][name] = {"tokenizer": type(tokenizer).__name__,
                                    **token_stats(tokenizer, data["queries"])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, stats in result["encoders"].items():
        print(f"== {name} ({stats['tokenizer']})")
        for form in FORMS:
            s = stats[form]
            print(f"  {form:7s} TB {s['mean_tokens']:5.1f} token, max {s['max_tokens']:3d}, "
                  f">{MAX_TOKENS}: {s[f'n_over_{MAX_TOKENS}']}, khác câu gốc: "
                  f"{s['n_different_from_original']}/{data['n_queries']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
