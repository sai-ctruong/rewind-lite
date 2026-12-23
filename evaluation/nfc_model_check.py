"""Measure tokenizer and text-embedding agreement for the four NFC conditions."""
from __future__ import annotations

import argparse
import csv
import json
import unicodedata
from pathlib import Path

import numpy as np

from scripts.lite_search import DEFAULT_MODEL, DEFAULT_REVISION, _real_encoder
from ui.lite_app import LiteService


def run(labels: Path, output: Path, device: str) -> None:
    samples = [row for row in json.loads(labels.read_text(encoding="utf-8"))
               if row["split"] == "dev"]
    if len(samples) != 60:
        raise ValueError(f"Expected 60 reviewed Dev queries, got {len(samples)}")
    service = LiteService(video_dir="data/videos/corpus_v2", index_root=output / "unused",
                          device=device)
    encoder = _real_encoder(DEFAULT_MODEL, DEFAULT_REVISION, device)
    rows = []
    comparisons = []
    for sample in samples:
        nfc = unicodedata.normalize("NFC", sample["query"])
        nfd = unicodedata.normalize("NFD", nfc)
        texts = {"A": nfc, "B": nfd, "C": service._prepare_query(nfc),
                 "D": service._prepare_query(nfd)}
        tokens = {}
        embeddings = {}
        for condition, text in texts.items():
            tensors = encoder._processor(text=[text], padding="max_length",
                                         max_length=64, truncation=True, return_tensors="pt")
            tokens[condition] = {
                key: tensors[key][0].tolist()
                for key in ("input_ids", "attention_mask") if key in tensors
            }
            embeddings[condition] = encoder.encode_text(text).astype(np.float64)
        rows.append({"query_id": sample["query_id"], "video_id": sample["video_id"],
                     "texts": texts, "tokens": tokens,
                     "embeddings": {key: vec.tolist() for key, vec in embeddings.items()}})
        for left, right in (("A", "B"), ("A", "C"), ("C", "D")):
            a, b = embeddings[left], embeddings[right]
            denominator = np.linalg.norm(a) * np.linalg.norm(b)
            if not denominator:
                raise ValueError(f"Unexpected zero embedding for {sample['query_id']}")
            comparisons.append({
                "query_id": sample["query_id"], "comparison": f"{left}/{right}",
                "tokens_match": tokens[left]["input_ids"] == tokens[right]["input_ids"],
                "mask_match": tokens[left].get("attention_mask") == tokens[right].get(
                    "attention_mask"),
                "cosine": float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0)),
            })
    summary = {}
    for pair in ("A/B", "A/C", "C/D"):
        matches = [row for row in comparisons if row["comparison"] == pair]
        cosines = [row["cosine"] for row in matches]
        summary[pair] = {"tokens_match": sum(row["tokens_match"] for row in matches),
                         "mask_match": sum(row["mask_match"] for row in matches),
                         "cosine_min": min(cosines), "cosine_max": max(cosines),
                         "cosine_median": float(np.median(cosines))}
    output.mkdir(parents=True, exist_ok=True)
    (output / "nfc-model.json").write_text(json.dumps({
        "model_id": DEFAULT_MODEL, "revision": DEFAULT_REVISION,
        "device": device, "summary": summary, "queries": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "nfc-comparisons.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(parser.parse_args()))
