"""Score all four NFC conditions against the same saved Dev indexes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import unicodedata

from evaluation.corpus_v2_benchmark import score_keyframes
from evaluation.temporal_metrics import evaluate_temporal_predictions
from ui.lite_app import LiteService


def close_predictions(left, right, fields, tolerance):
    return (len(left) == len(right)
            and all(a["rank"] == b["rank"]
                    and all(abs(a[key] - b[key]) <= tolerance for key in fields)
                    for a, b in zip(left, right)))


def run(labels: Path, index_root: Path, output: Path, device: str) -> None:
    rows = [row for row in json.loads(labels.read_text(encoding="utf-8"))
            if row["split"] == "dev"]
    if len(rows) != 60:
        raise ValueError("Expected 60 reviewed Dev queries")
    service = LiteService(video_dir="data/videos/corpus_v2", index_root=index_root,
                          device=device)
    per_condition = {key: {} for key in "ABCD"}
    moments = {key: {} for key in "ABCD"}
    comparisons = []
    for video_id in sorted({row["video_id"] for row in rows}):
        entry = service._checked_entry(video_id, service._video_path(video_id))
        for row in (item for item in rows if item["video_id"] == video_id):
            query_id = row["query_id"]
            nfc = unicodedata.normalize("NFC", row["query"])
            nfd = unicodedata.normalize("NFD", nfc)
            for condition, text in zip("ABCD", (nfc, nfd, nfc, nfd)):
                service.normalize_queries = condition in ("C", "D")
                hits = service.search(video_id, text, top_k=5)
                temporal = service.search_temporal(video_id, text, top_k=5)
                row["duration_s"] = temporal["video_duration"]
                moments[condition][query_id] = [m.to_dict() for m in temporal["moments"]]
                per_condition[condition][query_id] = {
                    **score_keyframes(entry, row, hits), "query": text, "video_id": video_id,
                    "frames": [hit.to_dict() for hit in hits],
                    "moments": moments[condition][query_id],
                }
            for left, right in (("A", "B"), ("A", "C"), ("C", "D")):
                frames_a = per_condition[left][query_id]["frames"]
                frames_b = per_condition[right][query_id]["frames"]
                ids_match = [f["frame_id"] for f in frames_a] == [f["frame_id"] for f in frames_b]
                moments_a = moments[left][query_id]
                moments_b = moments[right][query_id]
                interval_match = close_predictions(moments_a, moments_b, ("t_start", "t_end"),
                                                   1e-3)
                comparisons.append({
                    "query_id": query_id, "pair": f"{left}/{right}",
                    "frame_ranks_match": ids_match,
                    "frame_scores_match": ids_match and close_predictions(
                        frames_a, frames_b, ("score",), 1e-6),
                    "moment_ranks_match": interval_match,
                    "moment_scores_match": interval_match and close_predictions(
                        moments_a, moments_b, ("score",), 1e-6),
                })
        for cache in (service.entries, service.retrievers, service.source_signatures,
                      service.frame_lumas):
            cache.pop(video_id, None)
    summary = {}
    for condition in "ABCD":
        temporal = evaluate_temporal_predictions(rows, moments[condition])
        summary[condition] = {
            key: sum(row[key] for row in per_condition[condition].values())
            for key in ("hit@1", "hit@5")
        }
        summary[condition].update(temporal["summary"]["dev"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "nfc-retrieval.json").write_text(json.dumps({
        "model_id": service.model_id, "revision": service.revision, "device": device,
        "summary": summary, "queries": per_condition, "comparisons": comparisons,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "nfc-retrieval.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--index-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(**vars(parser.parse_args()))
