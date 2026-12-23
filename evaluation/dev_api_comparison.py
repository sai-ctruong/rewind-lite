"""Compare Dev temporal API results with the controlled benchmark and optional YOLO."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from evaluation.temporal_metrics import evaluate_temporal_predictions
from retrieval.detector import DetectionCache
from ui.lite_app import create_lite_app


def ordered_bounds(predictions):
    return [(p["t_start"], p["t_end"]) for p in predictions]


def run(labels: Path, controlled: Path, index_root: Path, output: Path,
        device: str, yolo: bool) -> None:
    queries = [row for row in json.loads(labels.read_text(encoding="utf-8"))
               if row["split"] == "dev"]
    benchmark = json.loads(controlled.read_text(encoding="utf-8"))
    expected = {row["query_id"]: row for row in benchmark["reports"]["rewind"]["per_query"]}
    candidate_scores = {
        row["query_id"]: {(start, end): (score, frame_id, peak)
                          for score, start, end, _, frame_id, peak in reversed(row["pre_nms"])}
        for row in benchmark["candidates"]
    }
    if len(queries) != 60 or {q["query_id"] for q in queries} != expected.keys():
        raise ValueError("Comparison needs the same 60 Dev query IDs")
    if device != benchmark["device"]:
        raise ValueError("Run the API with the benchmark device")
    app = create_lite_app(video_dir="data/videos/corpus_v2", index_root=index_root,
                          device=device)
    service = app.extensions["lite_service"]
    client = app.test_client()
    service._get_encoder()
    if (service.model_id, service.revision) != (benchmark["model_id"], benchmark["revision"]):
        raise ValueError("API and benchmark must use the same encoder revision")
    if yolo:
        from retrieval.detector import DetectorConfig
        detector_config = DetectorConfig()
        backend = service._get_detector_backend()
        backend._get_model(detector_config)
    cases = []
    conditions = {"off": {}, **({"on": {}} if yolo else {})}
    output.mkdir(parents=True, exist_ok=True)
    for video_id in sorted({query["video_id"] for query in queries}):
        video_path = service._video_path(video_id)
        entry = service._checked_entry(video_id, video_path)
        service._get_dark_frame_ids(video_id, video_path, entry)
        for query in (row for row in queries if row["video_id"] == video_id):
            query_id = query["query_id"]
            case = {"query_id": query_id, "video_id": video_id, "query": query["query"],
                    "benchmark": expected[query_id], "api": {}, "elapsed_seconds": {}}
            service.detection_cache = DetectionCache()
            attempts = [("off", False), ("on_cold_cache", True), ("on_warm_cache", True)]
            for stage, enabled in attempts if yolo else attempts[:1]:
                payload = {"video_id": video_id, "query": query["query"],
                           "use_detector": enabled, "top_k": 5}
                started = time.perf_counter()
                response = client.post("/api/lite/temporal_search", json=payload)
                elapsed = time.perf_counter() - started
                body = response.get_json()
                if response.status_code != 200:
                    raise RuntimeError(f"{query_id}/{stage}: {response.status_code}: {body}")
                case["api"][stage] = body
                case["elapsed_seconds"][stage] = elapsed
                query["duration_s"] = body["video_duration"]
            off = case["api"]["off"]["results"]
            conditions["off"][query_id] = off
            case["ordered_bounds_match"] = ordered_bounds(off) == ordered_bounds(
                expected[query_id]["predictions"])
            expected_details = [
                candidate_scores[query_id][bounds]
                for bounds in ordered_bounds(expected[query_id]["predictions"])
            ]
            case["scores_match"] = case["ordered_bounds_match"] and all(
                abs(result["score"] - details[0]) <= 1e-6
                for result, details in zip(off, expected_details)
            )
            case["peaks_match"] = case["ordered_bounds_match"] and all(
                result["peak_frame_id"] == details[1]
                and abs(result["peak_timestamp"] - details[2]) <= 1e-3
                for result, details in zip(off, expected_details)
            )
            case["benchmark_details"] = [
                dict(score=score, peak_frame_id=frame_id, peak_timestamp=peak)
                for score, frame_id, peak in expected_details
            ]
            if yolo:
                on = case["api"]["on_cold_cache"]["results"]
                if sorted(ordered_bounds(off)) != sorted(ordered_bounds(on)):
                    raise ValueError(f"Reranking changed the candidate set for {query_id}")
                conditions["on"][query_id] = on
                case["ordered_ranks_changed"] = ordered_bounds(off) != ordered_bounds(on)
            cases.append(case)
        for cache in (service.entries, service.retrievers, service.source_signatures,
                      service.frame_lumas):
            cache.pop(video_id, None)
    metrics = {mode: evaluate_temporal_predictions(queries, predictions)
               for mode, predictions in conditions.items()}
    summary = {"n_queries": len(cases),
               "n_api_benchmark_match": sum(c["ordered_bounds_match"] for c in cases),
               "n_scores_match": sum(c["scores_match"] for c in cases),
               "n_peaks_match": sum(c["peaks_match"] for c in cases)}
    summary["n_api_benchmark_mismatch"] = len(cases) - summary["n_api_benchmark_match"]
    if yolo:
        summary["n_ranks_changed"] = sum(c["ordered_ranks_changed"] for c in cases)
        off_scores = {r["query_id"]: r for r in metrics["off"]["per_query"]}
        on_scores = {r["query_id"]: r for r in metrics["on"]["per_query"]}
        rank_changes = {"improved": 0, "worsened": 0, "unchanged": 0}
        for case in cases:
            query_id = case["query_id"]
            ranks = []
            for row in (off_scores[query_id], on_scores[query_id]):
                ranks.append(next((p["rank"] for p in row["predictions"]
                                   if p["best_tiou"] >= 0.5), 6))
            before, after = ranks
            case["first_hit_off"] = before if before <= 5 else None
            case["first_hit_on"] = after if after <= 5 else None
            direction = "improved" if after < before else "worsened" if after > before else "unchanged"
            rank_changes[direction] += 1
        summary["first_hit_tiou_0.5"] = rank_changes
        summary["n_yolo_applied"] = sum(c["api"]["on_cold_cache"]["mode"] == "temporal_object"
                                        for c in cases)
        summary["detector_device"] = backend._device
        checkpoint = Path(detector_config.model_id)
        if checkpoint.is_file():
            with checkpoint.open("rb") as file:
                summary["checkpoint_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    summary["latency"] = {
        stage: {name: float(np.percentile([c["elapsed_seconds"][stage] for c in cases], p))
                for name, p in (("median_s", 50), ("p95_s", 95))}
        for stage in cases[0]["elapsed_seconds"]
    }
    (output / "api-comparison.json").write_text(json.dumps({
        "summary": summary, "metrics": metrics, "cases": cases,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "api-matches.csv").open("w", encoding="utf-8-sig", newline="") as file:
        fields = ["query_id", "video_id", "ordered_bounds_match", "scores_match",
                  "peaks_match", "ordered_ranks_changed", "first_hit_off", "first_hit_on"]
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cases)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--controlled", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--yolo", action="store_true")
    run(**vars(parser.parse_args()))
