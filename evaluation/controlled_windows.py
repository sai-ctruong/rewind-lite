"""Run a fixed-window ablation with one shared, ordered candidate list per query."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from evaluation.temporal_metrics import evaluate_temporal_predictions
from retrieval.lite_core import EncoderSpec
from retrieval.temporal import (
    TemporalConfig, propose_temporal_moments, score_video_frames,
    suppress_temporal_proposals,
)
from ui.lite_app import LiteService


def fixed_bounds(peak: float, width: float, duration: float) -> tuple[float, float]:
    width = min(width, duration)
    start = min(max(peak - width / 2, 0.0), duration - width)
    return round(start, 6), round(start + width, 6)


def run(manifest: Path, labels: Path, output: Path, index_root: Path, device: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    sources = {row["video_id"]: row for row in json.loads(
        manifest.read_text(encoding="utf-8"))["videos"]}
    queries = [row for row in json.loads(labels.read_text(encoding="utf-8"))
               if row["split"] == "dev"]
    if len(queries) != 60:
        raise ValueError(f"Expected 60 reviewed Dev queries, got {len(queries)}")
    service = LiteService(video_dir="data/videos/corpus_v2", index_root=index_root,
                          device=device)
    config = TemporalConfig(top_k=5, dark_frame_luma_max=service.dark_frame_luma_max)
    specs = {"clip": EncoderSpec(service.model_id, service.revision)}
    conditions = {"rewind": {}, "3s": {}, "5s": {}, "10s": {}}
    traces = []
    for video_id in sorted({row["video_id"] for row in queries}):
        source = sources[video_id]
        video = Path(source["path"])
        with video.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
        if checksum != source["sha256"]:
            raise ValueError(f"Video checksum mismatch: {video}")
        service.index(video_id)
        entry = service.entries[video_id]
        duration = float(source["duration_s"])
        dark_ids = service._get_dark_frame_ids(video_id, video, entry)
        for row in (query for query in queries if query["video_id"] == video_id):
            query_id = row["query_id"]
            row["duration_s"] = duration
            vector = service._get_encoder().encode_text(service._prepare_query(row["query"]))
            frames, score_type = score_video_frames(entry, specs, {"clip": vector})
            trace = {}
            moments = propose_temporal_moments(
                frames, video_duration=duration, config=config, video_id=video_id,
                score_type=score_type, dark_frame_ids=dark_ids, trace=trace,
            )
            conditions["rewind"][query_id] = [moment.to_dict() for moment in moments]
            candidates = trace.get("proposals", [])
            smoothed = trace.get("smoothed_by_id", {})
            peak_ids = {proposal[4] for proposal in candidates}
            for width in (3, 5, 10):
                proposals = [
                    (score, *fixed_bounds(peak, width, duration), evidence, frame_id, peak)
                    for score, _, _, evidence, frame_id, peak in candidates
                ]
                conditions[f"{width}s"][query_id] = [
                    dict(rank=rank, t_start=start, t_end=end, video_id=video_id,
                         score=score, peak_frame_id=frame_id, peak_timestamp=peak)
                    for rank, (score, start, end, _, frame_id, peak) in enumerate(
                        suppress_temporal_proposals(proposals, config), 1)
                ]
            traces.append(dict(query_id=query_id, video_id=video_id, pre_nms=candidates))
            with (output / f"{query_id}.csv").open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["frame_id", "timestamp_s", "cosine", "smoothed", "peak",
                                 "excluded_dark"])
                writer.writerows((f.frame_id, f.timestamp, f.score, smoothed.get(f.frame_id),
                                  f.frame_id in peak_ids, f.frame_id in dark_ids) for f in frames)
        for cache in (service.entries, service.retrievers, service.source_signatures,
                      service.frame_lumas):
            cache.pop(video_id, None)
        print(f"Completed {video_id}", flush=True)
    reports = {name: evaluate_temporal_predictions(queries, predictions)
               for name, predictions in conditions.items()}
    (output / "report.json").write_text(json.dumps({
        "config": asdict(config), "device": device, "model_id": service.model_id,
        "revision": service.revision, "sample_every_s": service.sample_every_s,
        "max_frames": service.max_frames, "reports": reports, "candidates": traces,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(**vars(parser.parse_args()))
