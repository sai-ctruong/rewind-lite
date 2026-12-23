"""Small local Flask API for the Rewind Lite text-to-video flow.

Run ``python -m ui.lite_app``. The advanced ui.app endpoints are not registered.
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
import unicodedata
import uuid
from dataclasses import replace
from io import BytesIO
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from scripts.lite_search import (DEFAULT_MODEL, DEFAULT_REVISION, _real_encoder,
                                 probe_video, sha256_file, validate_manifest)


_ROOT = Path(__file__).resolve().parents[1]
_UI_DIR = Path(__file__).resolve().parent
_VIDEO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
DEFAULT_DARK_FRAME_LUMA_MAX = 5.0
DEFAULT_KEYFRAME_MIN_GAP_S = 5.0
# The 8 s experiment regressed top-1 localization on fresh held-out videos.
DEFAULT_TEMPORAL_PEAK_CAP_S: float | None = None


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def diversify_keyframe_results(ranked: list, *, top_k: int,
                               min_gap_s: float) -> list:
    """Keep the strongest match, then cover distinct moments before backfilling."""
    if top_k < 1 or not math.isfinite(min_gap_s) or min_gap_s < 0:
        raise ValueError("top_k and min_gap_s must be nonnegative and finite")
    chosen = []
    chosen_ids = set()
    for hit in ranked:
        if all(hit.video_id != prev.video_id
               or abs(hit.timestamp - prev.timestamp) >= min_gap_s
               for prev in chosen):
            chosen.append(hit)
            chosen_ids.add((hit.video_id, hit.frame_id))
            if len(chosen) == top_k:
                break
    if len(chosen) < top_k:
        for hit in ranked:
            if (hit.video_id, hit.frame_id) not in chosen_ids:
                chosen.append(hit)
                chosen_ids.add((hit.video_id, hit.frame_id))
                if len(chosen) == top_k:
                    break
    return [replace(hit, rank=rank) for rank, hit in enumerate(chosen, 1)]


class LiteService:
    def __init__(self, *, video_dir: str | Path, index_root: str | Path,
                 encoder_factory=None, detector_backend_factory=None,
                 model_id: str = DEFAULT_MODEL,
                 revision: str = DEFAULT_REVISION, device: str = "auto",
                 sample_every_s: float = 0.5, max_frames: int | None = 512,
                 hist_duplicate_threshold: float = 1.0,
                 dedup_threshold: float = 1.0,
                 dark_frame_luma_max: float | None = DEFAULT_DARK_FRAME_LUMA_MAX,
                 keyframe_min_gap_s: float = DEFAULT_KEYFRAME_MIN_GAP_S,
                 temporal_peak_cap_s: float | None = DEFAULT_TEMPORAL_PEAK_CAP_S,
                 normalize_queries: bool = True):
        from retrieval.detector import DetectionCache
        from retrieval.video_engine import VideoSearchEngine

        self.video_dir = Path(video_dir).resolve()
        self.index_root = Path(index_root).resolve()
        if max_frames is not None and max_frames < 1:
            raise ValueError("max_frames must be positive")
        if not math.isfinite(keyframe_min_gap_s) or keyframe_min_gap_s < 0:
            raise ValueError("keyframe_min_gap_s must be nonnegative and finite")
        if temporal_peak_cap_s is not None and (
            not math.isfinite(temporal_peak_cap_s) or temporal_peak_cap_s <= 0
        ):
            raise ValueError("temporal_peak_cap_s must be None or positive and finite")
        self.encoder_factory = encoder_factory or _real_encoder
        self.detector_backend_factory = detector_backend_factory
        self.model_id, self.revision, self.device = model_id, revision, device
        self.sample_every_s, self.max_frames = sample_every_s, max_frames
        self.hist_duplicate_threshold = hist_duplicate_threshold
        self.dedup_threshold = dedup_threshold
        self.dark_frame_luma_max = dark_frame_luma_max
        self.keyframe_min_gap_s = keyframe_min_gap_s
        self.temporal_peak_cap_s = temporal_peak_cap_s
        self.normalize_queries = normalize_queries
        self.engine = VideoSearchEngine(
            encoder_names=(model_id,), sample_every_s=sample_every_s,
            max_frames=max_frames,
            hist_duplicate_threshold=hist_duplicate_threshold,
            dedup_threshold=dedup_threshold, query_templates=("{q}",),
            enable_ocr=False, enable_asr=False, enable_caption=False,
            embed_batch_size=8, decode_backend="cv2", use_gpu_decode=False,
            parallel_index=False)
        self.encoder = None
        self.detector_backend = None
        self.detection_cache = DetectionCache()
        self.detector_lock = threading.Lock()
        self.frame_lumas: dict[str, dict[str, float]] = {}
        self.luma_lock = threading.Lock()
        self.selected: str | None = None
        self.entries: dict = {}
        self.retrievers: dict = {}
        self.source_signatures: dict[str, tuple[int, int]] = {}
        self.index_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self._progress = {"status": "idle", "video_id": None,
                          "count": 0, "elapsed_s": 0.0, "error_code": None}

    def progress(self) -> dict:
        with self.state_lock:
            return dict(self._progress)

    def _set_progress(self, **values) -> None:
        with self.state_lock:
            self._progress.update(values)

    def _video_path(self, video_id: str) -> Path:
        if not isinstance(video_id, str) or not _VIDEO_ID.fullmatch(video_id):
            raise ApiError(400, "invalid_video_id", "Invalid video ID")
        path = (self.video_dir / f"{video_id}.mp4").resolve()
        if not path.is_relative_to(self.video_dir) or not path.is_file():
            raise ApiError(404, "video_not_found", "Video not found")
        return path

    def resolve_id(self, video_id: str | None) -> str:
        target = video_id if video_id is not None else self.selected
        if target is None:
            raise ApiError(409, "video_not_selected", "Select a video first")
        self._video_path(target)
        return target

    def list_videos(self) -> list[str]:
        if not self.video_dir.is_dir():
            return []
        return sorted(path.stem for path in self.video_dir.glob("*.mp4")
                      if _VIDEO_ID.fullmatch(path.stem) and path.is_file()
                      and path.resolve().is_relative_to(self.video_dir))

    def list_saved_index_videos(self, video_ids: list[str]) -> list[str]:
        return [video_id for video_id in video_ids
                if (self.index_root / video_id / "manifest.json").is_file()]

    def select(self, video_id: str) -> str:
        self._video_path(video_id)
        self.selected = video_id
        return video_id

    def upload(self, file) -> str:
        if not file or not file.filename or Path(file.filename).suffix.lower() != ".mp4":
            raise ApiError(415, "unsupported_video", "Upload an MP4 video")
        video_id = uuid.uuid4().hex
        path = self.video_dir / f"{video_id}.mp4"
        try:
            self.video_dir.mkdir(parents=True, exist_ok=True)
            file.save(path)
        except OSError as exc:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            raise ApiError(500, "upload_failed", "Upload could not be saved") from exc
        try:
            probe_video(path)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            raise ApiError(415, "unsupported_video", "MP4 video could not be decoded")
        self.selected = video_id
        return video_id

    def _get_encoder(self):
        if self.encoder is None:
            self.encoder = self.encoder_factory(
                self.model_id, self.revision, self.device)
        return self.encoder

    def _get_detector_backend(self, model_id: str = "yolov8n.pt"):
        if self.detector_backend is None:
            with self.detector_lock:
                if self.detector_backend is None:
                    from retrieval.detector import UltralyticsYOLOBackend
                    factory = self.detector_backend_factory or UltralyticsYOLOBackend
                    self.detector_backend = factory(model_id=model_id)
        return self.detector_backend

    @staticmethod
    def _signature(path: Path) -> tuple[int, int]:
        stat = path.stat()
        return stat.st_size, stat.st_mtime_ns

    def _cache(self, video_id: str, path: Path, entry) -> None:
        from retrieval.lite_core import EncoderSpec, LiteRetriever

        retriever = LiteRetriever(
            entry, {"clip": EncoderSpec(self.model_id, self.revision)})
        if entry.video_id != video_id or any(
                entry.raws[rid].video_id != video_id for rid in entry.index.ids):
            raise ApiError(409, "index_expired", "Saved index does not match video")
        sig = self._signature(path)
        with self.state_lock:
            if self.source_signatures.get(video_id) != sig:
                self.frame_lumas.pop(video_id, None)
            self.entries[video_id] = entry
            self.retrievers[video_id] = retriever
            self.source_signatures[video_id] = sig

    def _get_frame_lumas(self, video_id: str, path: Path, entry) -> dict[str, float]:
        cached = self.frame_lumas.get(video_id)
        if cached is not None:
            return cached
        with self.luma_lock:
            cached = self.frame_lumas.get(video_id)
            if cached is not None:
                return cached
            import cv2
            import numpy as np
            from ingestion.schemas import frame_jpeg_bytes

            lumas: dict[str, float] = {}
            pending_by_idx: list[tuple[int, str]] = []
            pending_fallback: list[str] = []

            for fid in entry.index.ids:
                raw = entry.raws.get(fid)
                if raw is None:
                    continue
                if raw.image_bytes is not None:
                    try:
                        gray = cv2.imdecode(
                            np.frombuffer(raw.image_bytes, np.uint8),
                            cv2.IMREAD_GRAYSCALE,
                        )
                        if gray is not None:
                            lumas[fid] = float(np.mean(gray))
                            continue
                    except Exception:
                        pass
                if raw.frame_idx is not None:
                    pending_by_idx.append((int(raw.frame_idx), fid))
                else:
                    pending_fallback.append(fid)

            if pending_by_idx and path.is_file():
                cap = cv2.VideoCapture(str(path))
                if cap.isOpened():
                    try:
                        pending_by_idx.sort(key=lambda item: item[0])
                        pos = 0
                        for target_idx, fid in pending_by_idx:
                            delta = target_idx - pos
                            if 0 <= delta <= 35:
                                ok_step = True
                                while pos < target_idx:
                                    if not cap.grab():
                                        ok_step = False
                                        break
                                    pos += 1
                                if ok_step and cap.grab():
                                    pos += 1
                                    ok, bgr = cap.retrieve()
                                else:
                                    ok, bgr = False, None
                            else:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                                ok, bgr = cap.read()
                                pos = target_idx + 1
                            if ok and bgr is not None:
                                gray = (
                                    cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                                    if bgr.ndim == 3
                                    else bgr
                                )
                                lumas[fid] = float(np.mean(gray))
                            else:
                                pending_fallback.append(fid)
                    finally:
                        cap.release()
                else:
                    pending_fallback.extend(fid for _, fid in pending_by_idx)
            else:
                pending_fallback.extend(fid for _, fid in pending_by_idx)

            for fid in pending_fallback:
                if fid in lumas:
                    continue
                raw = entry.raws.get(fid)
                if raw is None:
                    continue
                try:
                    safe_raw = replace(raw, image_path=None, source_video=str(path))
                    img_bytes = frame_jpeg_bytes(safe_raw)
                    gray = cv2.imdecode(
                        np.frombuffer(img_bytes, np.uint8),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    if gray is not None:
                        lumas[fid] = float(np.mean(gray))
                except Exception:
                    pass

            self.frame_lumas[video_id] = lumas
            return lumas

    def _get_dark_frame_ids(
        self,
        video_id: str,
        path: Path,
        entry,
        luma_max: float | None = None,
    ) -> frozenset[str]:
        thresh = self.dark_frame_luma_max if luma_max is None else luma_max
        if thresh is None:
            return frozenset()
        lumas = self._get_frame_lumas(video_id, path, entry)
        limit = float(thresh)
        return frozenset(fid for fid, luma in lumas.items() if luma <= limit)

    def _load_saved(self, video_id: str, path: Path):
        from retrieval.video_engine import VideoIndexEntry

        directory = self.index_root / video_id
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            if (directory / "entry.pkl").exists():
                raise ApiError(409, "index_incomplete", "Saved index is incomplete")
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            validate_manifest(manifest, path, self.model_id, self.revision)
            sampling = manifest.get("sampling", {})
            if (sampling.get("every_s") != self.sample_every_s or
                    sampling.get("max_frames") != self.max_frames or
                    sampling.get("budget_strategy") != "uniform_full_video_v1" or
                    sampling.get("hist_duplicate_threshold") !=
                    self.hist_duplicate_threshold or
                    manifest.get("dedup", {}).get("similarity_threshold") !=
                    self.dedup_threshold):
                raise ValueError("index config changed")
            entry = VideoIndexEntry.load(directory)
            self._cache(video_id, path, entry)
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as exc:
            raise ApiError(409, "index_expired", "Saved index is missing or expired") from exc
        return entry

    def _checked_entry(self, video_id: str, path: Path):
        entry = self.entries.get(video_id)
        if entry is None:
            entry = self._load_saved(video_id, path)
        if entry is None:
            raise ApiError(409, "index_missing", "Index this video before searching")
        if self._signature(path) != self.source_signatures[video_id]:
            raise ApiError(409, "index_expired", "Video changed; rebuild its index")
        return entry

    def _index_video_locked(self, video_id: str, path: Path, *,
                            rebuild: bool = False,
                            rebuild_if_stale: bool = False) -> dict:
        try:
            if not rebuild:
                entry = self.entries.get(video_id)
                if entry is not None:
                    try:
                        self._checked_entry(video_id, path)
                    except ApiError as exc:
                        if not (rebuild_if_stale and exc.code in {
                                "index_missing", "index_incomplete", "index_expired"}):
                            raise
                        entry = None
                if entry is None:
                    try:
                        entry = self._load_saved(video_id, path)
                    except ApiError as exc:
                        if not (rebuild_if_stale and exc.code in {
                                "index_missing", "index_incomplete", "index_expired"}):
                            raise
                        entry = None
                if entry is not None:
                    self._set_progress(status="ready", count=entry.num_indexed)
                    return {"video_id": video_id, "cached": True,
                            "frames": entry.num_indexed, "sampled": entry.num_sampled}
            source = probe_video(path)
            effective_every_s = self.sample_every_s
            if self.max_frames is not None and source["frame_count"] > 0:
                frame_step = math.ceil(source["frame_count"] / self.max_frames)
                effective_every_s = max(
                    self.sample_every_s, frame_step / source["fps"])
            encoder = self._get_encoder()
            self.engine.set_encoders([encoder])
            started = time.perf_counter()

            def on_progress(count, elapsed):
                self._set_progress(count=count, elapsed_s=round(elapsed, 3))

            entry = self.engine.index_video(
                path, self.index_root / video_id / "frames", video_id=video_id,
                sample_every_s=effective_every_s, progress_cb=on_progress)
            index_seconds = round(time.perf_counter() - started, 3)
            entry.index.encoder_metadata = {
                "clip": {"id": self.model_id, "revision": self.revision}}
            directory = self.index_root / video_id
            entry.save(directory)
            manifest = {
                "schema_version": 1,
                "video": {"video_id": video_id, "sha256": sha256_file(path),
                          "size_bytes": path.stat().st_size, **source},
                "model": {"id": self.model_id, "revision": self.revision},
                "sampling": {"every_s": self.sample_every_s,
                             "effective_every_s": effective_every_s,
                             "budget_strategy": "uniform_full_video_v1",
                             "max_frames": self.max_frames,
                             "decode_backend": "cv2",
                             "hist_duplicate_threshold":
                             self.hist_duplicate_threshold},
                "dedup": {"similarity_threshold": self.dedup_threshold},
                "n_sampled": entry.num_sampled,
                "n_indexed": entry.num_indexed,
                "index_seconds": index_seconds,
            }
            temporary = directory / "manifest.json.tmp"
            temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            temporary.replace(directory / "manifest.json")
            self._cache(video_id, path, entry)
            self._set_progress(status="ready", count=entry.num_indexed,
                               elapsed_s=index_seconds)
            return {"video_id": video_id, "cached": False,
                    "frames": entry.num_indexed, "sampled": entry.num_sampled}
        except ApiError as exc:
            self._set_progress(status="error", error_code=exc.code)
            raise
        except (MemoryError, RuntimeError, OSError, ValueError) as exc:
            oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
            code = "model_oom" if oom else "index_failed"
            self._set_progress(status="error", error_code=code)
            raise ApiError(503 if oom else 500, code,
                           "Model ran out of memory" if oom else "Indexing failed") from exc

    def index(self, video_id: str, *, rebuild: bool = False) -> dict:
        path = self._video_path(video_id)
        if not self.index_lock.acquire(blocking=False):
            raise ApiError(409, "index_busy", "Indexing or search is already running")
        self._set_progress(status="indexing", video_id=video_id,
                           count=0, elapsed_s=0.0, error_code=None,
                           batch_current=None, batch_total=None)
        try:
            return self._index_video_locked(
                video_id, path, rebuild=rebuild, rebuild_if_stale=False)
        finally:
            self.index_lock.release()

    def index_all(self, *, rebuild: bool = False) -> dict:
        if not self.index_lock.acquire(blocking=False):
            raise ApiError(409, "index_busy", "Indexing or search is already running")
        try:
            video_ids = self.list_videos()
            if not video_ids:
                return {"total_videos": 0, "indexed": [], "cached": [], "failed": []}
            indexed: list[str] = []
            cached: list[str] = []
            failed: list[dict] = []
            total = len(video_ids)
            for i, video_id in enumerate(video_ids, 1):
                self._set_progress(
                    batch_current=i, batch_total=total,
                    status="indexing", video_id=video_id,
                    count=0, elapsed_s=0.0, error_code=None)
                try:
                    path = self._video_path(video_id)
                    result = self._index_video_locked(
                        video_id, path, rebuild=rebuild, rebuild_if_stale=True)
                    (cached if result["cached"] else indexed).append(video_id)
                except ApiError as exc:
                    if exc.code == "model_oom":
                        raise
                    failed.append({"video_id": video_id, "code": exc.code,
                                   "message": exc.message})
            final_status = "error" if (failed and not indexed and not cached) else "ready"
            self._set_progress(status=final_status, batch_current=None, batch_total=None)
            return {"total_videos": total, "indexed": indexed,
                    "cached": cached, "failed": failed}
        finally:
            self._set_progress(batch_current=None, batch_total=None)
            self.index_lock.release()

    def _prepare_query(self, query: str) -> str:
        return unicodedata.normalize("NFC", query) if self.normalize_queries else query

    def search(self, video_id: str, query: str, top_k: int):
        path = self._video_path(video_id)
        if not self.index_lock.acquire(blocking=False):
            raise ApiError(409, "index_busy", "Indexing or search is already running")
        try:
            entry = self._checked_entry(video_id, path)
            candidate_k = (entry.num_indexed if self.keyframe_min_gap_s > 0
                           and entry.num_indexed else top_k)
            query = self._prepare_query(query)
            ranked = self.retrievers[video_id].search_text(
                query, {"clip": self._get_encoder()}, top_k=candidate_k)
            return diversify_keyframe_results(
                ranked, top_k=top_k, min_gap_s=self.keyframe_min_gap_s)
        except ApiError:
            raise
        except (MemoryError, RuntimeError, ValueError) as exc:
            oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
            raise ApiError(503 if oom else 500,
                           "model_oom" if oom else "search_failed",
                           "Model ran out of memory" if oom else "Search failed") from exc
        finally:
            self.index_lock.release()

    def search_all(self, query: str, top_k: int):
        """Rank saved, valid video indexes together with one text embedding."""
        if not self.index_lock.acquire(blocking=False):
            raise ApiError(409, "index_busy", "Indexing or search is already running")
        try:
            video_ids = self.list_videos()
            available = []
            skipped = []
            for video_id in video_ids:
                try:
                    path = self._video_path(video_id)
                    entry = self._checked_entry(video_id, path)
                    available.append((video_id, entry))
                except ApiError as exc:
                    if exc.code not in {"index_missing", "index_incomplete", "index_expired"}:
                        raise
                    skipped.append({"video_id": video_id, "reason": exc.code})
            if not available:
                raise ApiError(409, "index_missing", "Index a video before searching")

            query = self._prepare_query(query)
            vector = self._get_encoder().encode_text(query)
            ranked = []
            for video_id, entry in available:
                candidate_k = entry.num_indexed if self.keyframe_min_gap_s > 0 else top_k
                video_hits = self.retrievers[video_id].search_vectors(
                    {"clip": vector}, top_k=max(1, candidate_k))
                ranked.extend(diversify_keyframe_results(
                    video_hits, top_k=top_k, min_gap_s=self.keyframe_min_gap_s))
            ranked.sort(key=lambda hit: (-hit.score, hit.video_id, hit.frame_id))
            hits = diversify_keyframe_results(
                ranked, top_k=top_k, min_gap_s=self.keyframe_min_gap_s)
            return {"hits": hits, "total_videos": len(video_ids),
                    "searched_videos": len(available), "skipped": skipped}
        except ApiError:
            raise
        except (MemoryError, RuntimeError, ValueError) as exc:
            oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
            raise ApiError(503 if oom else 500,
                           "model_oom" if oom else "search_failed",
                           "Model ran out of memory" if oom else "Search failed") from exc
        finally:
            self.index_lock.release()

    def search_temporal(self, video_id: str, query: str, top_k: int = 5,
                        use_detector: bool = False, detector_backend=None):
        import cv2
        import numpy as np
        from ingestion.schemas import frame_jpeg_bytes
        from retrieval.detector import DetectorConfig, attach_moment_detections
        from retrieval.lite_core import EncoderSpec
        from retrieval.object_reranker import ObjectRerankConfig, parse_vietnamese_query_objects, rerank_temporal_moments
        from retrieval.temporal import TemporalBaselineRetriever, TemporalConfig

        path = self._video_path(video_id)
        if not self.index_lock.acquire(blocking=False):
            raise ApiError(409, "index_busy", "Indexing or search is already running")
        try:
            entry = self._checked_entry(video_id, path)
            encoder = self._get_encoder()
            specs = {"clip": EncoderSpec(self.model_id, self.revision)}

            # Determine duration from manifest or max indexed timestamp
            duration = 0.0
            manifest_file = self.index_root / video_id / "manifest.json"
            if manifest_file.is_file():
                try:
                    m_data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    duration = float(m_data.get("video", {}).get("duration_s", 0.0))
                except Exception:
                    pass
            if duration <= 0.0:
                duration = float(max(entry.index.timestamps, default=0.0)) + 1.0

            temporal_cfg = TemporalConfig(
                top_k=top_k,
                dark_frame_luma_max=self.dark_frame_luma_max,
                peak_window_cap_s=self.temporal_peak_cap_s,
            )
            dark_frame_ids = self._get_dark_frame_ids(
                video_id, path, entry, temporal_cfg.dark_frame_luma_max
            )
            retriever = TemporalBaselineRetriever(
                entry,
                specs,
                config=temporal_cfg,
                dark_frame_ids=dark_frame_ids,
            )
            query = self._prepare_query(query)
            moments = retriever.search_temporal_text(
                query, {"clip": encoder}, video_duration=duration, video_id=video_id
            )
            query_spec = parse_vietnamese_query_objects(query)

            if use_detector and moments and query_spec.mapping_supported:
                det_cfg = DetectorConfig(enabled=True, allowed_classes=query_spec.target_classes)
                active_backend = (
                    detector_backend
                    if detector_backend is not None
                    else self._get_detector_backend(det_cfg.model_id)
                )
                # Decode candidate frames only on detection cache misses
                needed_ids = list(dict.fromkeys(
                    fid for m in moments for fid in m.evidence_frame_ids if fid in entry.raws
                ))
                frame_images: dict[str, np.ndarray] = {}
                frame_ts: dict[str, float] = {}
                for fid in needed_ids:
                    raw = entry.raws[fid]
                    ts = float(raw.timestamp)
                    frame_ts[fid] = ts
                    cache_key = self.detection_cache.make_key(
                        video_id=video_id,
                        frame_id=fid,
                        timestamp=ts,
                        model_id=det_cfg.model_id,
                        conf_threshold=float(det_cfg.conf_threshold),
                        iou_threshold=float(det_cfg.iou_threshold),
                        imgsz=int(det_cfg.imgsz),
                    )
                    if self.detection_cache.get(cache_key) is not None:
                        continue
                    try:
                        safe_raw = replace(raw, image_path=None, source_video=str(path))
                        img_bytes = frame_jpeg_bytes(safe_raw)
                        arr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
                        if arr is not None:
                            frame_images[fid] = arr
                    except Exception:
                        pass

                moments_with_dets = attach_moment_detections(
                    moments,
                    frame_images,
                    config=det_cfg,
                    backend=active_backend,
                    cache=self.detection_cache,
                    frame_timestamps=frame_ts,
                )
                rerank_cfg = ObjectRerankConfig(enabled=True)
                reranked_moments, provenances, _ = rerank_temporal_moments(
                    moments_with_dets, query, config=rerank_cfg
                )
                return {
                    "video_id": video_id,
                    "query": query,
                    "mode": "temporal_object",
                    "video_duration": duration,
                    "query_analysis": query_spec.to_dict(),
                    "moments": reranked_moments,
                    "provenances": [p.to_dict() for p in provenances],
                }

            return {
                "video_id": video_id,
                "query": query,
                "mode": "temporal_only",
                "video_duration": duration,
                "query_analysis": query_spec.to_dict(),
                "moments": moments,
                "provenances": [],
            }
        except ApiError:
            raise
        except (MemoryError, RuntimeError, ValueError) as exc:
            oom = isinstance(exc, MemoryError) or "out of memory" in str(exc).lower()
            raise ApiError(503 if oom else 500,
                           "model_oom" if oom else "search_failed",
                           "Model ran out of memory" if oom else "Search failed") from exc
        finally:
            self.index_lock.release()

    def frame(self, video_id: str, frame_id: str) -> bytes:
        from ingestion.schemas import frame_jpeg_bytes

        path = self._video_path(video_id)
        with self.state_lock:
            entry = self.entries.get(video_id)
            cached_sig = self.source_signatures.get(video_id)
        if entry is not None:
            if cached_sig is None or self._signature(path) != cached_sig:
                raise ApiError(409, "index_expired", "Video changed; rebuild its index")
        else:
            if not self.index_lock.acquire(blocking=False):
                raise ApiError(409, "index_busy", "Indexing or search is already running")
            try:
                entry = self._checked_entry(video_id, path)
            finally:
                self.index_lock.release()
        if frame_id not in entry.index.ids or frame_id not in entry.raws:
            raise ApiError(404, "frame_not_found", "Frame not found")
        raw = entry.raws[frame_id]
        # Never follow image/source paths stored inside an index through HTTP.
        safe_raw = replace(raw, image_path=None, source_video=str(path))
        # Decode after releasing all locks so result thumbnails can load together.
        try:
            data = frame_jpeg_bytes(safe_raw)
        except (OSError, ValueError) as exc:
            raise ApiError(404, "frame_unavailable", "Frame image unavailable") from exc
        if not data:
            raise ApiError(404, "frame_unavailable", "Frame image unavailable")
        return data


def create_lite_app(*, video_dir: str | Path | None = None,
                    index_root: str | Path | None = None,
                    encoder_factory=None, detector_backend_factory=None,
                    model_id: str = DEFAULT_MODEL,
                    revision: str = DEFAULT_REVISION, device: str = "auto",
                    sample_every_s: float = 0.5, max_frames: int | None = 512,
                    hist_duplicate_threshold: float = 1.0,
                    dedup_threshold: float = 1.0,
                    max_upload_bytes: int = 512 * 1024 * 1024) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = max_upload_bytes
    service = LiteService(
        video_dir=video_dir or _ROOT / "data" / "videos",
        index_root=index_root or _ROOT / "artifacts" / "indexes",
        encoder_factory=encoder_factory,
        detector_backend_factory=detector_backend_factory,
        model_id=model_id, revision=revision,
        device=device, sample_every_s=sample_every_s, max_frames=max_frames,
        hist_duplicate_threshold=hist_duplicate_threshold,
        dedup_threshold=dedup_threshold)
    app.extensions["lite_service"] = service

    @app.get("/")
    def home():
        return send_from_directory(_UI_DIR, "lite_index.html")

    @app.get("/lite.css")
    def stylesheet():
        return send_from_directory(_UI_DIR, "lite.css")

    @app.get("/lite.js")
    def script():
        return send_from_directory(_UI_DIR, "lite.js")

    @app.errorhandler(ApiError)
    def api_error(exc: ApiError):
        return jsonify(error={"code": exc.code, "message": exc.message}), exc.status

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(exc):
        return jsonify(error={"code": "upload_too_large",
                              "message": "Video exceeds upload limit"}), 413

    def body() -> dict:
        data = request.get_json(silent=True)
        if data is None:
            return {}
        if not isinstance(data, dict):
            raise ApiError(400, "invalid_request", "Expected a JSON object")
        return data

    @app.get("/api/lite/health")
    def health():
        return jsonify(ok=True, selected_video=service.selected,
                       indexed_videos=len(service.entries))

    @app.get("/api/lite/videos")
    def videos():
        video_ids = service.list_videos()
        return jsonify(videos=video_ids, selected_video=service.selected,
                       saved_index_videos=service.list_saved_index_videos(video_ids))

    @app.post("/api/lite/upload")
    def upload():
        video_id = service.upload(request.files.get("video"))
        return jsonify(video_id=video_id, selected=True), 201

    @app.post("/api/lite/select")
    def select():
        video_id = service.select(body().get("video_id"))
        return jsonify(video_id=video_id, selected=True)

    @app.post("/api/lite/index")
    def index():
        data = body()
        video_id = service.resolve_id(data.get("video_id"))
        rebuild = data.get("rebuild", False)
        if not isinstance(rebuild, bool):
            raise ApiError(400, "invalid_rebuild", "rebuild must be a boolean")
        result = service.index(video_id, rebuild=rebuild)
        ids = service.entries[video_id].index.ids
        result["poster_url"] = (url_for("frame", video_id=video_id, frame_id=ids[0])
                                if ids else None)
        return jsonify(result)

    @app.post("/api/lite/index_all")
    def index_all():
        data = body()
        rebuild = data.get("rebuild", False)
        if not isinstance(rebuild, bool):
            raise ApiError(400, "invalid_rebuild", "rebuild must be a boolean")
        return jsonify(service.index_all(rebuild=rebuild))

    @app.get("/api/lite/progress")
    def progress():
        return jsonify(service.progress())

    @app.post("/api/lite/search")
    def search():
        data = body()
        query = data.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ApiError(400, "invalid_query", "Enter a text query (1–512 characters)")
        top_k = data.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ApiError(400, "invalid_top_k", "top_k must be between 1 and 50")
        video_id = service.resolve_id(data.get("video_id"))
        hits = service.search(video_id, query.strip(), top_k)
        results = [{"rank": hit.rank, "score": hit.score,
                    "score_kind": hit.score_kind, "video_id": hit.video_id,
                    "frame_id": hit.frame_id, "timestamp": hit.timestamp,
                    "image_url": url_for("frame", video_id=video_id,
                                         frame_id=hit.frame_id)}
                   for hit in hits]
        return jsonify(video_id=video_id, query=query.strip(), results=results)

    @app.post("/api/lite/search_all")
    def search_all():
        data = body()
        query = data.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ApiError(400, "invalid_query", "Enter a text query (1–512 characters)")
        top_k = data.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 50:
            raise ApiError(400, "invalid_top_k", "top_k must be between 1 and 50")
        outcome = service.search_all(query.strip(), top_k)
        results = [{"rank": hit.rank, "score": hit.score,
                    "score_kind": hit.score_kind, "video_id": hit.video_id,
                    "frame_id": hit.frame_id, "timestamp": hit.timestamp,
                    "image_url": url_for("frame", video_id=hit.video_id,
                                         frame_id=hit.frame_id)}
                   for hit in outcome.pop("hits")]
        return jsonify(query=query.strip(), results=results, **outcome)

    @app.post("/api/lite/temporal_search")
    def temporal_search():
        data = body()
        query = data.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 512:
            raise ApiError(400, "invalid_query", "Enter a text query (1–512 characters)")
        top_k = data.get("top_k", 5)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 20:
            raise ApiError(400, "invalid_top_k", "top_k must be between 1 and 20")
        use_detector = bool(data.get("use_detector", False))
        video_id = service.resolve_id(data.get("video_id"))

        outcome = service.search_temporal(video_id, query.strip(), top_k=top_k, use_detector=use_detector)
        results = []
        for idx, m in enumerate(outcome["moments"]):
            primary_id = getattr(m, "peak_frame_id", None) or (m.evidence_frame_ids[0] if m.evidence_frame_ids else "")
            primary_ts = getattr(m, "peak_timestamp", None)
            if primary_ts is None:
                primary_ts = m.t_start
            prov = outcome["provenances"][idx] if idx < len(outcome["provenances"]) else None
            results.append({
                "rank": m.rank,
                "video_id": m.video_id,
                "t_start": m.t_start,
                "t_end": m.t_end,
                "peak_frame_id": getattr(m, "peak_frame_id", None),
                "peak_timestamp": float(primary_ts),
                "score": m.score,
                "score_type": m.score_type,
                "evidence_frame_ids": list(m.evidence_frame_ids),
                "primary_frame_id": primary_id,
                "image_url": url_for("frame", video_id=video_id, frame_id=primary_id) if primary_id else None,
                "detections": [dict(d) for d in m.detections] if m.detections is not None else None,
                "provenance": prov,
            })

        return jsonify(
            video_id=video_id,
            query=query.strip(),
            mode=outcome["mode"],
            video_duration=outcome["video_duration"],
            query_analysis=outcome["query_analysis"],
            results=results,
        )

    @app.get("/api/lite/frames/<video_id>/<path:frame_id>")
    def frame(video_id: str, frame_id: str):
        return send_file(BytesIO(service.frame(video_id, frame_id)),
                         mimetype="image/jpeg")

    @app.get("/api/lite/videos/<video_id>/stream")
    def stream(video_id: str):
        path = service._video_path(video_id)
        return send_file(path, mimetype="video/mp4", conditional=True)

    return app


if __name__ == "__main__":
    create_lite_app().run(host="127.0.0.1", port=5000, threaded=True)
