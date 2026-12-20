"""Mốc ngẫu nhiên cho các chỉ số của benchmark: hệ thống tốt hơn "bốc thăm" bao nhiêu?

Không có mốc này thì một con số như "R@5 tIoU≥0,5 = 23%" không đọc được: với video ngắn và đoạn dự
đoán dài, năm đoạn ngẫu nhiên đã phủ gần hết video. Mốc này dùng CÙNG đầu ra về hình dạng với hệ
thống, chỉ thay vị trí bằng ngẫu nhiên đều:

  * Đoạn thời gian: mỗi hạng r của hệ thống được thay bằng một đoạn ngẫu nhiên CÙNG ĐỘ DÀI với đoạn
    hạng r của hệ thống, đặt đều ngẫu nhiên trong video. Không dùng thông tin nào về nội dung.
  * Keyframe: 5 frame ngẫu nhiên trong lưới lấy mẫu (0,5 giây; tối đa 512 frame mỗi video), cách nhau
    ít nhất `--min-gap-s` giây (cùng quy tắc của benchmark), bù thêm nếu không đủ chỗ.

Chỉ chạy trên `dev`: `test` đã bị khóa, không dùng. Kết quả là kỳ vọng qua mô phỏng (seed cố định),
kèm xác suất để một hệ thống ngẫu nhiên đạt số đúng bằng hoặc hơn hệ thống thật (Poisson-binomial theo
xác suất từng truy vấn; coi các truy vấn độc lập, giống McNemar).

    python -m evaluation.random_baseline --report docs/benchmark-results/rq1-kaggle-t4-reviewed-dev-vi.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

MAX_FRAMES = 512
SAMPLE_EVERY_S = 0.5
K = 5
BINARY = (("Hit@1", "hit@1", "keyframe"), ("Hit@5", "hit@5", "keyframe"),
          ("R@1 tIoU≥0,3", "r@1_tiou_0.3", "temporal"), ("R@1 tIoU≥0,5", "r@1_tiou_0.5", "temporal"),
          ("R@5 tIoU≥0,3", "r@5_tiou_0.3", "temporal"), ("R@5 tIoU≥0,5", "r@5_tiou_0.5", "temporal"))


def frame_times(duration: float) -> np.ndarray:
    """Lưới lấy mẫu của benchmark: mỗi 0,5 giây, giãn ra để không vượt 512 frame."""
    n = max(1, min(MAX_FRAMES, int(duration / SAMPLE_EVERY_S)))
    return np.arange(n) * (duration / n)


def best_iou(starts: np.ndarray, ends: np.ndarray,
             truth: Sequence[Sequence[float]]) -> np.ndarray:
    """tIoU lớn nhất của mỗi đoạn (starts, ends) với các cửa sổ đáp án [start, end)."""
    best = np.zeros(len(starts))
    for g0, g1 in truth:
        inter = np.clip(np.minimum(ends, g1) - np.maximum(starts, g0), 0.0, None)
        union = (ends - starts) + (g1 - g0) - inter
        best = np.maximum(best, np.where(union > 0, inter / union, 0.0))
    return best


def sample_windows(rng: np.random.Generator, duration: float,
                   lengths: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Mỗi đoạn có độ dài cho trước (cắt về độ dài video) và vị trí đều ngẫu nhiên trong video."""
    length = np.minimum(np.asarray(lengths, dtype=float), duration)
    starts = rng.uniform(0.0, 1.0, size=len(length)) * (duration - length)
    return starts, starts + length


def sample_keyframes(rng: np.random.Generator, times: np.ndarray, k: int = K,
                     min_gap_s: float = 5.0) -> list[float]:
    """k frame ngẫu nhiên cách nhau >= min_gap_s; thiếu chỗ thì bù frame ngẫu nhiên còn lại
    (giống 'minimum gap with backfill' của benchmark). Luôn dừng: duyệt hoán vị đúng một lần."""
    order = rng.permutation(len(times))
    chosen: list[float] = []
    skipped: list[float] = []
    for index in order:
        t = float(times[index])
        if all(abs(t - u) >= min_gap_s for u in chosen):
            chosen.append(t)
            if len(chosen) == k:
                return chosen
        else:
            skipped.append(t)
    return chosen + skipped[:k - len(chosen)]


def poisson_binomial_tail(probs: Sequence[float], k: int) -> float:
    """P(tổng các biến Bernoulli độc lập >= k), bằng quy hoạch động."""
    if k <= 0:
        return 1.0
    if k > len(probs):
        return 0.0
    dist = np.zeros(len(probs) + 1)
    dist[0] = 1.0
    for p in probs:
        dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
        dist[0] *= (1 - p)
    return float(dist[k:].sum())


def simulate_query(rng: np.random.Generator, row: Mapping, duration: float, *,
                   lengths: Sequence[float], n_sim: int, min_gap_s: float) -> dict[str, float]:
    """Xác suất (kỳ vọng) từng chỉ số nhị phân và mIoU của MỘT truy vấn dưới mốc ngẫu nhiên."""
    truth = row["time_windows"]
    times = frame_times(duration)
    inside = np.array([any(g0 <= t < g1 for g0, g1 in truth) for t in times])
    acc = {key: 0.0 for _, key, _ in BINARY}
    miou = 0.0
    for _ in range(n_sim):
        if lengths:
            starts, ends = sample_windows(rng, duration, lengths)
            iou = best_iou(starts, ends, truth)
            miou += iou[0]
            acc["r@1_tiou_0.3"] += iou[0] >= 0.3
            acc["r@1_tiou_0.5"] += iou[0] >= 0.5
            acc["r@5_tiou_0.3"] += iou.max() >= 0.3
            acc["r@5_tiou_0.5"] += iou.max() >= 0.5
        picks = sample_keyframes(rng, times, K, min_gap_s)
        flags = [any(g0 <= t < g1 for g0, g1 in truth) for t in picks]
        acc["hit@1"] += bool(flags and flags[0])
        acc["hit@5"] += any(flags)
    out = {key: value / n_sim for key, value in acc.items()}
    out["miou"] = miou / n_sim
    out["_frac_frames_inside"] = float(inside.mean()) if len(inside) else 0.0
    return out


def system_counts(report: Mapping, split: str) -> dict[str, float]:
    keyframe = [r for r in report["keyframe"]["per_query"] if r["split"] == split]
    ids = {r["query_id"] for r in keyframe}
    temporal = [r for r in report["temporal"]["per_query"] if r["query_id"] in ids]
    out: dict[str, float] = {}
    for _, key, source in BINARY:
        rows = keyframe if source == "keyframe" else temporal
        out[key] = float(sum(r[key] for r in rows))
    out["miou"] = float(np.mean([r["miou"] for r in temporal])) if temporal else 0.0
    return out


def run(report: Mapping, manifest: Mapping, *, split: str = "dev", n_sim: int = 2000,
        seed: int = 0, min_gap_s: float = 5.0) -> dict:
    if split != "dev":
        raise ValueError("mốc ngẫu nhiên chỉ chạy trên dev: test đã bị khóa, không dùng")
    durations = {v["video_id"]: v["duration_s"] for v in manifest["videos"]}
    rows = [r for r in report["keyframe"]["per_query"] if r["split"] == split]
    if not rows:
        raise ValueError(f"báo cáo không có truy vấn {split}")
    predictions = {r["query_id"]: r["predictions"] for r in report["temporal"]["per_query"]}
    rng = np.random.default_rng(seed)
    per_query = []
    for row in rows:
        lengths = [p["t_end"] - p["t_start"] for p in predictions.get(row["query_id"], [])][:K]
        per_query.append(simulate_query(rng, row, durations[row["video_id"]], lengths=lengths,
                                        n_sim=n_sim, min_gap_s=min_gap_s))
    system = system_counts(report, split)
    metrics = {}
    for label, key, _ in BINARY:
        probs = [q[key] for q in per_query]
        metrics[key] = {"label": label, "system": system[key],
                        "random_expected": float(sum(probs)),
                        "p_random_at_least_system": poisson_binomial_tail(probs, int(round(system[key])))}
    metrics["miou"] = {"label": "mIoU top 1", "system": system["miou"],
                       "random_expected": float(np.mean([q["miou"] for q in per_query]))}
    return {"split": split, "n_queries": len(rows), "n_simulations": n_sim, "seed": seed,
            "min_gap_s": min_gap_s, "metrics": metrics}


def to_markdown(results: Mapping[str, Mapping]) -> str:
    names = list(results)
    n = results[names[0]]["n_queries"]
    lines = [f"Mốc ngẫu nhiên trên `dev` ({n} truy vấn; {results[names[0]]['n_simulations']} lần mô phỏng, "
             f"seed {results[names[0]]['seed']}). Mỗi ô: hệ thống / ngẫu nhiên kỳ vọng; "
             "p = xác suất một hệ thống ngẫu nhiên đạt số đúng bằng hoặc hơn hệ thống thật.", "",
             "| Chỉ số | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for _, key, _ in BINARY:
        cells = []
        for name in names:
            m = results[name]["metrics"][key]
            p = m["p_random_at_least_system"]
            expected = f"{m['random_expected']:.1f}".replace(".", ",")
            p_text = "p<0,001" if p < 0.001 else "p=" + f"{p:.3f}".replace(".", ",")
            cells.append(f"{m['system']:.0f} / {expected} ({p_text})")
        lines.append(f"| {results[names[0]]['metrics'][key]['label']} | " + " | ".join(cells) + " |")
    cells = [f"{results[n_]['metrics']['miou']['system']:.3f} / {results[n_]['metrics']['miou']['random_expected']:.3f}"
             for n_ in names]
    lines.append("| mIoU top 1 | " + " | ".join(cells).replace(".", ",") + " |")
    lines += ["", "Mốc dùng đoạn ngẫu nhiên cùng độ dài với từng đoạn dự đoán của hệ thống, nên là mốc chặt: "
              "một mốc dùng đoạn ngắn hơn sẽ thấp hơn. p coi các truy vấn là độc lập."]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, action="append", required=True,
                        help="báo cáo benchmark (lặp lại được); tên cột lấy từ --name hoặc tên file")
    parser.add_argument("--name", action="append", default=[], help="tên cột, cùng thứ tự --report")
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/annotations/corpus_v2_manifest.json"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--simulations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-gap-s", type=float, default=5.0)
    parser.add_argument("--output", type=Path, help="lưu JSON")
    parser.add_argument("--markdown", type=Path, help="lưu bảng Markdown")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.name and len(args.name) != len(args.report):
        parser.error("--name phải có cùng số lượng với --report")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        results = {}
        for index, path in enumerate(args.report):
            name = args.name[index] if args.name else path.stem
            results[name] = run(json.loads(path.read_text(encoding="utf-8")), manifest,
                                split=args.split, n_sim=args.simulations, seed=args.seed,
                                min_gap_s=args.min_gap_s)
    except (OSError, ValueError, KeyError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2
    table = to_markdown(results)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(table + "\n", encoding="utf-8")
    sys.stdout.buffer.write((table + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
