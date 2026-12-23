"""Plot five full-series Dev cases from a completed controlled evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


CASE_IDS = ("v2-vi-010", "v2-vi-018", "v2-vi-021", "v2-vi-034", "v2-vi-024")


def plot(labels: Path, measurements: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = {row["query_id"]: row for row in json.loads(labels.read_text(encoding="utf-8"))}
    report = json.loads((measurements / "report.json").read_text(encoding="utf-8"))
    predictions = {row["query_id"]: row["predictions"]
                   for row in report["reports"]["rewind"]["per_query"]}
    output.mkdir(parents=True, exist_ok=True)
    for query_id in CASE_IDS:
        with (measurements / f"{query_id}.csv").open(encoding="utf-8", newline="") as file:
            rows = sorted(csv.DictReader(file), key=lambda row: float(row["timestamp_s"]))
        times = [float(row["timestamp_s"]) for row in rows]
        cosine = [float(row["cosine"]) for row in rows]
        smoothed = [float(row["smoothed"]) if row["smoothed"] else float("nan")
                    for row in rows]
        peaks = [i for i, row in enumerate(rows) if row["peak"] == "True"]
        fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
        ax.scatter(times, cosine, s=10, color="#62738d", alpha=0.65, label="Cosine gốc")
        ax.plot(times, smoothed, color="#204d81", linewidth=1.15, label="Cosine làm mượt")
        ax.scatter([times[i] for i in peaks], [smoothed[i] for i in peaks],
                   marker="^", s=28, color="#602a9c", label="Đỉnh trước NMS")
        for i, (start, end) in enumerate(source[query_id]["time_windows"]):
            ax.axvspan(start, end, color="#199b78", alpha=0.19,
                       label="Ground Truth" if i == 0 else None)
        if predictions[query_id]:
            first = predictions[query_id][0]
            ax.axvspan(first["t_start"], first["t_end"], color="#e97926", alpha=0.22,
                       label="Đoạn hạng 1")
        ax.set(title=f'{source[query_id]["video_id"]} ({query_id})',
               xlabel="Thời gian trong video (s)", ylabel="Điểm cosine")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
                  frameon=False, fontsize=9)
        fig.savefig(output / f"{query_id}.png", dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    plot(**vars(parser.parse_args()))
