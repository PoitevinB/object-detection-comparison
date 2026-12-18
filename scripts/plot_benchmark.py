"""Draw the accuracy and speed chart of the README from the benchmark results."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_PATH = Path("docs/benchmark.csv")
CHART_PATH = Path("docs/benchmark.png")

DISPLAY_NAMES = {
    "ssdlite": "SSDLite",
    "fasterrcnn": "Faster R-CNN",
    "yolo": "YOLO26s",
    "rtdetr": "RT-DETR-L",
}
TIME_TICKS_MS = [5, 10, 20, 50, 100, 200]

POINT_COLOR = "#257de0"
TEXT_COLOR = "#191919"
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"


def main() -> None:
    with RESULTS_PATH.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    figure, axes = plt.subplots(figsize=(7, 4), layout="constrained")
    for row in rows:
        time_ms = float(row["median_inference_ms"])
        mean_average_precision = float(row["map"]) * 100
        axes.scatter(time_ms, mean_average_precision, s=80, color=POINT_COLOR, zorder=2)
        axes.annotate(
            DISPLAY_NAMES[row["model"]],
            (time_ms, mean_average_precision),
            xytext=(0, -10),
            textcoords="offset points",
            ha="center",
            va="top",
            color=TEXT_COLOR,
        )

    # Times range from 10 to 170 ms: a linear axis would squeeze the fast models.
    axes.set_xscale("log")
    axes.set_xlim(TIME_TICKS_MS[0], 300)
    axes.set_xticks(TIME_TICKS_MS, labels=TIME_TICKS_MS)
    axes.minorticks_off()
    axes.set_ylim(0, 60)
    axes.set_xlabel(
        "Median time per image (ms, log scale), lower is better",
        color=SECONDARY_TEXT_COLOR,
    )
    axes.set_ylabel("COCO mAP, higher is better", color=SECONDARY_TEXT_COLOR)
    axes.tick_params(colors=SECONDARY_TEXT_COLOR, length=0)
    axes.grid(color=GRID_COLOR, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)

    figure.savefig(CHART_PATH, dpi=200)


if __name__ == "__main__":
    main()
