"""Measure the accuracy and speed of the configured models on COCO images."""

import contextlib
import csv
import logging
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from detection_comparison.coco import (
    download_images,
    load_annotations,
    select_image_ids,
)
from detection_comparison.config import load_settings
from detection_comparison.main import SETTINGS_PATH
from detection_comparison.models import Detections, Detector, load_detector

COCO_DIR = Path("data/coco")
MAP_COLUMNS = ["map", "map_50", "map_75", "map_small", "map_medium", "map_large"]
RESULT_COLUMNS = [
    "model",
    "device",
    "images",
    *MAP_COLUMNS,
    "precision",
    "recall",
    "median_inference_ms",
    "peak_gpu_memory_mb",
]

# mAP covers all confidence levels, so almost every detection must be kept.
# 0.001 is the value Ultralytics uses for its own evaluation.
SCORE_THRESHOLD = 0.001
# Precision and recall are given at the display threshold of the notebook this
# project comes from.
PRECISION_RECALL_SCORE = 0.5

logger = logging.getLogger(__name__)


def to_coco_results(
    detections: Detections, image_id: int, category_ids: dict[str, int]
) -> list[dict]:
    """Convert detections to the COCO format, where boxes are x, y, width, height."""
    results = []
    for box, label, score in zip(
        detections.boxes, detections.labels, detections.scores, strict=True
    ):
        x_min, y_min, x_max, y_max = box.tolist()
        results.append(
            {
                "image_id": image_id,
                "category_id": category_ids[label],
                "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
                "score": float(score),
            }
        )
    return results


def compute_metrics(
    annotations: COCO, results: list[dict], image_ids: list[int]
) -> dict[str, float]:
    """Return the COCO box metrics, plus precision and recall, between 0 and 1."""
    # pycocotools prints its progress and has no option to disable it.
    with contextlib.redirect_stdout(None):
        evaluation = COCOeval(annotations, annotations.loadRes(results), "bbox")
        evaluation.params.imgIds = image_ids
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()

    # The first six values of stats are the average precisions, in this order.
    metrics = dict(zip(MAP_COLUMNS, evaluation.stats[:6].tolist(), strict=True))
    metrics["precision"], metrics["recall"] = compute_precision_recall(evaluation)
    return metrics


def compute_precision_recall(evaluation: COCOeval) -> tuple[float, float]:
    """Return precision and recall at PRECISION_RECALL_SCORE, for an IoU of 0.5.

    They describe everyday use, where only confident detections are shown:
    precision drops with false detections, recall drops with missed objects.
    """
    all_sizes = evaluation.params.areaRng[0]
    iou_50 = 0  # index of the 0.5 threshold in pycocotools results
    correct = detected = annotated = 0
    for result in evaluation.evalImgs:
        # One result per class, object size and image, None when there is nothing.
        if result is None or result["aRng"] != all_sizes:
            continue
        # "Ignored" objects are crowds, which COCO does not count either way.
        kept = (np.array(result["dtScores"]) >= PRECISION_RECALL_SCORE) & ~result[
            "dtIgnore"
        ][iou_50].astype(bool)
        detected += kept.sum()
        correct += (kept & (result["dtMatches"][iou_50] > 0)).sum()
        annotated += (np.array(result["gtIgnore"]) == 0).sum()
    precision = correct / detected if detected else 0.0
    return float(precision), float(correct / annotated)


def evaluate_model(
    detector: Detector, annotations: COCO, image_paths: dict[int, Path]
) -> dict[str, str | int]:
    """Run a model on every image, return its accuracy, speed and memory use."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    categories = annotations.loadCats(annotations.getCatIds())
    category_ids = {category["name"]: category["id"] for category in categories}

    # The first prediction is slower than the next ones, so it is not timed.
    first_image = Image.open(next(iter(image_paths.values()))).convert("RGB")
    detector.predict(first_image, SCORE_THRESHOLD)

    results = []
    durations_ms = []
    for image_id, image_path in image_paths.items():
        image = Image.open(image_path).convert("RGB")
        start = time.perf_counter()
        detections = detector.predict(image, SCORE_THRESHOLD)
        durations_ms.append((time.perf_counter() - start) * 1000)
        results += to_coco_results(detections, image_id, category_ids)

    metrics = compute_metrics(annotations, results, list(image_paths))
    return {
        "images": len(image_paths),
        **{name: f"{value:.3f}" for name, value in metrics.items()},
        # The median is less sensitive than the mean to other running programs.
        "median_inference_ms": f"{statistics.median(durations_ms):.1f}",
        # Zero on CPU.
        "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1e6),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings(SETTINGS_PATH)

    annotations = load_annotations(COCO_DIR)
    image_ids = select_image_ids(
        annotations.getImgIds(), settings.evaluation_image_count
    )
    image_paths = download_images(annotations, image_ids, COCO_DIR)

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    use_gpu = settings.device == "cuda"
    device_name = torch.cuda.get_device_name() if use_gpu else "cpu"
    results_path = settings.output_dir / "evaluation.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for model_name in settings.models:
            logger.info("Evaluating %s on %d images", model_name, len(image_paths))
            detector = load_detector(model_name, settings.device)
            row = evaluate_model(detector, annotations, image_paths)
            writer.writerow({"model": model_name, "device": device_name, **row})
            # Keep finished models if a later one is interrupted.
            file.flush()
            logger.info("%s: %s", model_name, row)
    logger.info("Results saved to %s", results_path)


if __name__ == "__main__":
    main()
