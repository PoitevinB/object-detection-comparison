"""Run the configured models on every image, save annotated images and a summary."""

import csv
import logging
import time
from pathlib import Path

from PIL import Image

from detection_comparison.config import Settings, load_settings
from detection_comparison.models import load_detector
from detection_comparison.visualization import draw_detections

SETTINGS_PATH = Path("config/settings.yaml")
SUMMARY_COLUMNS = ["model", "image", "objects", "inference_ms"]

logger = logging.getLogger(__name__)


def run_model(
    model_name: str, image_paths: list[Path], settings: Settings
) -> list[dict[str, str | int]]:
    """Run one model on every image, save the annotated images.

    Returns one summary row per image, with the keys in SUMMARY_COLUMNS.
    """
    detector = load_detector(model_name, settings.device)
    model_output_dir = settings.output_dir / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    # The first prediction is slower than the next ones, so it is not timed.
    first_image = Image.open(image_paths[0]).convert("RGB")
    detector.predict(first_image, settings.score_threshold)

    rows = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        start = time.perf_counter()
        detections = detector.predict(image, settings.score_threshold)
        inference_ms = round((time.perf_counter() - start) * 1000)

        annotated = draw_detections(image, detections, settings.mask_threshold)
        annotated.save(model_output_dir / image_path.name)

        object_count = len(detections.labels)
        logger.info(
            "%s | %s | %d objects | %d ms",
            model_name,
            image_path.name,
            object_count,
            inference_ms,
        )
        rows.append(
            {
                "model": model_name,
                "image": image_path.name,
                "objects": object_count,
                "inference_ms": inference_ms,
            }
        )
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings(SETTINGS_PATH)

    image_paths = sorted(settings.images_dir.glob("*.jpg"))
    if not image_paths:
        raise FileNotFoundError(f"No .jpg image found in {settings.images_dir}")

    rows = []
    for model_name in settings.models:
        rows += run_model(model_name, image_paths, settings)

    summary_path = settings.output_dir / "summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Annotated images and summary.csv saved in %s", settings.output_dir)


if __name__ == "__main__":
    main()
