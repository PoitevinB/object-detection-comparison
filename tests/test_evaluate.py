"""Check the accuracy computation on a small hand-made dataset."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pycocotools.coco import COCO

from detection_comparison.coco import select_image_ids
from detection_comparison.evaluate import (
    compute_metrics,
    evaluate_model,
    to_coco_results,
)
from detection_comparison.models import Detections

# COCO ids are not consecutive: "dog" is 18, whatever number a library gives it.
CATEGORY_IDS = {"person": 1, "dog": 18}


@pytest.fixture
def annotations() -> COCO:
    """One image with a person at (10, 10, 50, 90) and a dog at (60, 20, 100, 70)."""
    boxes = [(1, [10, 10, 40, 80]), (18, [60, 20, 40, 50])]
    coco = COCO()
    coco.dataset = {
        "images": [{"id": 7, "width": 120, "height": 100}],
        "categories": [{"id": id_, "name": name} for name, id_ in CATEGORY_IDS.items()],
        "annotations": [
            {
                "id": index,
                "image_id": 7,
                "category_id": category_id,
                "bbox": bbox,
                "area": bbox[2] * bbox[3],
                "iscrowd": 0,
            }
            for index, (category_id, bbox) in enumerate(boxes, start=1)
        ],
    }
    coco.createIndex()
    return coco


def evaluate(
    annotations: COCO, labels: list[str], scores: tuple[float, float] = (0.9, 0.8)
) -> dict[str, float]:
    """Score detections placed exactly on the annotated boxes, with given labels."""
    boxes = np.array([[10, 10, 50, 90], [60, 20, 100, 70]], dtype=float)
    detections = Detections(boxes, labels, np.array(scores))
    results = to_coco_results(detections, image_id=7, category_ids=CATEGORY_IDS)
    return compute_metrics(annotations, results, image_ids=[7])


def test_perfect_detections_have_perfect_scores(annotations: COCO) -> None:
    metrics = evaluate(annotations, ["person", "dog"])

    assert metrics["map"] == pytest.approx(1)
    assert metrics["precision"] == 1
    assert metrics["recall"] == 1


def test_swapped_classes_score_zero(annotations: COCO) -> None:
    metrics = evaluate(annotations, ["dog", "person"])

    assert metrics["map"] == pytest.approx(0)
    assert metrics["precision"] == 0
    assert metrics["recall"] == 0


def test_low_scores_lower_recall_but_not_map(annotations: COCO) -> None:
    metrics = evaluate(annotations, ["person", "dog"], scores=(0.9, 0.2))

    assert metrics["map"] == pytest.approx(1)
    assert metrics["precision"] == 1
    assert metrics["recall"] == 0.5


def test_evaluate_model_scores_the_detections_of_a_model(
    annotations: COCO, tmp_path: Path
) -> None:
    class PersonOnlyDetector:
        def predict(self, image: Image.Image, score_threshold: float) -> Detections:
            return Detections(np.array([[10, 10, 50, 90]]), ["person"], np.array([0.9]))

    image_path = tmp_path / "photo.jpg"
    Image.new("RGB", (120, 100)).save(image_path)

    row = evaluate_model(PersonOnlyDetector(), annotations, {7: image_path})

    assert row["images"] == 1
    assert row["map"] == "0.500"
    assert row["precision"] == "1.000"
    assert row["recall"] == "0.500"
    assert float(row["median_inference_ms"]) >= 0


def test_image_selection_is_reproducible_and_ignores_input_order() -> None:
    selected = select_image_ids(list(range(100)), count=10)

    assert selected == select_image_ids(list(reversed(range(100))), count=10)
    assert len(set(selected)) == 10
