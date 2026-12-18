import numpy as np
from PIL import Image

from detection_comparison.models import Detections
from detection_comparison.visualization import draw_detections

IMAGE = Image.new("RGB", (200, 100), "gray")


def count_changed_pixels(annotated: Image.Image) -> int:
    return int((np.array(annotated) != np.array(IMAGE)).any(axis=2).sum())


def test_image_without_detections_is_unchanged() -> None:
    nothing = Detections(boxes=np.empty((0, 4)), labels=[], scores=np.empty(0))

    annotated = draw_detections(IMAGE, nothing, mask_threshold=0.5)

    assert count_changed_pixels(annotated) == 0


def test_drawing_does_not_modify_the_original_image() -> None:
    original = IMAGE.copy()
    detections = Detections(np.array([[20, 30, 90, 80]]), ["dog"], np.array([0.9]))

    annotated = draw_detections(IMAGE, detections, mask_threshold=0.5)

    assert count_changed_pixels(annotated) > 0
    assert IMAGE == original


def test_higher_mask_threshold_colors_fewer_pixels() -> None:
    mask_probabilities = np.tile(np.linspace(0, 1, 200), (1, 100, 1))
    detections = Detections(
        np.array([[0, 0, 199, 99]]), ["dog"], np.array([0.9]), mask_probabilities
    )

    low = draw_detections(IMAGE, detections, mask_threshold=0.2)
    high = draw_detections(IMAGE, detections, mask_threshold=0.8)

    assert count_changed_pixels(low) > count_changed_pixels(high)
