import numpy as np
from PIL import Image

from detection_comparison.models import Detections
from detection_comparison.visualization import draw_detections

IMAGE = Image.new("RGB", (200, 100), "gray")


def count_changed_pixels(annotated: Image.Image) -> int:
    return int((np.array(annotated) != np.array(IMAGE)).any(axis=2).sum())


def test_image_without_detections_is_unchanged() -> None:
    nothing = Detections(boxes=np.empty((0, 4)), labels=[], scores=np.empty(0))

    annotated = draw_detections(IMAGE, nothing)

    assert count_changed_pixels(annotated) == 0


def test_drawing_does_not_modify_the_original_image() -> None:
    original = IMAGE.copy()
    detections = Detections(np.array([[20, 30, 90, 80]]), ["dog"], np.array([0.9]))

    annotated = draw_detections(IMAGE, detections)

    assert count_changed_pixels(annotated) > 0
    assert IMAGE == original
