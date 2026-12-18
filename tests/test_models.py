"""Check the common output format, with fake models so nothing is downloaded."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor
from ultralytics.engine.results import Results

from detection_comparison.models import TorchvisionDetector, UltralyticsDetector

IMAGE = Image.new("RGB", (40, 30))
BOXES = torch.tensor([[1.0, 2.0, 10.0, 12.0], [5.0, 5.0, 20.0, 20.0]])
SCORES = torch.tensor([0.9, 0.4])


class FakeTorchvisionModel(torch.nn.Module):
    """Return the same two detections for any image: a dog, then a cat."""

    def __init__(self, with_masks: bool) -> None:
        super().__init__()
        self._with_masks = with_masks

    def forward(self, images: list[torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        output = {"boxes": BOXES, "labels": torch.tensor([1, 2]), "scores": SCORES}
        if self._with_masks:
            output["masks"] = torch.rand(2, 1, 30, 40)
        return [output]


def make_torchvision_detector(with_masks: bool = False) -> TorchvisionDetector:
    weights = SimpleNamespace(
        transforms=lambda: pil_to_tensor,
        meta={"categories": ["__background__", "dog", "cat"]},
    )
    return TorchvisionDetector(FakeTorchvisionModel(with_masks), weights, device="cpu")


def test_torchvision_detector_drops_detections_below_the_threshold() -> None:
    detections = make_torchvision_detector().predict(IMAGE, score_threshold=0.5)

    assert detections.labels == ["dog"]
    assert detections.scores == pytest.approx([0.9])
    np.testing.assert_array_equal(detections.boxes, BOXES[:1])
    assert detections.masks is None


def test_torchvision_detector_returns_one_mask_per_detection() -> None:
    detector = make_torchvision_detector(with_masks=True)

    detections = detector.predict(IMAGE, score_threshold=0.1)

    assert detections.labels == ["dog", "cat"]
    assert detections.masks.shape == (2, 30, 40)


def test_ultralytics_detector_returns_the_common_format() -> None:
    class_ids = torch.tensor([0.0, 1.0])
    result = Results(
        orig_img=np.zeros((30, 40, 3), dtype=np.uint8),
        path="",
        names={0: "dog", 1: "cat"},
        boxes=torch.column_stack([BOXES, SCORES, class_ids]),
    )
    fake_model = SimpleNamespace(predict=lambda image, **options: [result])

    detections = UltralyticsDetector(fake_model, device="cpu").predict(
        IMAGE, score_threshold=0.1
    )

    assert detections.labels == ["dog", "cat"]
    assert detections.scores == pytest.approx([0.9, 0.4])
    np.testing.assert_array_equal(detections.boxes, BOXES)
    assert detections.masks is None
