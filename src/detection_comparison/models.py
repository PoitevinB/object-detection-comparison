"""Detection models, all returning the same output format."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import WeightsEnum
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_resnet50_fpn_v2,
    maskrcnn_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)
from ultralytics import YOLO


@dataclass(frozen=True)
class Detections:
    """Objects found in one image.

    Classes are stored as names because libraries number the COCO classes differently.
    """

    boxes: np.ndarray  # shape (n, 4): x_min, y_min, x_max, y_max, in pixels
    labels: list[str]
    scores: np.ndarray  # shape (n,), between 0 and 1
    # shape (n, height, width): probability that each pixel belongs to the object.
    # None for models that only predict boxes.
    masks: np.ndarray | None = None


class TorchvisionDetector:
    """Wrap a torchvision detection model behind a common `predict` method."""

    def __init__(self, model: torch.nn.Module, weights: WeightsEnum) -> None:
        self._model = model.eval()
        self._preprocess = weights.transforms()
        self._class_names = weights.meta["categories"]

    def predict(self, image: Image.Image, score_threshold: float) -> Detections:
        """Detect objects in an RGB image, keeping scores >= score_threshold."""
        with torch.inference_mode():
            # The model takes a list of images and returns one result per image.
            output = self._model([self._preprocess(image)])[0]

        kept = output["scores"] >= score_threshold
        class_ids = output["labels"][kept].tolist()
        masks = output["masks"][kept, 0].numpy() if "masks" in output else None
        return Detections(
            boxes=output["boxes"][kept].numpy(),
            labels=[self._class_names[class_id] for class_id in class_ids],
            scores=output["scores"][kept].numpy(),
            masks=masks,
        )


class YoloDetector:
    """Wrap an Ultralytics YOLO model behind a common `predict` method."""

    def __init__(self, model: YOLO) -> None:
        self._model = model

    def predict(self, image: Image.Image, score_threshold: float) -> Detections:
        """Detect objects in an RGB image, keeping scores above score_threshold."""
        # The model takes one or several images and returns one result per image.
        result = self._model.predict(
            image, conf=score_threshold, device="cpu", verbose=False
        )[0]
        class_ids = result.boxes.cls.int().tolist()
        return Detections(
            boxes=result.boxes.xyxy.numpy(),
            labels=[result.names[class_id] for class_id in class_ids],
            scores=result.boxes.conf.numpy(),
        )


Detector = TorchvisionDetector | YoloDetector


# The torchvision loaders name their weights explicitly instead of using DEFAULT,
# which can change between releases.
def _load_ssdlite() -> TorchvisionDetector:
    weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    return TorchvisionDetector(ssdlite320_mobilenet_v3_large(weights=weights), weights)


def _load_fasterrcnn() -> TorchvisionDetector:
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    return TorchvisionDetector(fasterrcnn_resnet50_fpn_v2(weights=weights), weights)


def _load_maskrcnn() -> TorchvisionDetector:
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    return TorchvisionDetector(maskrcnn_resnet50_fpn_v2(weights=weights), weights)


def _load_yolo() -> YoloDetector:
    # Stored next to the torchvision weights; by default Ultralytics downloads them
    # into the current folder. The "s" size has a published accuracy close to
    # Faster R-CNN (48.6 vs 46.7 mAP on COCO), which makes their speeds comparable.
    weights_path = Path(torch.hub.get_dir()) / "checkpoints" / "yolo26s.pt"
    return YoloDetector(YOLO(weights_path))


# Names allowed in settings.yaml. To add a model, add its loader here.
MODEL_LOADERS: dict[str, Callable[[], Detector]] = {
    "ssdlite": _load_ssdlite,
    "fasterrcnn": _load_fasterrcnn,
    "maskrcnn": _load_maskrcnn,
    "yolo": _load_yolo,
}
