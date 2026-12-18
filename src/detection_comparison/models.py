"""Detection models, all returning the same output format."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import WeightsEnum
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    MaskRCNN_ResNet50_FPN_V2_Weights,
    RetinaNet_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
    maskrcnn_resnet50_fpn_v2,
    retinanet_resnet50_fpn_v2,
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

    def __init__(
        self, model: torch.nn.Module, weights: WeightsEnum, device: str
    ) -> None:
        self._model = model.eval().to(device)
        self._device = device
        self._preprocess = weights.transforms()
        self._class_names = weights.meta["categories"]

    def predict(self, image: Image.Image, score_threshold: float) -> Detections:
        """Detect objects in an RGB image, keeping scores >= score_threshold."""
        with torch.inference_mode():
            # The model takes a list of images and returns one result per image.
            output = self._model([self._preprocess(image).to(self._device)])[0]
        output = {name: values.cpu() for name, values in output.items()}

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

    def __init__(self, model: YOLO, device: str) -> None:
        self._model = model
        self._device = device

    def predict(self, image: Image.Image, score_threshold: float) -> Detections:
        """Detect objects in an RGB image, keeping scores above score_threshold."""
        # nms=False selects the YOLO26 mode that needs no duplicate removal. With the
        # default mode, accuracy depends on duplicate removal settings that Ultralytics
        # changes between prediction and its own evaluation.
        # The model takes one or several images and returns one result per image.
        result = self._model.predict(
            image,
            conf=score_threshold,
            nms=False,
            device=self._device,
            verbose=False,
        )[0].cpu()
        class_ids = result.boxes.cls.int().tolist()
        return Detections(
            boxes=result.boxes.xyxy.numpy(),
            labels=[result.names[class_id] for class_id in class_ids],
            scores=result.boxes.conf.numpy(),
        )


Detector = TorchvisionDetector | YoloDetector

# Names allowed in settings.yaml. Weights are named explicitly instead of using
# DEFAULT, which can change between releases.
TORCHVISION_MODELS: dict[str, tuple[Callable[..., torch.nn.Module], WeightsEnum]] = {
    # One-stage models.
    "ssdlite": (
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
    ),
    "retinanet": (
        retinanet_resnet50_fpn_v2,
        RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1,
    ),
    # Two-stage models.
    "fasterrcnn_mobilenet_320": (
        fasterrcnn_mobilenet_v3_large_320_fpn,
        FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
    ),
    "fasterrcnn_mobilenet": (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
    ),
    "fasterrcnn": (
        fasterrcnn_resnet50_fpn_v2,
        FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
    ),
    "maskrcnn": (
        maskrcnn_resnet50_fpn_v2,
        MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
    ),
}
# The "s" size has a published accuracy close to Faster R-CNN (47.8 vs 46.7 mAP on
# COCO), which makes their speeds comparable.
YOLO_WEIGHTS = "yolo26s.pt"
MODEL_NAMES = [*TORCHVISION_MODELS, "yolo"]


def load_detector(name: str, device: str) -> Detector:
    """Load a model of MODEL_NAMES on "cpu" or "cuda", downloading it if needed."""
    if name == "yolo":
        # Stored next to the torchvision weights; by default Ultralytics downloads
        # them into the current folder.
        weights_path = Path(torch.hub.get_dir()) / "checkpoints" / YOLO_WEIGHTS
        return YoloDetector(YOLO(weights_path), device)

    build_model, weights = TORCHVISION_MODELS[name]
    return TorchvisionDetector(build_model(weights=weights), weights, device)
