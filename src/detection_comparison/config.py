"""Load and validate the settings file."""

from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

from detection_comparison.models import MODEL_NAMES

SETTINGS_PATH = Path("config/settings.yaml")
COCO_VAL2017_SIZE = 5000


@dataclass(frozen=True)
class Settings:
    """User settings, as written in settings.yaml."""

    models: list[str]
    device: str
    score_threshold: float
    mask_threshold: float
    evaluation_image_count: int
    images_dir: Path
    output_dir: Path


def load_settings(path: Path) -> Settings:
    """Read the YAML file at `path`.

    Raises ValueError if a setting is missing, unknown or invalid.
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ValueError(f"{path} must contain 'name: value' settings")

    expected = set(Settings.__annotations__)
    if content.keys() != expected:
        raise ValueError(
            f"{path} must contain exactly these settings: {sorted(expected)}, "
            f"got {sorted(map(str, content))}"
        )

    models = content["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list, e.g. [fasterrcnn]")
    unknown = [name for name in models if name not in MODEL_NAMES]
    if unknown:
        raise ValueError(f"Unknown models {unknown}, available: {MODEL_NAMES}")

    device = content["device"]
    if device not in ("cpu", "cuda"):
        raise ValueError(f"device must be cpu or cuda, got {device!r}")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("device is cuda, but PyTorch finds no usable NVIDIA GPU")

    for name in ("score_threshold", "mask_threshold"):
        value = content[name]
        if not isinstance(value, int | float) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}")

    image_count = content["evaluation_image_count"]
    if not isinstance(image_count, int) or not 1 <= image_count <= COCO_VAL2017_SIZE:
        raise ValueError(
            f"evaluation_image_count must be between 1 and {COCO_VAL2017_SIZE}, "
            f"got {image_count!r}"
        )

    for name in ("images_dir", "output_dir"):
        if not isinstance(content[name], str):
            raise ValueError(f"{name} must be a path, got {content[name]!r}")

    return Settings(
        models=models,
        device=device,
        score_threshold=content["score_threshold"],
        mask_threshold=content["mask_threshold"],
        evaluation_image_count=image_count,
        images_dir=Path(content["images_dir"]),
        output_dir=Path(content["output_dir"]),
    )
