"""Load and validate the settings file."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from detection_comparison.models import MODEL_LOADERS


@dataclass(frozen=True)
class Settings:
    """User settings, as written in settings.yaml."""

    models: list[str]
    score_threshold: float
    mask_threshold: float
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
    unknown = [name for name in models if name not in MODEL_LOADERS]
    if unknown:
        raise ValueError(f"Unknown models {unknown}, available: {list(MODEL_LOADERS)}")

    for name in ("score_threshold", "mask_threshold"):
        value = content[name]
        if not isinstance(value, int | float) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1, got {value!r}")

    for name in ("images_dir", "output_dir"):
        if not isinstance(content[name], str):
            raise ValueError(f"{name} must be a path, got {content[name]!r}")

    return Settings(
        models=models,
        score_threshold=content["score_threshold"],
        mask_threshold=content["mask_threshold"],
        images_dir=Path(content["images_dir"]),
        output_dir=Path(content["output_dir"]),
    )
