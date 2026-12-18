from pathlib import Path

import pytest

from detection_comparison.config import load_settings

VALID_SETTINGS = """
models: [yolo, fasterrcnn]
device: cpu
score_threshold: 0.5
mask_threshold: 0.3
evaluation_image_count: 100
images_dir: data/images
output_dir: outputs
"""


def write_settings(folder: Path, content: str) -> Path:
    path = folder / "settings.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_valid_settings(tmp_path: Path) -> None:
    settings = load_settings(write_settings(tmp_path, VALID_SETTINGS))

    assert settings.models == ["yolo", "fasterrcnn"]
    assert settings.score_threshold == 0.5
    assert settings.mask_threshold == 0.3
    assert settings.evaluation_image_count == 100
    assert settings.images_dir == Path("data/images")


@pytest.mark.parametrize(
    ("valid_line", "invalid_line", "expected_message"),
    [
        ("models: [yolo, fasterrcnn]", "models: [unknown]", "Unknown models"),
        ("models: [yolo, fasterrcnn]", "models: yolo", "non-empty list"),
        ("models: [yolo, fasterrcnn]", "models: []", "non-empty list"),
        ("device: cpu", "device: gpu", "device must be cpu or cuda"),
        ("score_threshold: 0.5", "score_threshold: 5", "score_threshold"),
        ("mask_threshold: 0.3", "mask_threshold: -1", "mask_threshold"),
        ("mask_threshold: 0.3", "", "exactly these settings"),
        (
            "evaluation_image_count: 100",
            "evaluation_image_count: 5001",
            "evaluation_image_count",
        ),
        ("output_dir: outputs", "output_dir:", "output_dir must be a path"),
    ],
)
def test_rejects_invalid_settings(
    tmp_path: Path, valid_line: str, invalid_line: str, expected_message: str
) -> None:
    content = VALID_SETTINGS.replace(valid_line, invalid_line)

    with pytest.raises(ValueError, match=expected_message):
        load_settings(write_settings(tmp_path, content))


def test_rejects_cuda_when_no_gpu_is_available(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    content = VALID_SETTINGS.replace("device: cpu", "device: cuda")

    with pytest.raises(ValueError, match="no usable NVIDIA GPU"):
        load_settings(write_settings(tmp_path, content))
