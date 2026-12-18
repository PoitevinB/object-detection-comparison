import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from detection_comparison import main as main_module
from detection_comparison.models import Detections


class FakeDetector:
    def predict(self, image: Image.Image, score_threshold: float) -> Detections:
        return Detections(np.array([[5, 5, 30, 30]]), ["dog"], np.array([0.9]))


@pytest.fixture
def images_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Prepare settings that run two fake models on the images of a temporary folder."""
    folder = tmp_path / "images"
    folder.mkdir()
    settings_path = tmp_path / "settings.yaml"
    settings_path.write_text(
        "models: [yolo, fasterrcnn]\n"
        "device: cpu\n"
        "score_threshold: 0.5\n"
        "mask_threshold: 0.5\n"
        "evaluation_image_count: 100\n"
        f"images_dir: {folder}\n"
        f"output_dir: {tmp_path / 'outputs'}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(main_module, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(main_module, "load_detector", lambda *_: FakeDetector())
    return folder


def test_saves_one_image_and_one_summary_row_per_model(
    tmp_path: Path, images_dir: Path
) -> None:
    Image.new("RGB", (60, 40)).save(images_dir / "photo.jpg")

    main_module.main()

    with (tmp_path / "outputs" / "summary.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [(row["model"], row["image"], row["objects"]) for row in rows] == [
        ("yolo", "photo.jpg", "1"),
        ("fasterrcnn", "photo.jpg", "1"),
    ]
    assert (tmp_path / "outputs" / "yolo" / "photo.jpg").exists()
    assert (tmp_path / "outputs" / "fasterrcnn" / "photo.jpg").exists()


def test_fails_clearly_when_there_is_no_image(images_dir: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No .jpg image found"):
        main_module.main()
