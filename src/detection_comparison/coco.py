"""Download a fixed, reproducible subset of the annotated COCO val2017 images."""

import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pycocotools.coco import COCO
from torch.hub import download_url_to_file

# Path-style address: images.cocodataset.org itself does not support HTTPS.
COCO_URL = "https://s3.amazonaws.com/images.cocodataset.org"
ANNOTATIONS_ARCHIVE = "annotations_trainval2017.zip"
ANNOTATIONS_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
ANNOTATIONS_FILE = "annotations/instances_val2017.json"

# Any fixed value works: it makes every run select the same images.
SUBSET_SEED = 0
DOWNLOAD_THREADS = 8


def load_annotations(coco_dir: Path) -> COCO:
    """Return the val2017 annotations, downloading them on the first call."""
    annotations_path = coco_dir / ANNOTATIONS_FILE
    if not annotations_path.exists():
        coco_dir.mkdir(parents=True, exist_ok=True)
        archive_path = coco_dir / ANNOTATIONS_ARCHIVE
        # The checksum guarantees that everyone evaluates on the same annotations.
        download_url_to_file(
            f"{COCO_URL}/annotations/{ANNOTATIONS_ARCHIVE}",
            str(archive_path),
            hash_prefix=ANNOTATIONS_SHA256,
        )
        with zipfile.ZipFile(archive_path) as archive:
            archive.extract(ANNOTATIONS_FILE, coco_dir)
        archive_path.unlink()
    return COCO(annotations_path)


def select_image_ids(all_image_ids: list[int], count: int) -> list[int]:
    """Pick `count` image ids at random, always the same ones for a given count."""
    return sorted(random.Random(SUBSET_SEED).sample(sorted(all_image_ids), count))


def download_images(
    annotations: COCO, image_ids: list[int], coco_dir: Path
) -> dict[int, Path]:
    """Download the images that are not there yet, return the path of each image id."""
    images_dir = coco_dir / "val2017"
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        image["id"]: images_dir / image["file_name"]
        for image in annotations.loadImgs(image_ids)
    }

    def download(path: Path) -> None:
        url = f"{COCO_URL}/val2017/{path.name}"
        download_url_to_file(url, str(path), progress=False)

    missing = [path for path in paths.values() if not path.exists()]
    with ThreadPoolExecutor(DOWNLOAD_THREADS) as executor:
        # list() waits for every download and raises the first error, if any.
        list(executor.map(download, missing))
    return paths
