# Object detection comparison

Run several pretrained object detection models on the same images and compare their detections and speed.

Detection libraries use different output formats and class numbering, which makes their models hard to compare side by side. Here, every model returns the same format, and switching models only takes one line in a settings file.

![The same photo annotated by four of the models](docs/comparison.jpg)

## Models

| Name in settings | Model | Type | Published COCO mAP |
|---|---|---|---|
| `ssdlite` | SSDLite320 MobileNetV3 | One-stage | 21.3 |
| `retinanet` | RetinaNet ResNet-50 FPN v2 | One-stage | 41.5 |
| `yolo` | YOLO26s, NMS-free mode | One-stage | 47.8 |
| `fasterrcnn_mobilenet_320` | Faster R-CNN MobileNetV3 FPN, 320 px | Two-stage | 22.8 |
| `fasterrcnn_mobilenet` | Faster R-CNN MobileNetV3 FPN | Two-stage | 32.8 |
| `fasterrcnn` | Faster R-CNN ResNet-50 FPN v2 | Two-stage | 46.7 |
| `maskrcnn` | Mask R-CNN ResNet-50 FPN v2 | Two-stage, with masks | 47.4 |

These box mAP figures (COCO val2017) come from [torchvision](https://docs.pytorch.org/vision/stable/models.html#object-detection) and [Ultralytics](https://github.com/ultralytics/ultralytics); they were not measured by this project.

## Installation

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/). From the project folder:

```bash
uv sync
```

This installs the CPU version of PyTorch. For an NVIDIA GPU, install the CUDA 12.6 version instead, set `device: cuda` in the settings, and add the same two options to the `uv run` commands below:

```bash
uv sync --no-group cpu --group cuda
```

## Usage

Choose the models in [config/settings.yaml](config/settings.yaml):

```yaml
models: [fasterrcnn, yolo]
```

Then run:

```bash
uv run python -m detection_comparison.main
```

The first run downloads the model weights (about 700 MB for all seven). Every `.jpg` file in `data/images` is processed, and the results are saved in `outputs/`:

- `<model>/<image>.jpg`: the annotated images.
- `summary.csv`: the number of objects and the inference time for each model and image.

Inference times depend on the machine and on what else is running. The number of objects is not a measure of accuracy, since it includes false detections.

To measure accuracy (COCO mAP, precision, recall), speed and GPU memory on annotated images:

```bash
uv run python -m detection_comparison.evaluate
```

The first run downloads the COCO val2017 annotations and images (about 1 GB). Results are saved in `outputs/evaluation.csv`. Set `evaluation_image_count` to a lower value for a quick try: the same images are always selected for a given value.

Ultralytics sends anonymous usage statistics by default. To turn them off:

```bash
uv run yolo settings sync=False
```

## Adding a model

Write a class with a `predict` method that returns `Detections`, add its name to `MODEL_NAMES` and load it in `load_detector`, in [models.py](src/detection_comparison/models.py).

## Tests

```bash
uv run pytest
```

The tests use fake models, so they do not download any weights.

## License

The code is under [AGPL-3.0](LICENSE), the license of Ultralytics YOLO.

The sample photos keep their own licenses:

- `image1.jpg`: [Lilly M](https://commons.wikimedia.org/wiki/File:Baegle_dwa.jpg), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). `docs/comparison.jpg` is an annotated version under the same license.
- `image2.jpg`: [Michael Miley](https://www.flickr.com/photos/mike_miley/4678754542/), [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/).
- `image3.jpg`: [Chris Briggs](https://unsplash.com/photos/ILBrHd6PFJA), [Unsplash License](https://unsplash.com/license).
