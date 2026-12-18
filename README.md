# Object detection comparison

Which pretrained object detector should you choose, given your accuracy, speed, memory and license constraints? This project measures four of them on the same 5,000 images and the same GPU.

Detection libraries use different output formats and class numbering, which makes their models hard to compare. Here, every model returns the same format, and switching models only takes one line in a settings file.

![The same photo annotated by the four models](docs/comparison.jpg)

## Results

| Model | Type | mAP | Published mAP | Precision | Recall | Time per image | GPU memory |
|---|---|---|---|---|---|---|---|
| SSDLite320 MobileNetV3 | One-stage | 21.3 | 21.3 | 0.83 | 0.24 | 24.1 ms | 79 MB |
| YOLO26s, NMS-free mode | One-stage | 47.5 | 47.8 | 0.90 | 0.45 | **9.5 ms** | 207 MB |
| Faster R-CNN ResNet-50 FPN v2 | Two-stage | 46.7 | 46.7 | 0.60 | 0.73 | 168.2 ms | 1187 MB |
| RT-DETR-L | Transformer | **52.8** | 53.0 | 0.82 | 0.62 | 36.1 ms | 258 MB |

![Accuracy against time per image for the four models](docs/benchmark.png)

Measured on the full COCO val2017 set with one GTX 1070 Ti, one image at a time. mAP is the COCO average over IoU thresholds from 0.50 to 0.95. Precision and recall are for a confidence threshold of 0.5 and an IoU of 0.5. Time is the median, and memory is the peak allocated by PyTorch. The scores by object size are in [benchmark.csv](docs/benchmark.csv). Published figures come from [torchvision](https://docs.pytorch.org/vision/stable/models.html#object-detection) and [Ultralytics](https://github.com/ultralytics/ultralytics).

### Which model to choose

- **Real-time detection: YOLO26s.** It is the fastest, and only RT-DETR-L is more accurate. At a threshold of 0.5 it misses more than half of the objects, so lower the threshold if missed objects matter more than false detections.
- **Best accuracy: RT-DETR-L.** It gains 5.3 mAP points over YOLO26s but takes almost four times as long.
- **Very little GPU memory: SSDLite.** It uses the least memory, but it finds almost no small objects (mAP of 1.1).
- **Research baseline: Faster R-CNN.** It is useful for comparing with earlier work, but YOLO26s and RT-DETR-L are both more accurate and much faster here.
- **Closed-source product: check the license first.** YOLO26s and RT-DETR-L run through Ultralytics, which is under AGPL-3.0 or a paid license. torchvision, used for the other two, is under a BSD license, but notes that its pretrained weights may have their own terms.

The smallest model is not the fastest: SSDLite takes longer than YOLO26s. In a separate run on 200 images, its network took about 6 ms, less than the 8 ms of YOLO26s, but torchvision's post-processing added 15 ms.

### Limits

- Each model keeps its own size and input resolution, so this compares ready-to-use models, not architectures alone.
- Time includes image preparation on the CPU, and the ranking may change on other hardware. No phone or embedded device was tested.
- All models were trained on COCO. These scores do not predict accuracy on other kinds of images.

## Installation

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/PoitevinB/object-detection-comparison.git
cd object-detection-comparison
uv sync
```

This installs the CPU version of PyTorch. For an NVIDIA GPU, install the CUDA 12.6 version instead, set `device: cuda` in the settings, and add the same two options to the `uv run` commands below:

```bash
uv sync --no-group cpu --group cuda
```

## Usage

Choose the models in [config/settings.yaml](config/settings.yaml), which lists the available names. Mask R-CNN is also available, to outline objects, but is not part of the benchmark.

```yaml
models: [fasterrcnn, yolo]
```

Then run:

```bash
uv run python -m detection_comparison.annotate
```

The first run downloads the model weights (about 460 MB for all five). Every `.jpg` file in `data/images` is processed, and the results are saved in `outputs/`:

- `<model>/<image>.jpg`: the annotated images.
- `summary.csv`: the number of objects and the inference time for each model and image.

Inference times depend on the machine and on what else is running. The number of objects is not a measure of accuracy, since it includes false detections.

Ultralytics sends anonymous usage statistics by default. To turn them off:

```bash
uv run yolo settings sync=False
```

### Reproducing the benchmark

With `device: cuda` and the four models in the settings:

```bash
uv run --no-group cpu --group cuda python -m detection_comparison.evaluate
```

The first run downloads the COCO val2017 annotations and images (about 1 GB). Results are saved in `outputs/evaluation.csv`. 
The default is the full 5,000 images, which would take many hours on a CPU. For a quick try, set `evaluation_image_count: 20` in the settings: the same 20 images are selected every time, but the scores of such a small sample are not reliable.

To redraw the chart from `docs/benchmark.csv`, which is a copy of `outputs/evaluation.csv`:

```bash
uv run python scripts/plot_benchmark.py
```

## Project structure

```
config/settings.yaml         models, device and thresholds
data/images/                 sample photos
docs/                        benchmark results and figures
scripts/plot_benchmark.py    draws the accuracy and speed chart
src/detection_comparison/
    annotate.py              runs the models on the photos
    evaluate.py              measures accuracy, speed and memory on COCO
    models.py                loads the models, with a common output format
    config.py                reads and checks the settings
    coco.py                  downloads the COCO images and annotations
    visualization.py         draws boxes and masks
tests/
```

### Adding a model

In [models.py](src/detection_comparison/models.py), add an entry to `TORCHVISION_MODELS` or `ULTRALYTICS_MODELS`. Its name can then be used in the settings.

For another library, write a class with a `predict` method that returns `Detections`, then add the model to `MODEL_NAMES` and `load_detector`.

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
