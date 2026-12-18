"""Draw detections on images."""

import zlib

from PIL import Image, ImageDraw, ImageFont

from detection_comparison.models import Detections

TEXT_COLOR = "black"
# Sizes are fractions of the image width, so they stay readable at any resolution.
# These values were chosen by eye.
LINE_WIDTH_RATIO = 0.004
FONT_SIZE_RATIO = 0.02


def _color_for(label: str) -> str:
    """Return the same color for a class in every image and for every model."""
    # crc32 rather than hash(), whose result for strings changes between runs.
    hue = zlib.crc32(label.encode()) % 360
    # A light color, so that black text stays readable on it.
    return f"hsl({hue}, 100%, 70%)"


def draw_detections(image: Image.Image, detections: Detections) -> Image.Image:
    """Return a copy of `image` with a labelled box around each detection."""
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(1, round(image.width * LINE_WIDTH_RATIO))
    font = ImageFont.load_default(size=max(10, image.width * FONT_SIZE_RATIO))

    # Lowest scores first, so the most confident detections are drawn on top.
    for index in detections.scores.argsort():
        x_min, y_min, x_max, y_max = detections.boxes[index].tolist()
        label = detections.labels[index]
        color = _color_for(label)
        draw.rectangle((x_min, y_min, x_max, y_max), outline=color, width=line_width)

        # The label goes above the box to leave small objects visible, but is moved
        # back inside the image when the box touches the top or right edge.
        text = f"{label} {detections.scores[index]:.0%}"
        text_x = max(0, min(x_min, image.width - draw.textlength(text, font=font)))
        text_y = max(0, y_min - sum(font.getmetrics()))
        text_box = draw.textbbox((text_x, text_y), text, font=font)
        draw.rectangle(text_box, fill=color)
        draw.text((text_x, text_y), text, fill=TEXT_COLOR, font=font)

    return annotated
