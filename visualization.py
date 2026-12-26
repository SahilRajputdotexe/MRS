"""Matplotlib album cover grid for the command line."""

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import matplotlib.pyplot as plt
import requests
from PIL import Image

from config import GRID_COLUMNS, MAX_WORKERS

logger = logging.getLogger(__name__)


def fetch_image(url: str) -> Image.Image | None:
    """Download an image. Returns None if there is none or it fails."""
    if not url:
        return None
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    except (requests.RequestException, OSError) as e:
        logger.warning("Failed to load image: %s", e)
        return None


def show_songs(names: list[str], urls: list[str]) -> None:
    """Show a grid of album covers labelled with the song names."""
    if not names:
        return
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        images = list(executor.map(fetch_image, urls))

    rows = math.ceil(len(names) / GRID_COLUMNS)
    figure, axes = plt.subplots(rows, GRID_COLUMNS, figsize=(15, 3 * rows), squeeze=False)
    for axis in axes.flat[len(names) :]:
        axis.axis("off")
    for axis, name, image in zip(axes.flat, names, images, strict=False):
        if image is None:
            axis.text(0.5, 0.5, "No image", ha="center", va="center")
        else:
            axis.imshow(image)
        # "$" would otherwise start a math expression
        axis.set_xlabel(name.replace("$", r"\$"), fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.tight_layout()
    plt.show()
