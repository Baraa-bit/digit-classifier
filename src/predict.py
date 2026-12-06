"""Turn any drawing or photo into an MNIST-style input and predict the digit."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from src.data import MNIST_MEAN, MNIST_STD
from src.evaluate import load_model

ROOT = Path(__file__).resolve().parent.parent


def to_gray(array):
    """Convert grayscale, RGB or RGBA input to a 2D array of brightness values (0-255)."""
    arr = np.asarray(array).astype(np.float32)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            # Transparent pixels become white (like blank paper)
            alpha = arr[..., 3:4] / 255.0
            arr = arr[..., :3] * alpha + 255.0 * (1.0 - alpha)
        arr = arr[..., :3].mean(axis=2)   # average R, G, B -> gray
    return arr


def preprocess(array):
    """
    Make an image look like an MNIST digit.
    Returns (tensor for the model, 28x28 image for display), or None if the image is blank.
    """
    gray = to_gray(array)

    # MNIST digits are WHITE on BLACK. Drawings are usually dark on light, so invert.
    if gray.mean() > 127:
        gray = 255.0 - gray

    # Find where the digit is: pixels clearly brighter than the background
    mask = gray > 0.2 * gray.max()
    if gray.max() < 30 or not mask.any():
        return None   # nothing drawn

    # Crop tightly around the digit
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    gray = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    h, w = gray.shape
    img = Image.fromarray(gray.astype(np.uint8))

    # Thicken thin strokes so they survive shrinking (MNIST strokes are fairly thick)
    kernel = max(3, int(max(h, w) / 15) // 2 * 2 + 1)   # must be an odd number
    img = img.filter(ImageFilter.MaxFilter(kernel))

    # Shrink so the longest side is 20 pixels, keeping the aspect ratio
    scale = 20 / max(h, w)
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    img = img.resize(new_size, Image.LANCZOS)

    # Paste it in the middle of a black 28x28 canvas, just like MNIST
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(img, ((28 - new_size[0]) // 2, (28 - new_size[1]) // 2))

    # Same normalization as training
    x = np.array(canvas, dtype=np.float32) / 255.0
    x = (x - MNIST_MEAN) / MNIST_STD
    tensor = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)   # shape [1, 1, 28, 28]
    return tensor, canvas