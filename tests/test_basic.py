"""Basic tests: model shapes and image preprocessing."""

import numpy as np
import torch

from src.models import MODELS
from src.predict import preprocess


def test_models_output_ten_scores():
    """Every model should return 10 scores (one per digit) for a batch of images."""
    batch = torch.randn(4, 1, 28, 28)
    for model_class in MODELS.values():
        assert model_class()(batch).shape == (4, 10)


def test_blank_image_returns_none():
    """A fully white canvas has no digit, so preprocessing should return None."""
    blank = np.full((100, 100), 255, dtype=np.uint8)
    assert preprocess(blank) is None


def test_drawn_digit_becomes_model_input():
    """A dark stroke on white paper should become a 1x1x28x28 tensor."""
    image = np.full((100, 100), 255, dtype=np.uint8)
    image[20:80, 45:55] = 0   # black vertical bar, like a "1"
    result = preprocess(image)
    assert result is not None
    tensor, small_image = result
    assert tensor.shape == (1, 1, 28, 28)
    assert small_image.size == (28, 28)