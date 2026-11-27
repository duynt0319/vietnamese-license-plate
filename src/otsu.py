"""Otsu implemented with NumPy, following lesson 11, pages 10–11.

Uses the first maximizing threshold; pixels > threshold form the bright class.
Constant images use threshold zero, consistent with OpenCV's Otsu convention.
"""
import numpy as np


def otsu_threshold(image: np.ndarray) -> int:
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Otsu requires a nonempty 2D uint8 image")
    histogram = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    weight_low = np.cumsum(histogram)
    weight_high = image.size - weight_low
    cumulative_sum = np.cumsum(histogram * np.arange(256))
    valid = (weight_low > 0) & (weight_high > 0)
    variance = np.zeros(256, dtype=np.float64)
    difference = cumulative_sum[-1] * weight_low - cumulative_sum * image.size
    variance[valid] = difference[valid] ** 2 / (weight_low[valid] * weight_high[valid])
    return int(np.argmax(variance))


def binarize(image: np.ndarray, dark_foreground: bool = True) -> np.ndarray:
    threshold = otsu_threshold(image)
    foreground = image <= threshold if dark_foreground else image > threshold
    return foreground.astype(np.uint8) * 255
