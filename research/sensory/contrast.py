"""A spatial local contrast view of an RGB frame for the sensory experiment."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def contrast_view(image: Image.Image) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mean = gaussian_filter(luma, sigma=5, mode="reflect")
    mean_square = gaussian_filter(luma * luma, sigma=5, mode="reflect")
    variance = np.maximum(mean_square - mean * mean, 0)
    contrast = (luma - mean) / np.sqrt(variance + 0.04 ** 2)
    # Restore chroma differences around a neutral output level.
    view = (0.5 + 0.16 * contrast)[:, :, None] + (rgb - luma[:, :, None])
    return Image.fromarray(np.rint(255 * np.clip(view, 0, 1)).astype(np.uint8))
