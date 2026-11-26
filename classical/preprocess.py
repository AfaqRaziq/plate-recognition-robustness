import cv2
import numpy as np

from utils.image_io import to_gray


def resize_to_width(img: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    scale = width / img.shape[1]
    if scale == 1.0:
        return img, 1.0
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp), scale


def preprocess(img: np.ndarray, cfg: dict) -> tuple[np.ndarray, float]:
    """Resize, grayscale, bilateral filter (smooths texture, keeps edges)."""
    img, scale = resize_to_width(img, cfg["work_width"])
    d, sigma_color, sigma_space = cfg["bilateral"]
    return cv2.bilateralFilter(to_gray(img), d, sigma_color, sigma_space), scale
