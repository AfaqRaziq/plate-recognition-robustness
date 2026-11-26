"""Turn a plate region into a flat 240 x 80 image."""

import cv2
import numpy as np

from classical.candidates import close_regions, edge_map
from utils.geometry import warp_quad
from utils.image_io import to_gray


def rectify(img: np.ndarray, quad, size) -> np.ndarray:
    return warp_quad(img, quad, size)


def rectify_crop(crop: np.ndarray, size, close_kernel=(9, 3)) -> np.ndarray:
    """Straighten a loose plate crop (e.g. a detector box).

    The plate is the largest edge-dense blob in the crop; its minimum-area
    rectangle gives the rotation. Falls back to a plain resize when no
    convincing blob is found.
    """
    gray = to_gray(crop)
    closed = close_regions(edge_map(gray), close_kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
        w, h = rect[1]
        if w * h >= 0.4 * gray.shape[0] * gray.shape[1] and min(w, h) > 0:
            return warp_quad(crop, cv2.boxPoints(rect).astype(np.float32), size)
    return cv2.resize(crop, tuple(size), interpolation=cv2.INTER_CUBIC)
