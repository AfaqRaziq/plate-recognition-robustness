"""Controlled degradations at fixed severity levels.

Every function returns (image, affine) where `affine` is the 2x3 matrix that
moved the pixels (rotation) or None, so ground-truth boxes can follow.
"""

import cv2
import numpy as np

DEGRADATIONS = ("motion_blur", "darkness", "noise", "rotation")


def motion_kernel(length: int) -> np.ndarray:
    """Horizontal motion blur PSF of the given length (odd)."""
    length = max(1, int(length) | 1)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    return k


def motion_blur(img: np.ndarray, length: float):
    return cv2.filter2D(img, -1, motion_kernel(int(length)), borderType=cv2.BORDER_REFLECT), None


def darkness(img: np.ndarray, gamma: float):
    """Gamma > 1 darkens: out = 255 * (in / 255) ** gamma."""
    lut = (255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut), None


def noise(img: np.ndarray, sigma: float, seed: int = 0):
    if sigma <= 0:
        return img.copy(), None
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return noisy.clip(0, 255).astype(np.uint8), None


def rotation(img: np.ndarray, degrees: float):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE), m


def apply(img: np.ndarray, kind: str, value: float, seed: int = 0):
    if kind == "motion_blur":
        return motion_blur(img, value)
    if kind == "darkness":
        return darkness(img, value)
    if kind == "noise":
        return noise(img, value, seed)
    if kind == "rotation":
        return rotation(img, value)
    raise ValueError(f"unknown degradation: {kind}")
