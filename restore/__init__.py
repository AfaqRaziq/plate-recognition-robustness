"""Classical restoration, one fix per degradation.

Like degrade/, every function returns (image, affine or None).
Deblurring is non-blind: it uses the PSF of the applied blur, so its numbers
are an upper bound on what deconvolution can recover.
"""

import cv2
import numpy as np

from degrade import motion_kernel
from utils.image_io import to_gray


def _per_channel(img: np.ndarray, fn) -> np.ndarray:
    f = img.astype(np.float64) / 255.0
    out = np.stack([fn(f[..., c]) for c in range(f.shape[2])], axis=2)
    return (out.clip(0, 1) * 255).astype(np.uint8)


def deblur(
    img: np.ndarray,
    length: float,
    method: str = "wiener",
    balance: float = 0.05,
    iterations: int = 30,
):
    from skimage import restoration

    psf = motion_kernel(int(length)).astype(np.float64)
    if psf.shape[0] <= 1:
        return img.copy(), None
    if method == "wiener":
        return _per_channel(img, lambda ch: restoration.wiener(ch, psf, balance)), None
    if method == "richardson_lucy":
        fn = lambda ch: restoration.richardson_lucy(ch, psf, num_iter=iterations)  # noqa: E731
        return _per_channel(img, fn), None
    raise ValueError(f"unknown deblur method: {method}")


def clahe(img: np.ndarray, clip: float = 3.0, tile: int = 8):
    """CLAHE on the lightness channel only, so colours are kept."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), None


def retinex(img: np.ndarray, sigma: float = 80.0):
    """Single-scale Retinex: log(image) - log(blurred image), stretched to 0-255."""
    f = img.astype(np.float32) + 1.0
    r = np.log(f) - np.log(cv2.GaussianBlur(f, (0, 0), sigma))
    lo, hi = np.percentile(r, 1), np.percentile(r, 99)
    return ((r - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255).astype(np.uint8), None


def denoise(img: np.ndarray, h: float = 12):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21), None


def estimate_rotation(img: np.ndarray, max_angle: float = 35) -> float:
    """Median angle of long, roughly horizontal lines (degrees, image coords)."""
    gray = to_gray(img)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 360, threshold=100, minLineLength=gray.shape[1] // 6, maxLineGap=10
    )
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) <= max_angle:
            angles.append(a)
    return float(np.median(angles)) if angles else 0.0


def deskew(img: np.ndarray, max_angle: float = 35):
    angle = estimate_rotation(img, max_angle)
    if abs(angle) < 0.5:
        return img.copy(), None
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE), m


def apply(img: np.ndarray, kind: str, value: float, cfg: dict):
    """The restoration that matches a degradation."""
    if kind == "motion_blur":
        return deblur(img, value, cfg["deblur"], cfg["wiener_balance"], cfg["rl_iterations"])
    if kind == "darkness":
        return clahe(img) if cfg["low_light"] == "clahe" else retinex(img)
    if kind == "noise":
        return denoise(img, cfg["nlmeans_h"])
    if kind == "rotation":
        return deskew(img, cfg["max_deskew_deg"])
    raise ValueError(f"unknown degradation: {kind}")
