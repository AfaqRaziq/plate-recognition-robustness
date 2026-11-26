import cv2
import numpy as np


def read_image(path) -> np.ndarray:
    # cv2.imread fails on non-ASCII paths on Windows, imdecode does not
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return img


def write_image(path, img: np.ndarray, quality: int = 95) -> None:
    ext = str(path).rsplit(".", 1)[-1].lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in ("jpg", "jpeg") else []
    ok, buf = cv2.imencode("." + ext, img, params)
    if not ok:
        raise ValueError(f"could not encode {path}")
    buf.tofile(str(path))


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
