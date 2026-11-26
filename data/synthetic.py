"""A synthetic car-park scene with a blue CCPD-style plate.

Used by the tests and as a demo sample, so the repository ships no real plates.

python -m data.synthetic        # writes data/samples/synthetic_*.jpg
"""

import cv2
import numpy as np

from utils.config import load_config, resolve
from utils.image_io import write_image

SCENE_SIZE = (720, 1160)  # w x h, same as CCPD
PLATE_QUAD = [[250, 700], [470, 690], [472, 762], [252, 772]]


def plate_image(text: str = "AB1234", size=(440, 140)) -> np.ndarray:
    """Blue plate, white characters, laid out like a real Chinese plate (GA 36),
    with a filled box standing in for the province character."""
    from classical.segment import CHAR_MM, CHAR_X0_MM, CHAR_Y0_MM, PLATE_MM

    w, h = size
    sx, sy = w / PLATE_MM[0], h / PLATE_MM[1]
    white = (235, 235, 235)
    plate = np.full((h, w, 3), (160, 60, 20), np.uint8)  # BGR blue
    cv2.rectangle(plate, (4, 4), (w - 5, h - 5), white, 2)
    cw, ch = int(CHAR_MM[0] * sx), int(CHAR_MM[1] * sy)
    top = int(CHAR_Y0_MM * sy)
    x0 = int(CHAR_X0_MM[0] * sx)
    cv2.rectangle(plate, (x0 + 6, top + 6), (x0 + cw - 6, top + ch - 6), white, -1)
    for x_mm, char in zip(CHAR_X0_MM[1:], text, strict=False):
        (tw, th), _ = cv2.getTextSize(char, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 8)
        scale = ch / th * 0.95
        (tw, th), _ = cv2.getTextSize(char, cv2.FONT_HERSHEY_SIMPLEX, scale, 8)
        x = int(x_mm * sx + (cw - tw) / 2)
        cv2.putText(
            plate, char, (x, top + ch), cv2.FONT_HERSHEY_SIMPLEX, scale, white, 8, cv2.LINE_AA
        )
    return plate


def scene(text: str = "AB1234", quad=PLATE_QUAD, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = SCENE_SIZE
    img = np.full((h, w, 3), 90, np.uint8)
    img[:] = rng.normal(95, 12, (h, w, 3)).clip(0, 255).astype(np.uint8)
    cv2.rectangle(img, (110, 560), (610, 900), (60, 60, 70), -1)  # car front
    cv2.rectangle(img, (140, 600), (580, 660), (40, 40, 45), -1)  # grille
    img = cv2.GaussianBlur(img, (0, 0), 1.2)

    plate = plate_image(text)
    ph, pw = plate.shape[:2]
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    m = cv2.getPerspectiveTransform(src, np.asarray(quad, np.float32))
    warped = cv2.warpPerspective(plate, m, (w, h))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), m, (w, h))
    img[mask > 0] = warped[mask > 0]
    return img


def main() -> None:
    out = resolve(load_config()["paths"]["samples"])
    out.mkdir(parents=True, exist_ok=True)
    write_image(out / "synthetic_AB1234.jpg", scene("AB1234"))
    write_image(out / "synthetic_K7Q259.jpg", scene("K7Q259", seed=1))
    print(f"wrote samples to {out}")


if __name__ == "__main__":
    main()
