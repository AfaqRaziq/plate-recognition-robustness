"""Template matching against mean character images cut from CCPD."""

import cv2
import numpy as np

from data.ccpd import CHARSET

LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"


def normalise_char(char: np.ndarray, size) -> np.ndarray:
    """Pad to the template aspect ratio, resize, scale to [0, 1]."""
    w, h = size
    ch, cw = char.shape
    target_w = max(cw, int(round(ch * w / h)))
    target_h = max(ch, int(round(cw * h / w)))
    canvas = np.zeros((target_h, target_w), np.uint8)
    y0, x0 = (target_h - ch) // 2, (target_w - cw) // 2
    canvas[y0 : y0 + ch, x0 : x0 + cw] = char
    return cv2.resize(canvas, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


class TemplateMatcher:
    def __init__(self, path, size):
        data = np.load(path)
        self.chars = str(data["chars"])
        self.templates = data["templates"].astype(np.float32)  # N x h x w
        self.size = tuple(size)

    def _scores(self, glyph: np.ndarray) -> np.ndarray:
        g = glyph - glyph.mean()
        t = self.templates - self.templates.mean(axis=(1, 2), keepdims=True)
        num = (t * g).sum(axis=(1, 2))
        den = np.sqrt((t**2).sum(axis=(1, 2)) * (g**2).sum()) + 1e-6
        return num / den  # normalised cross-correlation per template

    def read(self, chars: list[np.ndarray]) -> tuple[str, float]:
        """First position is always a letter on CCPD plates."""
        text, scores = [], []
        for pos, char in enumerate(chars):
            s = self._scores(normalise_char(char, self.size))
            allowed = LETTERS if pos == 0 else CHARSET
            mask = np.array([c in allowed for c in self.chars])
            s = np.where(mask, s, -np.inf)
            best = int(np.argmax(s))
            text.append(self.chars[best])
            scores.append(float(s[best]))
        return "".join(text), float(np.mean(scores)) if scores else 0.0
