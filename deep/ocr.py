"""Plate readers for the deep pipeline. Each returns (text, confidence)."""

import numpy as np

from data.ccpd import CHARSET


def last_chars(text: str, n: int) -> str:
    """Keep plate characters only and drop the province (leftmost) if read."""
    return "".join(c for c in text.upper() if c in CHARSET)[-n:]


class EasyOcrReader:
    def __init__(self, n_chars: int, gpu: bool = False):
        import easyocr

        self.reader = easyocr.Reader(["en"], gpu=gpu, verbose=False)
        self.n_chars = n_chars

    def read(self, plate: np.ndarray) -> tuple[str, float]:
        out = self.reader.readtext(plate, detail=1, paragraph=False, allowlist=CHARSET)
        if not out:
            return "", 0.0
        out.sort(key=lambda r: min(p[0] for p in r[0]))
        text = "".join(t for _, t, _ in out)
        return last_chars(text, self.n_chars), float(np.mean([c for _, _, c in out]))


class PaddleOcrReader:
    """PaddleOCR 2.x API."""

    def __init__(self, n_chars: int, gpu: bool = False):
        from paddleocr import PaddleOCR

        self.reader = PaddleOCR(use_angle_cls=False, lang="en", use_gpu=gpu, show_log=False)
        self.n_chars = n_chars

    def read(self, plate: np.ndarray) -> tuple[str, float]:
        out = self.reader.ocr(plate, cls=False)
        if not out or out[0] is None:
            return "", 0.0
        lines = sorted(out[0], key=lambda r: min(p[0] for p in r[0]))
        text = "".join(t for _, (t, _) in lines)
        return last_chars(text, self.n_chars), float(np.mean([c for _, (_, c) in lines]))


class CrnnReader:
    def __init__(self, weights: str, device=None):
        import torch

        from deep.crnn import CRNN

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(weights, map_location=self.device, weights_only=True)
        self.charset = ckpt["charset"]
        self.height, self.width = ckpt["height"], ckpt["width"]
        self.model = CRNN(len(self.charset) + 1).to(self.device).eval()
        self.model.load_state_dict(ckpt["state_dict"])

    def read(self, plate: np.ndarray) -> tuple[str, float]:
        from deep.crnn import greedy_decode, to_tensor

        x = to_tensor(plate, self.height, self.width).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            log_probs = self.model(x)  # T x 1 x C
        ((text, conf),) = greedy_decode(log_probs, self.charset)
        return text, conf


def build_reader(cfg: dict, device=None):
    deep = cfg["deep"]
    n = cfg["plate"]["n_chars"]
    if deep["recogniser"] == "easyocr":
        return EasyOcrReader(n, deep["gpu"])
    if deep["recogniser"] == "paddleocr":
        return PaddleOcrReader(n, deep["gpu"])
    if deep["recogniser"] == "crnn":
        from utils.config import resolve

        return CrnnReader(str(resolve(deep["crnn_weights"])), device)
    raise ValueError(f"unknown recogniser: {deep['recogniser']}")
