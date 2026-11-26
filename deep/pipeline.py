"""Pipeline B: YOLO detection, rectification, OCR (EasyOCR / PaddleOCR / own CRNN)."""

import time

import cv2
import numpy as np

from classical.rectify import rectify_crop
from deep.detector import PlateDetector
from deep.ocr import build_reader
from pipelines import PlateResult
from utils.config import resolve


class DeepPipeline:
    name = "deep"

    def __init__(self, cfg: dict, device=None):
        d = cfg["deep"]
        weights = resolve(d["yolo_weights"])
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found: run `python -m deep.train_yolo` first")
        self.detector = PlateDetector(str(weights), d["conf"], d["imgsz"], device)
        self.reader = build_reader(cfg, device)
        self.pad = d["crop_pad"]
        self.plate_size = tuple(cfg["plate"]["size"])

    def run(self, img: np.ndarray, debug: bool = False) -> PlateResult:
        t0 = time.perf_counter()
        found = self.detector.predict(img)
        if found is None:
            return PlateResult(None, 0.0, None, "", 0.0, _ms(t0))
        box, conf = found
        x0, y0, x1, y1 = box
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)

        pw, ph = (x1 - x0) * self.pad, (y1 - y0) * self.pad
        h, w = img.shape[:2]
        cx0, cy0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
        cx1, cy1 = int(min(w, x1 + pw)), int(min(h, y1 + ph))
        crop = img[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            return PlateResult(quad, conf, None, "", 0.0, _ms(t0))
        plate = rectify_crop(crop, self.plate_size)
        text, text_conf = self.reader.read(plate)

        stages = {}
        if debug:
            overlay = img.copy()
            cv2.rectangle(overlay, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 0), 3)
            stages = {"detection": overlay, "plate": plate}
        return PlateResult(quad, conf, plate, text, text_conf, _ms(t0), stages)


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
