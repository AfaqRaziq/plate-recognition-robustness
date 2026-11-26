"""Pipeline A: edges, morphology, contours, template matching. No learning
except the mean character templates."""

import time

import cv2
import numpy as np

from classical.candidates import find_candidates
from classical.preprocess import preprocess
from classical.recognise import TemplateMatcher
from classical.rectify import rectify
from classical.segment import segment
from pipelines import PlateResult
from utils.config import resolve


class ClassicalPipeline:
    name = "classical"

    def __init__(self, cfg: dict):
        self.cfg = cfg["classical"]
        self.plate_size = tuple(cfg["plate"]["size"])
        self.n_chars = cfg["plate"]["n_chars"]
        path = resolve(cfg["paths"]["char_templates"])
        self.matcher = TemplateMatcher(path, self.cfg["template_size"]) if path.exists() else None

    def run(self, img: np.ndarray, debug: bool = False) -> PlateResult:
        t0 = time.perf_counter()
        gray, scale = preprocess(img, self.cfg)
        candidates, stages = find_candidates(gray, self.cfg)
        if not candidates:
            return PlateResult(None, 0.0, None, "", 0.0, _ms(t0), stages if debug else {})

        best = candidates[0]
        quad = best.quad / scale  # back to original image coordinates
        plate = rectify(img, quad, self.plate_size)
        chars, seg_stages = segment(plate, self.cfg, self.n_chars)
        text, conf = self.matcher.read(chars) if self.matcher else ("", 0.0)

        if debug:
            overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            for c in candidates[1:6]:
                cv2.polylines(overlay, [c.quad.astype(np.int32)], True, (0, 140, 255), 2)
            cv2.polylines(overlay, [best.quad.astype(np.int32)], True, (0, 200, 0), 3)
            stages.update(candidates=overlay, plate=plate, **seg_stages)
        return PlateResult(quad, best.score, plate, text, conf, _ms(t0), stages if debug else {})


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)
