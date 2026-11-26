"""Plate candidates from vertical edges + morphology, then scoring."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Candidate:
    rect: tuple  # cv2.minAreaRect output
    quad: np.ndarray  # 4 x 2 corners
    score: float
    aspect: float
    edge_density: float
    transitions: int = 0


def edge_map(gray: np.ndarray) -> np.ndarray:
    """Vertical Sobel edges (plates are dense in vertical strokes) + Otsu."""
    sobel = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    sobel = cv2.convertScaleAbs(sobel)
    _, binary = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def close_regions(edges: np.ndarray, kernel_wh) -> np.ndarray:
    """Closing with a wide rectangle merges the characters into one blob."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, tuple(kernel_wh))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def midline_transitions(edges: np.ndarray, rect) -> int:
    """Edge on/off changes along the long axis of a candidate, through its middle.

    A row of characters gives many (two edges per stroke); grilles, lamps and
    bumpers give few.
    """
    (cx, cy), (w, h), angle = rect
    if w < h:
        w, h, angle = h, w, angle + 90
    m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    upright = cv2.warpAffine(edges, m, edges.shape[::-1], flags=cv2.INTER_NEAREST)
    x0, x1 = int(cx - w / 2), int(cx + w / 2)
    rows = [int(cy + f * h) for f in (-0.15, 0.0, 0.15)]
    counts = []
    for y in rows:
        if 0 <= y < upright.shape[0]:
            line = upright[y, max(x0, 0) : max(x1, 0)] > 0
            counts.append(int(np.count_nonzero(line[1:] != line[:-1])))
    return max(counts) if counts else 0


def find_candidates(gray: np.ndarray, cfg: dict) -> tuple[list[Candidate], dict]:
    """Returns candidates sorted by score (best first) and the debug images.

    Closing runs at several kernel sizes, because a plate close to the camera
    needs a wider kernel to merge into one blob than a distant one.
    """
    edges = edge_map(gray)
    kernels = cfg["close_kernels"]
    img_area = gray.shape[0] * gray.shape[1]
    lo_aspect, hi_aspect = cfg["aspect_range"]
    lo_area, hi_area = cfg["area_range"]
    min_transitions = cfg["min_transitions"]

    candidates = []
    closed_all = np.zeros_like(edges)
    for kernel in kernels:
        closed = close_regions(edges, kernel)
        closed_all |= closed
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv2.minAreaRect(contour)
            w, h = rect[1]
            if min(w, h) < 8:
                continue
            aspect = max(w, h) / min(w, h)
            area = w * h / img_area
            if not (lo_aspect <= aspect <= hi_aspect and lo_area <= area <= hi_area):
                continue
            quad = cv2.boxPoints(rect).astype(np.float32)
            mask = np.zeros_like(edges)
            cv2.fillPoly(mask, [quad.astype(np.int32)], 255)
            density = float((edges[mask > 0] > 0).mean())
            if density < cfg["min_edge_density"]:
                continue
            transitions = midline_transitions(edges, rect)
            if transitions < min_transitions:
                continue
            # plate-shaped, edge-dense, with a row of character strokes
            score = density * np.exp(-abs(aspect - cfg["target_aspect"]) / 2)
            if min_transitions:
                score *= min(transitions / (2 * min_transitions), 1.0)
            candidates.append(
                Candidate(rect, quad, float(score), float(aspect), density, transitions)
            )

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates, {"edges": edges, "closed": closed_all}
