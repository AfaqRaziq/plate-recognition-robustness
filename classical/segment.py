"""Split a rectified plate into character images."""

import cv2
import numpy as np

from utils.image_io import to_gray


def binarize(plate: np.ndarray, method: str = "otsu") -> np.ndarray:
    """Characters white on black, whatever the plate colours are.

    Otsu (global) or adaptive (local mean, copes with uneven light) picks the
    threshold; the polarity is chosen so the characters are the minority
    class, which holds for blue/white and white/black plates alike.
    """
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(to_gray(plate))
    if method == "adaptive":
        block = (gray.shape[0] // 2) | 1  # about half the plate height, odd
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, 0
        )
    else:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = binary.shape
    inner = binary[int(0.15 * h) : int(0.85 * h)]
    if (inner > 0).mean() > 0.5:
        binary = 255 - binary
    # blank a thin border so characters cannot merge with the plate frame
    my, mx = max(1, int(0.05 * h)), max(1, int(0.02 * w))
    binary[:my], binary[-my:], binary[:, :mx], binary[:, -mx:] = 0, 0, 0, 0
    return binary


def split_wide(box, binary: np.ndarray, max_width: float) -> list[tuple]:
    """Split touching characters at the column with the least ink."""
    x, y, w, h = box
    if w <= max_width:
        return [box]
    cols = (binary[y : y + h, x : x + w] > 0).sum(axis=0)
    lo, hi = int(w * 0.3), int(w * 0.7)
    cut = lo + int(np.argmin(cols[lo:hi])) if hi > lo else w // 2
    left, right = (x, y, cut, h), (x + cut, y, w - cut, h)
    return split_wide(left, binary, max_width) + split_wide(right, binary, max_width)


def consistent(boxes: list[tuple], h: int, w: int) -> list[tuple]:
    """Keep boxes that look like one row of characters.

    Characters on a plate share a height and a baseline; frame slivers, rivets
    and broken pieces of the province character do not.
    """
    tall = [b for b in boxes if b[3] >= 0.45 * h]
    if len(tall) < 3:
        return boxes
    med_h = float(np.median([b[3] for b in tall]))
    med_cy = float(np.median([b[1] + b[3] / 2 for b in tall]))
    med_w = float(np.median([b[2] for b in tall]))
    kept = []
    for x, y, bw, bh in boxes:
        if not 0.7 * med_h <= bh <= 1.3 * med_h or abs(y + bh / 2 - med_cy) > 0.15 * h:
            continue
        at_edge = x <= 0.04 * w or x + bw >= 0.96 * w
        if at_edge and bw < 0.5 * med_w:  # a sliver of the plate frame
            continue
        kept.append((x, y, bw, bh))
    return kept


# Chinese plate standard (GA 36): 440 x 140 mm, characters 45 x 90 mm, 12 mm
# apart, a 34 mm gap after the second one, 15.5 mm side margins.
PLATE_MM = (440, 140)
CHAR_X0_MM = (15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5)
CHAR_MM = (45, 90)
CHAR_Y0_MM = 25


def layout_boxes(w: int, h: int, n_chars: int, pad_mm: float = 4.0) -> list[tuple]:
    """Slots of the last `n_chars` characters on a rectified plate (x, y, w, h)."""
    sx, sy = w / PLATE_MM[0], h / PLATE_MM[1]
    boxes = []
    for x0 in CHAR_X0_MM[-n_chars:]:
        x = int(max(0, (x0 - pad_mm) * sx))
        y = int(max(0, (CHAR_Y0_MM - pad_mm) * sy))
        boxes.append(
            (x, y, int((CHAR_MM[0] + 2 * pad_mm) * sx), int((CHAR_MM[1] + 2 * pad_mm) * sy))
        )
    return boxes


def bright_characters(plate: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """CLAHE grayscale plate turned so the characters are the bright part.

    `binary` (from binarize) marks the characters; if they are darker than the
    background in the grayscale image, the image is inverted.
    """
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(to_gray(plate))
    fg = binary > 0
    if fg.any() and (~fg).any() and gray[fg].mean() < gray[~fg].mean():
        gray = 255 - gray
    return gray


def segment(plate: np.ndarray, cfg: dict, n_chars: int) -> tuple[list[np.ndarray], dict]:
    """Returns up to `n_chars` character crops, left to right.

    "components": binary connected components filtered by size and row
    consistency, rightmost ones kept. "layout": grayscale crops of the slots of
    the standard plate layout; it needs no thresholding of the characters
    themselves, but relies on a well-rectified plate.
    """
    binary = binarize(plate, cfg.get("threshold", "otsu"))
    if cfg.get("segmentation", "components") == "layout":
        h, w = binary.shape
        gray = bright_characters(plate, binary)
        return _crops(gray, layout_boxes(w, h, n_chars), binary)

    h, w = binary.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    lo_h, hi_h = cfg["char_height_range"]
    lo_w, hi_w = cfg["char_width_range"]

    boxes = []
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if not (lo_h * h <= bh <= hi_h * h) or bw > 2.5 * hi_w * w or area < 15:
            continue
        boxes += split_wide((x, y, bw, bh), binary, hi_w * w)
    boxes = [b for b in boxes if b[2] >= lo_w * w * 0.5]
    if cfg.get("consistency", True):
        boxes = consistent(boxes, h, w)
    boxes.sort(key=lambda b: b[0])
    # the province character on the left often breaks into pieces; the 6
    # characters we read are the rightmost ones
    boxes = boxes[-n_chars:]

    return _crops(binary, boxes)


def _crops(
    source: np.ndarray, boxes: list[tuple], binary: np.ndarray | None = None
) -> tuple[list[np.ndarray], dict]:
    binary = source if binary is None else binary
    chars = [source[y : y + bh, x : x + bw] for x, y, bw, bh in boxes]
    overlay = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
    for x, y, bw, bh in boxes:
        cv2.rectangle(overlay, (x, y), (x + bw - 1, y + bh - 1), (0, 200, 0), 1)
    return chars, {"binary": binary, "segments": overlay}
