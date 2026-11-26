import csv
from pathlib import Path

import numpy as np

from utils.geometry import box_iou, quad_to_box


def char_accuracy(pred: str, gt: str) -> float:
    """Share of positions read correctly (a missing character counts as wrong)."""
    if not gt:
        return 0.0
    return sum(p == g for p, g in zip(pred, gt, strict=False)) / len(gt)


def average_precision(scores, is_tp, n_gt: int) -> float:
    """VOC-style AP (all-point interpolation) for one detection per image."""
    if n_gt == 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores, float))
    tp = np.asarray(is_tp, float)[order]
    cum_tp = np.cumsum(tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(tp) + 1)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[1.0], precision, [0.0]])
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    steps = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))


def score_result(result, gt_box, gt_text: str, iou_threshold: float) -> dict:
    """Per-image outcome of one pipeline run."""
    found = result.quad is not None
    iou = box_iou(quad_to_box(result.quad), gt_box) if found else 0.0
    detected = iou >= iou_threshold
    return {
        "found": found,
        "det_score": result.det_score,
        "iou": round(iou, 4),
        "detected": detected,
        "text": result.text,
        "plate_correct": detected and result.text == gt_text,
        "char_acc": round(char_accuracy(result.text, gt_text), 4) if detected else 0.0,
        "ms": result.ms,
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    found = [r for r in rows if r["found"]]
    tp = sum(r["detected"] for r in rows)
    ms = float(np.mean([r["ms"] for r in rows])) if rows else 0.0
    return {
        "images": n,
        "precision": round(tp / len(found), 4) if found else 0.0,
        "recall": round(tp / n, 4) if n else 0.0,
        "map50": round(
            average_precision([r["det_score"] for r in found], [r["detected"] for r in found], n),
            4,
        ),
        "mean_iou": round(float(np.mean([r["iou"] for r in rows])), 4) if rows else 0.0,
        "char_accuracy": round(float(np.mean([r["char_acc"] for r in rows])), 4) if rows else 0.0,
        "plate_accuracy": (
            round(float(np.mean([r["plate_correct"] for r in rows])), 4) if rows else 0.0
        ),
        "ms_mean": round(ms, 1),
        "fps": round(1000 / ms, 2) if ms else 0.0,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")
