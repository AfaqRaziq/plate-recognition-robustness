import cv2
import numpy as np


def order_corners(pts) -> np.ndarray:
    """Top-left, top-right, bottom-right, bottom-left (clockwise on screen)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    centre = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - centre[1], pts[:, 0] - centre[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def warp_quad(img: np.ndarray, quad, size: tuple[int, int]) -> np.ndarray:
    """Warp a quadrilateral to a w x h rectangle, long side horizontal."""
    q = order_corners(quad)
    if np.linalg.norm(q[3] - q[0]) > np.linalg.norm(q[1] - q[0]):
        q = np.roll(q, -1, axis=0)
    w, h = size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (w, h))


def quad_to_box(quad) -> np.ndarray:
    q = np.asarray(quad, np.float32).reshape(-1, 2)
    return np.array([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()], np.float32)


def box_iou(a, b) -> float:
    """IoU of two [x0, y0, x1, y1] boxes."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def transform_points(points, matrix) -> np.ndarray:
    """Apply a 2x3 affine matrix (or None for identity) to N x 2 points."""
    points = np.asarray(points, np.float32).reshape(-1, 2)
    if matrix is None:
        return points
    return points @ matrix[:, :2].T + matrix[:, 2]


def compose(first, second):
    """Affine that applies `first` then `second` (either may be None)."""
    if first is None:
        return second
    if second is None:
        return first
    a = np.vstack([first, [0, 0, 1]])
    b = np.vstack([second, [0, 0, 1]])
    return (b @ a)[:2]
