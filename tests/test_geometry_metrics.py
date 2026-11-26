import numpy as np
import pytest

from experiments.metrics import average_precision, char_accuracy
from utils.geometry import box_iou, compose, order_corners, quad_to_box, transform_points, warp_quad


def test_order_corners_from_ccpd_order():
    # CCPD gives bottom-right, bottom-left, top-left, top-right
    ccpd = [[386, 473], [177, 454], [154, 383], [363, 402]]
    assert order_corners(ccpd).tolist() == [[154, 383], [363, 402], [386, 473], [177, 454]]


def test_warp_quad_keeps_long_side_horizontal():
    img = np.zeros((100, 100, 3), np.uint8)
    img[10:40, 10:90] = 255
    out = warp_quad(img, [[10, 10], [89, 10], [89, 39], [10, 39]], (240, 80))
    assert out.shape == (80, 240, 3) and out.mean() > 250


def test_box_iou():
    assert box_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert box_iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert box_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert quad_to_box([[3, 4], [9, 1], [7, 8], [2, 6]]).tolist() == [2, 1, 9, 8]


def test_transform_and_compose():
    shift = np.array([[1, 0, 5], [0, 1, -2]], np.float32)
    pts = transform_points([[0, 0], [1, 1]], shift)
    assert pts.tolist() == [[5, -2], [6, -1]]
    twice = compose(shift, shift)
    assert transform_points([[0, 0]], twice).tolist() == [[10, -4]]
    assert transform_points([[1, 2]], None).tolist() == [[1, 2]]
    assert compose(None, shift) is shift


def test_char_accuracy():
    assert char_accuracy("AB1234", "AB1234") == 1.0
    assert char_accuracy("AB1284", "AB1234") == pytest.approx(5 / 6)
    assert char_accuracy("AB", "AB1234") == pytest.approx(2 / 6)
    assert char_accuracy("", "AB1234") == 0.0


def test_average_precision():
    # perfect ranking, all correct
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1.0)
    # one miss among detections, one image without detection
    ap = average_precision([0.9, 0.8, 0.7], [True, False, True], 4)
    assert ap == pytest.approx(0.25 * 1.0 + 0.25 * (2 / 3))
    assert average_precision([], [], 3) == 0.0
