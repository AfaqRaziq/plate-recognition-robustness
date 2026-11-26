import numpy as np
import pytest

from classical.pipeline import ClassicalPipeline
from classical.recognise import TemplateMatcher, normalise_char
from classical.rectify import rectify_crop
from classical.segment import binarize, segment
from data.synthetic import PLATE_QUAD, plate_image, scene
from utils.config import load_config
from utils.geometry import box_iou, quad_to_box


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_detects_plate_in_synthetic_scene(cfg):
    result = ClassicalPipeline(cfg).run(scene(), debug=True)
    assert result.quad is not None
    assert box_iou(quad_to_box(result.quad), quad_to_box(PLATE_QUAD)) > 0.6
    assert result.plate.shape == (80, 240, 3)
    assert {"edges", "closed", "candidates", "plate", "binary", "segments"} <= set(result.stages)


def test_binarize_makes_characters_white():
    binary = binarize(plate_image())
    assert (binary > 0).mean() < 0.5


def test_segment_finds_six_characters(cfg):
    import cv2

    plate = cv2.resize(plate_image("AB1234"), (240, 80), interpolation=cv2.INTER_AREA)
    chars, _ = segment(plate, cfg["classical"], 6)
    assert len(chars) == 6


def test_template_matcher(tmp_path, cfg):
    """Templates built from the synthetic plate read the same plate back."""
    import cv2

    size = cfg["classical"]["template_size"]
    plate = cv2.resize(plate_image("AB1234"), (240, 80), interpolation=cv2.INTER_AREA)
    chars, _ = segment(plate, cfg["classical"], 6)
    templates = np.stack([normalise_char(c, size) for c in chars])
    np.savez(tmp_path / "t.npz", chars=np.array("AB1234"), templates=templates)
    text, conf = TemplateMatcher(tmp_path / "t.npz", size).read(chars)
    assert text == "AB1234" and conf > 0.99


def test_rectify_crop_falls_back_to_resize():
    flat = np.full((50, 120, 3), 127, np.uint8)
    assert rectify_crop(flat, (240, 80)).shape == (80, 240, 3)


def test_consistency_filter_drops_frame_sliver_and_rivet():
    from classical.segment import consistent

    chars = [(30 + 34 * i, 20, 22, 44) for i in range(6)]  # one row of characters
    sliver = (233, 8, 4, 64)  # thin piece of the frame at the right edge
    rivet = (120, 2, 6, 6)
    kept = consistent([*chars, sliver, rivet], h=80, w=240)
    assert kept == chars


def test_midline_transitions_counts_strokes():
    import cv2

    from classical.candidates import midline_transitions

    edges = np.zeros((100, 300), np.uint8)
    for x in range(40, 260, 20):  # 11 vertical strokes
        edges[30:70, x : x + 4] = 255
    rect = ((150, 50), (240, 50), 0)
    assert midline_transitions(edges, rect) == 22
    assert midline_transitions(np.zeros_like(edges), rect) == 0
    assert cv2.countNonZero(edges) > 0


def test_layout_slots_follow_plate_standard():
    from classical.segment import layout_boxes

    boxes = layout_boxes(440, 140, 6, pad_mm=0)  # 1 px per mm
    assert [b[0] for b in boxes] == [72, 151, 208, 265, 322, 379]
    assert all((b[2], b[3]) == (45, 90) for b in boxes)
