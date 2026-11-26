from pathlib import Path

import numpy as np
import pytest

from data.ccpd import CHARSET, parse_name, split_of

# example file name from the CCPD README
NAME = "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"


def test_parse_name():
    s = parse_name(Path("ccpd_base") / NAME)
    assert s.subset == "ccpd_base"
    assert np.array_equal(s.box, [154, 383, 386, 473])
    assert s.corners.shape == (4, 2)
    assert s.corners[0].tolist() == [386, 473]  # CCPD lists corners from bottom-right
    assert s.province == "皖"
    assert s.text == "AY339S"
    assert (s.brightness, s.blurriness) == (37, 15)
    assert all(c in CHARSET for c in s.text)


@pytest.mark.parametrize("name", ["0001.jpg", "a-b-c.jpg"])
def test_files_without_annotation_are_skipped(name):
    assert parse_name(Path(name)) is None


def test_split_is_stable():
    names = [f"img_{i}.jpg" for i in range(5000)]
    first = [split_of(n) for n in names]
    assert first == [split_of(n) for n in names]
    assert 0.07 < first.count("test") / len(names) < 0.13
