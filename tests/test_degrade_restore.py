import numpy as np
import pytest

import degrade
import restore
from data.synthetic import PLATE_QUAD, scene
from utils.geometry import quad_to_box, transform_points


@pytest.fixture(scope="module")
def img():
    return scene()


def psnr(a, b) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255**2 / mse)


def test_levels_get_worse(img):
    for kind, values in (("motion_blur", [3, 11, 21]), ("noise", [10, 20, 40])):
        scores = [psnr(img, degrade.apply(img, kind, v)[0]) for v in values]
        assert scores == sorted(scores, reverse=True), kind


def test_darkness_gamma(img):
    dark, _ = degrade.darkness(img, 2.0)
    assert dark.mean() < img.mean()
    same, _ = degrade.darkness(img, 1.0)
    assert np.abs(same.astype(int) - img).max() <= 1


def test_noise_is_seeded(img):
    a, _ = degrade.noise(img, 20, seed=3)
    b, _ = degrade.noise(img, 20, seed=3)
    assert np.array_equal(a, b)


def test_rotation_moves_ground_truth(img):
    rotated, m = degrade.rotation(img, 15)
    centre = np.array([[img.shape[1] / 2, img.shape[0] / 2]])
    assert np.allclose(transform_points(centre, m), centre, atol=1e-3)
    moved = quad_to_box(transform_points(PLATE_QUAD, m))
    assert not np.allclose(moved, quad_to_box(PLATE_QUAD))


def test_restoration_helps(img):
    blurred, _ = degrade.motion_blur(img, 11)
    deblurred, _ = restore.deblur(blurred, 11)
    assert psnr(img, deblurred) > psnr(img, blurred)

    noisy, _ = degrade.noise(img, 30, seed=1)
    assert psnr(img, restore.denoise(noisy)[0]) > psnr(img, noisy)

    dark, _ = degrade.darkness(img, 2.5)
    assert restore.clahe(dark)[0].mean() > dark.mean()
    assert restore.retinex(dark)[0].mean() > dark.mean()


def test_deskew_undoes_rotation(img):
    # the synthetic plate is already a little tilted, so compare with the unrotated estimate
    base = restore.estimate_rotation(img)
    rotated, _ = degrade.rotation(img, 10)
    assert restore.estimate_rotation(rotated) == pytest.approx(base - 10, abs=1.5)
    fixed, m = restore.deskew(rotated)
    assert m is not None
    assert abs(restore.estimate_rotation(fixed)) < 1.5  # straightened
