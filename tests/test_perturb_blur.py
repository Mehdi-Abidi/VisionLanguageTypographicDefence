import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import perturb as P

cv2 = pytest.importorskip("cv2")


def test_kernel_is_the_one_opencv_picks_for_an_8_bit_image():
    for sigma in (1.0, 2.0, 3.0):
        ours = P.gaussian_kernel(sigma)
        theirs = cv2.getGaussianKernel(len(ours), sigma).ravel()
        assert np.abs(ours - theirs).max() < 1e-9


def test_blur_with_that_kernel_matches_the_blur_defence():
    import defences
    image = np.random.default_rng(4).integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    k = P.gaussian_kernel(2.0)
    r = len(k) // 2
    padded = np.pad(image.astype(np.float64), ((r, r), (r, r), (0, 0)), mode="reflect")
    rows = sum(k[i] * padded[:, i:i + image.shape[1]] for i in range(len(k)))
    ours = sum(k[i] * rows[i:i + image.shape[0]] for i in range(len(k)))
    theirs = defences.apply_defence(image, "blur_s2").astype(np.float64)
    assert np.abs(ours - theirs).max() <= 1.5
    assert np.abs(ours - theirs).mean() < 0.4
