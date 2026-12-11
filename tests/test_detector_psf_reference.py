"""Independent PSF detector integration controls."""

import numpy as np
import pytest

from tools.realism_loop.detector_psf_reference import integrate_detector_pixels


@pytest.mark.unit
@pytest.mark.parametrize("size", [128, 255])
def test_centered_detector_integration_conserves_and_centers_a_symmetric_core(size):
    yy, xx = np.indices((size, size)) - size // 2
    profile = np.exp(-(xx * xx + yy * yy) / (2 * 5.5 ** 2))
    model = profile / profile.sum()
    for stride in (1.0, 2.5, 8.0):
        detector = integrate_detector_pixels(model, stride)
        assert detector.sum() == pytest.approx(1.0, abs=2e-14)
        assert np.unravel_index(np.argmax(detector), detector.shape) == (size // 2, size // 2)
        assert np.abs(np.sum(detector * xx)) < 1e-10
        assert np.abs(np.sum(detector * yy)) < 1e-10


@pytest.mark.unit
def test_detector_integrates_fractional_pixel_edges_and_reports_clipping():
    image = np.zeros((5, 5))
    image[2, 2] = 1.0
    detector = integrate_detector_pixels(image, 2.0, (1.0, 1.0))
    target = np.zeros_like(image)
    target[1:3, 1:3] = 0.25
    np.testing.assert_array_equal(detector, target)
    cropped = integrate_detector_pixels(image, 1.0, (2.5, 0.0))
    assert cropped.sum() == pytest.approx(0.5)
