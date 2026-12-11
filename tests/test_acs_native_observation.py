"""Verify the opt-in ACS/WFC F814W native expected-signal pipeline."""

import numpy as np
import pytest

from tools.realism_loop import acs_native


def observe(source, scale=0.05, size=3, boundary="physical_detector_edge", source_stage="scene_linear"):
    return acs_native.observe_acs_f814w_native(
        source, scale, size, boundary=boundary, source_stage=source_stage,
    )


def test_charge_redistribution_distinguishes_interior_and_physical_edge(monkeypatch):
    monkeypatch.setattr(acs_native, "_optical_kernel", lambda _: np.ones((1, 1)))
    source = np.zeros((5, 5))
    source[2, 4] = 1
    physical = observe(source)
    interior = observe(source, boundary="interior_roi")
    np.testing.assert_allclose(physical, 0, atol=1e-15)
    np.testing.assert_allclose(interior[:, -1], [.02, .07, .02], atol=1e-8)
    np.testing.assert_allclose(interior[:, :-1], 0, atol=1e-15)

    source[:] = 0
    source[2, 2] = 1
    expected = [[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]]
    np.testing.assert_allclose(observe(source), expected, atol=1e-8)
    np.testing.assert_allclose(observe(source, boundary="interior_roi"), expected, atol=1e-8)
    assert source.sum() == 1


def test_native_integration_uses_area_even_for_congruent_fractional_grids(monkeypatch):
    monkeypatch.setattr(acs_native, "_optical_kernel", lambda _: np.ones((1, 1)))
    source = np.zeros((10, 10))
    source[4, 4] = 1
    # Fine cell [4, 5] lies wholly inside detector cell [2.5, 5] on both axes.
    expected = np.zeros((4, 4))
    expected[:3, :3] = [[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]]
    np.testing.assert_allclose(observe(source, scale=0.02, size=4), expected, atol=1e-8)

    source[:] = 0
    source[2, 4] = 1  # Half of the input cell enters each of two detector rows.
    expected[:3, :3] *= .5
    expected[:2, :3] += [[.035, .32, .035], [.01, .035, .01]]
    np.testing.assert_allclose(observe(source, scale=0.02, size=4), expected, atol=1e-8)


@pytest.mark.parametrize("stage", ["detector_effective", "drizzled"])
def test_native_observation_rejects_already_processed_input(stage):
    with pytest.raises(ValueError, match="pre-optical"):
        observe(np.ones((3, 3)), source_stage=stage)


@pytest.mark.parametrize("scale", [np.inf, 0, 5e-324, .03])
def test_native_observation_rejects_unworkable_pixel_scale(scale):
    with pytest.raises(ValueError, match="pixel scale|too fine|shortest modelled wavelength"):
        observe(np.ones((3, 3)), scale=scale)


def test_native_optics_conserve_contained_flux_across_input_units():
    source = np.zeros((40, 40))
    source[20, 20] = 1
    reference = observe(source, scale=.02, size=64, boundary="interior_roi")
    assert reference.dtype == np.float64
    assert reference.sum() == pytest.approx(1.0, abs=1e-12)
    assert 0.1 < reference.max() < 0.4
    for unit in (1e-260, 1e45):
        result = observe(source * unit, scale=.02, size=64, boundary="interior_roi")
        np.testing.assert_allclose(result / unit, reference, atol=1e-14, rtol=1e-13)


def test_native_observation_rejects_complex_flux():
    with pytest.raises(ValueError, match="flux must be real"):
        observe([[1 + 2j]])


def test_native_detector_size_uses_full_integer_range(monkeypatch):
    monkeypatch.setattr(acs_native, "_optical_kernel", lambda _: np.ones((1, 1)))
    result = observe(np.ones((1, 1)), size=np.uint8(255), boundary="interior_roi")
    assert result.shape == (255, 255)
    assert result.sum() == pytest.approx(1)
