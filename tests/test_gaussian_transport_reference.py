"""Tests for the independent analytic transport oracles."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest
from scipy.integrate import quad

from tools.realism_loop.gaussian_transport_reference import (
    first_interaction_fractions,
    gaussian_ray_optical_depth,
    mixed_emission_transmission,
    projected_gaussian_taper_moments,
)
from tools.realism_loop.point_column_audit import audit_point_columns


@pytest.mark.unit
def test_gaussian_columns_match_anisotropic_central_half_chords() -> None:
    scale = np.array([0.40, 0.08, 0.08])
    peak = 2.0 / (math.sqrt(2.0 * math.pi) * scale[2])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    tau = gaussian_ray_optical_depth(
        np.zeros(3), np.eye(3), np.zeros(3), scale, rotation, peak,
    )
    np.testing.assert_allclose(tau, [1.0, 5.0, 1.0], rtol=1e-13)

    full_column = gaussian_ray_optical_depth(
        np.zeros(3), np.eye(3), np.zeros(3), scale, rotation, peak, start=-math.inf,
    )
    np.testing.assert_allclose(full_column, 2.0 * tau, rtol=1e-13)


@pytest.mark.unit
def test_gaussian_finite_segment_matches_direct_quadrature() -> None:
    origin = np.array([0.29, -0.06, 0.08])
    ray = np.array([-0.8, 0.3, -0.2])
    ray /= np.linalg.norm(ray)
    scale = np.array([0.23, 0.09, 0.17])
    centre = np.array([-0.1, 0.02, -0.05])
    angle = 0.38
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    peak = 1.77

    def density(t: float) -> float:
        local = ((origin + t * ray - centre) @ rotation) / scale
        return peak * math.exp(-0.5 * float(local @ local))

    for start, stop in [(0.0, 0.6), (0.4, 1.0), (1.3, 1.6)]:
        reference, _ = quad(density, start, stop, epsabs=1e-14)
        result = gaussian_ray_optical_depth(
            origin, ray, centre, scale, rotation, peak, start=start, stop=stop,
        )
        assert float(result) == pytest.approx(reference, rel=1e-12, abs=1e-14)


@pytest.mark.unit
def test_mixed_emission_covers_thin_and_thick_limits() -> None:
    tau = np.array([0.0, 1e-8, 0.1, 1.0, 10.0, 100.0])
    reference = np.array([quad(lambda t: math.exp(-t * x), 0.0, 1.0)[0] for x in tau])
    np.testing.assert_allclose(mixed_emission_transmission(tau), reference, rtol=1e-13)


@pytest.mark.unit
def test_first_interaction_closes_each_spectral_budget_and_respects_layer_order() -> None:
    tau = np.array([[0.0, 0.0], [1e-12, 2e-12], [0.5, 2.0], [20.0, 1.0]])
    albedo = [0.0, 1.0]
    escaped, absorbed, scattered = first_interaction_fractions(tau, albedo)
    np.testing.assert_allclose(escaped, np.exp(-tau.sum(axis=-1)), rtol=1e-14)
    np.testing.assert_allclose(absorbed[:, 0], -np.expm1(-tau[:, 0]), rtol=1e-14)
    np.testing.assert_allclose(scattered[:, 1], np.exp(-tau[:, 0]) * -np.expm1(-tau[:, 1]))
    np.testing.assert_array_equal(absorbed[:, 1], 0.0)
    np.testing.assert_array_equal(scattered[:, 0], 0.0)
    np.testing.assert_allclose(escaped + (absorbed + scattered).sum(axis=-1), 1.0, atol=2e-16)

    escape_reversed, abs_reversed, _ = first_interaction_fractions(tau[:, ::-1], albedo[::-1])
    np.testing.assert_allclose(escaped, escape_reversed)
    assert abs_reversed[3, 1] < absorbed[3, 0]


@pytest.mark.unit
def test_central_source_in_gaussian_dust_first_interaction_matches_half_chords() -> None:
    axes = np.array([0.40, 0.08, 0.08])
    peak = 2.0 / (math.sqrt(2.0 * math.pi) * axes[-1])
    half_chords = gaussian_ray_optical_depth(
        np.zeros(3), np.eye(3), np.zeros(3), axes, np.eye(3), peak,
    )
    escaped, absorbed, scattered = first_interaction_fractions(half_chords[:, None], 0.25)
    np.testing.assert_allclose(escaped, np.exp(-np.array([5.0, 1.0, 1.0])))
    np.testing.assert_allclose(absorbed[:, 0], 0.75 * (1.0 - escaped))
    np.testing.assert_allclose(scattered[:, 0], 0.25 * (1.0 - escaped))


@pytest.mark.unit
def test_point_column_audit_distinguishes_packed_depth_and_render_order() -> None:
    cloud = {
        "centre": [0.0, 0.0, 0.0], "scale": [0.5, 0.4, 0.1],
        "quaternion": [0.0, 0.0, 0.0, 1.0],
        "tauV0Bits": int.from_bytes(struct.pack("<e", 0.5), "little"),
    }
    k = np.array([2.0, 1.0, 0.25])
    clear = np.array([10.0, 2.0, 0.1])
    transmission = np.exp(-0.5 * k)
    result = audit_point_columns({
        "rasterMode": "physical", "bands": ["FUV", "g", "test"], "kExt": k,
        "cases": [{
            "view": "aligned", "scene": "two coincident clouds", "depth": 0,
            "towardObserver": [0.0, 0.0, 1.0], "materials": [cloud, cloud],
            "position": [0.0, 0.0, 0.0], "clear": clear,
            "forward": clear * transmission, "reversed": clear,
        }],
    })
    np.testing.assert_allclose(result["cases"][0]["expected"], transmission, rtol=1e-13)
    np.testing.assert_allclose(result["overall"]["maxOrderDelta"], 1.0 - transmission)


@pytest.mark.unit
def test_projected_support_changes_flux_and_second_moment_independently() -> None:
    q_max = 6.8
    hard_mass, hard_second = projected_gaussian_taper_moments(q_max, inner_fraction=1.0)
    ev = math.exp(-0.5 * q_max)
    assert hard_mass == pytest.approx(1.0 - ev)
    assert hard_second == pytest.approx((2.0 - (q_max + 2.0) * ev) / hard_mass)

    low_mass, low_second = projected_gaussian_taper_moments(4.5)
    high_mass, high_second = projected_gaussian_taper_moments(q_max)
    assert high_mass / low_mass == pytest.approx(1.106443, rel=2e-6)
    assert low_second < high_second < 2.0


@pytest.mark.unit
def test_very_wide_projected_support_retains_the_untapered_gaussian() -> None:
    for inner_fraction in (0.0, 0.72, 1.0):
        mass, second = projected_gaussian_taper_moments(1e6, inner_fraction=inner_fraction)
        assert mass == pytest.approx(1.0, abs=1e-9)
        assert second == pytest.approx(2.0, abs=1e-9)
