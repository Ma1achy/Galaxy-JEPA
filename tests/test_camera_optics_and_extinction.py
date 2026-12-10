"""Iteration 15 automated tests for Fourier-optics pupil PSFs and Mode A/B forward-model integrity."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.forward_model import (
    PUPIL_SPECS_BY_SPIDER,
    apply_mode_b_forward_model,
    build_instrument_psf_kernel,
    compute_fourier_pupil_psf,
    load_band_specs,
)
from tools.realism_loop.mode_a_detail_metrics import compute_mode_a_detail_metrics


def test_fourier_pupil_psf_double_aperture_halves_fwhm_and_quadruples_area() -> None:
    """Doubling primary mirror diameter D at fixed wavelength halves PSF FWHM and quadruples A_eff."""
    p_2m = replace(
        PUPIL_SPECS_BY_SPIDER["4vane_45deg_airy"],
        aperture_diameter_m=2.0,
        wavefront_rms_nm=0.0,
        seeing_fwhm_arcsec=0.0,
    )
    p_4m = replace(p_2m, aperture_diameter_m=4.0)

    psf1, fwhm1, area1 = compute_fourier_pupil_psf(
        p_2m, wavelength_um=0.55, angular_step_arcsec=0.004, grid_size=256
    )
    psf2, fwhm2, area2 = compute_fourier_pupil_psf(
        p_4m, wavelength_um=0.55, angular_step_arcsec=0.004, grid_size=256
    )

    assert math.isclose(float(np.sum(psf1)), 1.0, rel_tol=1e-5)
    assert math.isclose(float(np.sum(psf2)), 1.0, rel_tol=1e-5)
    assert 0.48 <= (fwhm2 / fwhm1) <= 0.52, f"Expected 0.50x FWHM ratio, got {fwhm2 / fwhm1:.4f}"
    assert 3.96 <= (area2 / area1) <= 4.04, f"Expected 4.00x area ratio, got {area2 / area1:.4f}"


def test_fourier_pupil_psf_polychromatic_chromatic_scaling_and_geometries() -> None:
    """Polychromatic PSF stretches radially with wavelength and builds valid HST/JWST/Roman kernels."""
    jwst = replace(PUPIL_SPECS_BY_SPIDER["jwst_6plus2"], wavefront_rms_nm=0.0, seeing_fwhm_arcsec=0.0)
    _, fwhm_blue, _ = compute_fourier_pupil_psf(
        jwst, wavelength_um=1.15, angular_step_arcsec=0.005, grid_size=256, num_sub_lambdas=5
    )
    _, fwhm_red, _ = compute_fourier_pupil_psf(
        jwst, wavelength_um=2.00, angular_step_arcsec=0.005, grid_size=256, num_sub_lambdas=5
    )
    ratio = fwhm_red / max(fwhm_blue, 1e-8)
    expected = 2.00 / 1.15
    assert expected * 0.88 <= ratio <= expected * 1.12

    bands = load_band_specs()
    for bid, spider in [
        ("hst.wfc3.f555w", "4vane_45deg_airy"),
        ("jwst.nircam.f200w", "jwst_6plus2"),
        ("roman.wfi.f129", "6vane_euclid"),
        ("decals.r", "4vane_45deg"),
    ]:
        kern = build_instrument_psf_kernel(bands[bid], 0.05, spider_type=spider)
        assert kern.ndim == 2
        assert np.all(np.isfinite(kern))
        assert np.all(kern >= 0.0)
        assert math.isclose(float(np.sum(kern)), 1.0, rel_tol=1e-4)


def test_forward_model_fourier_psf_never_mutates_mode_a_input_or_detail_metrics() -> None:
    """Passing Mode A through Mode B Fourier-optics forward model leaves Mode A pixels bit-identical."""
    rng = np.random.default_rng(1515)
    yy, xx = np.mgrid[-1.0:1.0:256j, -1.0:1.0:256j]
    r = np.hypot(xx, yy)
    spiral = np.exp(-2.2 * r) * (1.0 + 0.55 * np.cos(2.0 * (np.arctan2(yy, xx) - 2.8 * np.log(r + 0.15))))
    clumps = (rng.lognormal(mean=0.0, sigma=0.7, size=(256, 256)) * np.exp(-3.0 * r)).astype(np.float32)
    mode_a = np.stack(
        [
            (spiral * 1.2 + 0.15 * clumps).astype(np.float32),
            (spiral * 1.0 + 0.25 * clumps).astype(np.float32),
            (spiral * 0.8 + 0.40 * clumps).astype(np.float32),
        ],
        axis=0,
    )
    mode_a_snapshot = mode_a.copy()
    rgb_u8 = np.clip(np.moveaxis(mode_a, 0, -1) * 140.0, 0, 255).astype(np.uint8)
    metrics_before = compute_mode_a_detail_metrics(rgb_u8)

    for survey_id in ("sdss_dr17", "decals_dr10", "hst_archival", "roman_wfi"):
        mode_b = apply_mode_b_forward_model(mode_a, 0.08, survey_id, rng=42)
        assert mode_b.shape[1:] == (256, 256)
        assert np.all(np.isfinite(mode_b))

    np.testing.assert_array_equal(mode_a, mode_a_snapshot)
    rgb_u8_after = np.clip(np.moveaxis(mode_a, 0, -1) * 140.0, 0, 255).astype(np.uint8)
    metrics_after = compute_mode_a_detail_metrics(rgb_u8_after)
    assert metrics_before == metrics_after
