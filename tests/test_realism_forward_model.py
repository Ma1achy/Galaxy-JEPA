"""Automated verification suite for Phase 3 Mode B Survey Forward Model & Clean PNG Pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import io
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.forward_model import (  # noqa: E402
    SURVEY_PROFILES,
    apply_ccd_saturation_and_bleed,
    apply_mode_b_forward_model,
    build_instrument_psf_kernel,
    encode_clean_rgb_png_bytes,
    generate_correlated_sky_noise,
    inspect_png_chunks,
    load_band_specs,
    survey_cutout_to_clean_png_bytes,
    survey_cutout_to_rgb_u8,
)


def test_all_survey_profile_bands_exist_in_registry() -> None:
    bands = load_band_specs()
    for surv_id, prof in SURVEY_PROFILES.items():
        for bid in prof.band_ids:
            assert bid in bands, f"Survey {surv_id} references missing Band Registry key {bid}"


def test_instrument_psfs_are_normalised_and_carry_spider_spikes() -> None:
    bands = load_band_specs()
    for spider in ("4vane_0deg", "4vane_45deg", "4vane_45deg_airy", "6vane_euclid", "jwst_6plus2", "uv_halo"):
        psf = build_instrument_psf_kernel(
            band_spec=bands["sdss.r"],
            grid_pixel_scale_arcsec=0.198,
            spider_type=spider,
            moffat_beta=3.0,
            spike_energy_frac=0.05 if spider != "uv_halo" else 0.0,
        )
        assert psf.ndim == 2 and psf.shape[0] == psf.shape[1] and psf.shape[0] % 2 == 1
        assert np.all(psf >= 0.0)
        assert float(np.sum(psf)) == pytest.approx(1.0, abs=1e-6)

    # Verify 4-vane 0-deg spider places higher energy along cardinal axes than 45-deg diagonals
    psf_card = build_instrument_psf_kernel(
        band_spec=bands["hst.acs.f814w"],
        grid_pixel_scale_arcsec=0.025,
        spider_type="4vane_0deg",
        spike_energy_frac=0.08,
    )
    c = psf_card.shape[0] // 2
    r_test = min(14, c - 1)
    on_vane = float(psf_card[c, c + r_test])
    off_vane = float(psf_card[c + int(round(r_test * 0.707)), c + int(round(r_test * 0.707))])
    assert on_vane > off_vane * 2.5


def test_mode_b_conserves_flux_and_never_mutates_mode_a() -> None:
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 512), np.linspace(-1.0, 1.0, 512), indexing="ij")
    r2 = xx * xx + yy * yy
    gal = np.exp(-r2 / 0.08).astype(np.float32)
    mode_a = np.stack([gal * 0.08, gal * 0.14, gal * 0.20], axis=0)
    mode_a_orig = mode_a.copy()

    # Zero-noise check via large synthetic signal to verify PSF + downsampling flux conservation
    mode_b = apply_mode_b_forward_model(
        mode_a_chw=mode_a * 100.0,
        mode_a_pixel_scale_arcsec=0.198,
        survey_id="sdss_dr17",
        rng=42,
    )
    # Mode A input must remain bit-exact untouched
    assert np.array_equal(mode_a, mode_a_orig)
    assert mode_b.shape == (3, 256, 256)
    # Total integrated flux (minus tiny sky pedestal) conserved within 1.5% across PSF + 2x resample
    prof = SURVEY_PROFILES["sdss_dr17"]
    for ch in range(3):
        in_flux = float(np.sum(mode_a[ch] * 100.0, dtype=np.float64))
        out_flux = float(np.sum(mode_b[ch].astype(np.float64) - prof.sky_pedestal[ch]))
        assert abs(out_flux - in_flux) / in_flux < 0.015


def test_correlated_sky_noise_matches_target_sigma_and_lag1() -> None:
    rng = np.random.default_rng(12345)
    for target_r in (0.015, 0.387, 0.553):
        noise = generate_correlated_sky_noise(rng, (512, 512), sigma=0.025, target_lag1_r=target_r)
        meas_sig = float(np.std(noise.astype(np.float64)))
        assert meas_sig == pytest.approx(0.025, rel=0.05)
        n64 = noise.astype(np.float64)
        meas_r1 = float(np.sum(n64[:, :-1] * n64[:, 1:]) / np.sum(n64[:, :-1] ** 2))
        if target_r <= 0.03:
            assert abs(meas_r1) < 0.04
        else:
            assert abs(meas_r1 - target_r) < 0.06


def test_ccd_saturation_and_vertical_bleed_trail() -> None:
    img = np.zeros((128, 128), dtype=np.float32)
    img[64, 64] = 280.0  # 7x above full_well=40
    bled = apply_ccd_saturation_and_bleed(img, full_well=40.0, bleed_decay=0.85)
    assert float(np.max(bled)) == pytest.approx(40.0, abs=1e-5)
    # Vertical bleed column (x=64) extended up and down, while horizontal row (y=64, x!=64) stays 0
    assert float(bled[58, 64]) > 5.0
    assert float(bled[70, 64]) > 5.0
    assert float(bled[64, 70]) == 0.0


def test_clean_png_encoder_strips_100_percent_of_metadata_chunks() -> None:
    rng = np.random.default_rng(99)
    fake_cutout = rng.normal(0.001, 0.02, size=(3, 128, 128)).astype(np.float32)
    fake_cutout[:, 56:72, 56:72] += 0.45

    png_bytes = survey_cutout_to_clean_png_bytes(fake_cutout, survey_id="sdss_dr17")
    chunks = inspect_png_chunks(png_bytes)
    assert chunks == ["IHDR", "IDAT", "IEND"]

    # Round-trip decode with PIL matches exact pixel array
    rgb_expected = survey_cutout_to_rgb_u8(fake_cutout, survey_id="sdss_dr17")
    decoded = np.asarray(Image.open(io.BytesIO(png_bytes)))
    assert np.array_equal(decoded, rgb_expected)


@pytest.mark.parametrize("input_scale", [0.03, 0.08])
def test_mode_b_preserves_angular_source_separation(monkeypatch, input_scale: float) -> None:
    from realism_loop import forward_model

    survey_id = "hst_archival"
    profile = SURVEY_PROFILES[survey_id]
    monkeypatch.setitem(
        SURVEY_PROFILES, survey_id,
        replace(profile, sky_pedestal=(0.0,) * len(profile.band_ids), ccd_full_well=None),
    )
    monkeypatch.setattr(
        forward_model, "generate_correlated_sky_noise",
        lambda **kwargs: np.zeros(kwargs["shape"], dtype=np.float32),
    )

    size = 321
    offset = round(2.4 / input_scale)
    source = np.zeros((len(profile.band_ids), size, size), dtype=np.float32)
    source[:, size // 2, [size // 2 - offset, size // 2 + offset]] = [0.4, 0.6]
    observed = apply_mode_b_forward_model(source, input_scale, survey_id)[2]
    angle = (np.arange(profile.cutout_px) + 0.5 - profile.cutout_px / 2) * profile.pixel_scale_arcsec
    projection = observed.sum(axis=0, dtype=np.float64)
    left, right = [np.average(angle[mask], weights=projection[mask]) for mask in (angle < 0, angle > 0)]
    assert right - left == pytest.approx(4.8, abs=0.015)


def test_detector_integration_preserves_shared_pixel_area() -> None:
    from realism_loop.forward_model import _downsample_flux_conserving, _integrate_detector_image

    equal_footprint = np.arange(64, dtype=np.float32).reshape(8, 8)
    expected = equal_footprint.reshape(4, 2, 4, 2).sum(axis=(1, 3))
    np.testing.assert_array_equal(_integrate_detector_image(equal_footprint, 4, 0.025, 0.05), expected)

    fractional_scale = np.arange(36, dtype=np.float32).reshape(6, 6)
    np.testing.assert_array_equal(
        _integrate_detector_image(fractional_scale, 4, 0.1, 0.15),
        _downsample_flux_conserving(fractional_scale, 4),
    )

    source_at_edge = np.zeros((8, 6), dtype=np.float32)
    source_at_edge[3, 5] = 1
    clipped = _integrate_detector_image(source_at_edge, 5, 1, 1)
    assert clipped.sum() == 0.5
    assert clipped[2:, -1].sum() == 0.25

    more_detector_area = _integrate_detector_image(np.ones((3, 3), dtype=np.float32), 5, 1, 1)
    np.testing.assert_array_equal(more_detector_area, np.pad(np.ones((3, 3), dtype=np.float32), 1))


@pytest.mark.parametrize(
    ("shape", "detector_size", "detector_scale"),
    [((4, 4), 4, 1.5), ((6, 4), 6, 1.0), ((3, 3), 9, 1.0), ((4, 5), 4, 1.25)],
)
def test_mode_b_integrates_optical_wings_outside_source_grid(
    monkeypatch, shape: tuple[int, int], detector_size: int, detector_scale: float,
) -> None:
    from scipy.signal import convolve2d

    from realism_loop import forward_model

    survey_id = "hst_archival"
    profile = SURVEY_PROFILES[survey_id]
    monkeypatch.setitem(
        SURVEY_PROFILES, survey_id,
        replace(
            profile, cutout_px=detector_size, pixel_scale_arcsec=detector_scale,
            sky_pedestal=(0.0,) * len(profile.band_ids), ccd_full_well=None,
            nmgy_to_survey_unit=(1.0,) * len(profile.band_ids),
        ),
    )
    monkeypatch.setattr(
        forward_model, "generate_correlated_sky_noise",
        lambda **kwargs: np.zeros(kwargs["shape"], dtype=np.float32),
    )
    # An asymmetric, normalised kernel catches axis swaps and shifts.
    kernel = np.array([[0, 0, 1], [1, 3, 1], [0, 2, 0]], dtype=np.float64) / 8
    monkeypatch.setattr(forward_model, "build_instrument_psf_kernel", lambda **kwargs: kernel)
    source = np.zeros(shape, dtype=np.float32)
    source[0, -1] = 1
    source[-1, 0] = 0.5

    # Independent dense overlap matrices integrate a direct full convolution.
    full = convolve2d(source, kernel, mode="full")
    detector_edges = (np.arange(detector_size + 1) - detector_size / 2) * detector_scale
    weights = []
    for size in full.shape:
        input_edges = np.arange(size + 1) - size / 2
        overlap = np.minimum(detector_edges[1:, None], input_edges[None, 1:]) - np.maximum(
            detector_edges[:-1, None], input_edges[None, :-1],
        )
        weights.append(np.maximum(overlap, 0))
    expected = weights[0] @ full @ weights[1].T
    result = apply_mode_b_forward_model(source[None], 1.0, survey_id)
    np.testing.assert_allclose(result[0], expected, atol=1e-7, rtol=1e-7)
