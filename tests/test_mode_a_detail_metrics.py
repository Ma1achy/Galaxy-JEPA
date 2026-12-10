"""Unit & integration tests for Mode A sharpness/detail metrics and forward-model non-mutation."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.forward_model import survey_cutout_to_rgb_u8
from tools.realism_loop.mode_a_detail_metrics import (
    compare_mode_a_detail_against_baseline,
    compute_microscale_and_repetition_metrics,
    compute_mode_a_detail_metrics,
    verify_forward_model_does_not_mutate_mode_a,
)


def _make_synthetic_high_detail_galaxy(h: int = 512, w: int = 512, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 3-band sharp Mode A galaxy with resolved stars, HII knots, and dark dust filaments."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = 0.5 * w, 0.5 * h
    dx = (xx - cx) / (0.32 * w)
    dy = (yy - cy) / (0.20 * h)
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    disc = 2.5 * np.exp(-1.4 * r)
    arms = np.maximum(np.cos(2.0 * (theta - 2.6 * np.log(r + 0.18))), 0.0) ** 3
    bulge = 8.0 * np.exp(-4.8 * (r ** 0.65))

    lin = np.zeros((3, h, w), dtype=np.float32)
    lin[0] = bulge * 1.35 + disc * 0.95 + arms * 0.55
    lin[1] = bulge * 1.00 + disc * 0.85 + arms * 0.90
    lin[2] = bulge * 0.55 + disc * 0.70 + arms * 1.55

    # Crisp 1-2 px OB clusters & resolved stars
    for _ in range(180):
        ang = rng.uniform(0, 2 * np.pi)
        rad = rng.uniform(0.08, 0.88)
        px = int(cx + rad * 0.30 * w * np.cos(ang))
        py = int(cy + rad * 0.19 * h * np.sin(ang))
        if 4 <= px < w - 4 and 4 <= py < h - 4:
            amp = float(rng.uniform(3.0, 14.0))
            for dy_s in range(-2, 3):
                for dx_s in range(-2, 3):
                    g = np.exp(-0.5 * (dx_s * dx_s + dy_s * dy_s) / 0.65)
                    lin[0, py + dy_s, px + dx_s] += amp * 0.65 * g
                    lin[1, py + dy_s, px + dx_s] += amp * 0.90 * g
                    lin[2, py + dy_s, px + dx_s] += amp * 1.45 * g

    # Sharp dark dust lane filaments
    dust_ridge = np.exp(-((np.sin(2.0 * (theta - 2.6 * np.log(r + 0.18)) + 0.25)) ** 2) / 0.008) * np.exp(-0.8 * r)
    lin[0] *= np.exp(-0.65 * dust_ridge)
    lin[1] *= np.exp(-1.05 * dust_ridge)
    lin[2] *= np.exp(-1.55 * dust_ridge)

    srgb_u8 = survey_cutout_to_rgb_u8(lin, survey_id="hst_f814w_f555w_f438w")
    return lin, srgb_u8


def test_mode_a_detail_metrics_detect_blur_and_clump_loss() -> None:
    _, sharp_u8 = _make_synthetic_high_detail_galaxy()
    blurred_f = np.stack([gaussian_filter(sharp_u8[:, :, c].astype(np.float32), sigma=2.2) for c in range(3)], axis=2)
    blurred_u8 = np.clip(np.round(blurred_f), 0, 255).astype(np.uint8)

    m_sharp = compute_mode_a_detail_metrics(sharp_u8)
    m_blur = compute_mode_a_detail_metrics(blurred_u8)

    assert m_sharp.hf_power_ratio_f0125 > m_blur.hf_power_ratio_f0125 * 3.0
    assert m_sharp.gradient_energy > m_blur.gradient_energy * 2.0
    assert m_sharp.laplacian_variance > m_blur.laplacian_variance * 4.0
    assert m_sharp.resolved_features_per_mpix > m_blur.resolved_features_per_mpix * 2.0

    base = {
        ck: {
            "hf_power_ratio_f0125": m_sharp.hf_power_ratio_f0125,
            "gradient_energy": m_sharp.gradient_energy,
            "laplacian_variance": m_sharp.laplacian_variance,
            "resolved_features_per_mpix": m_sharp.resolved_features_per_mpix,
        }
        for ck in ("S2", "S3", "S4", "S5")
    }
    cand_blur = {
        ck: {
            "hf_power_ratio_f0125": m_blur.hf_power_ratio_f0125,
            "gradient_energy": m_blur.gradient_energy,
            "laplacian_variance": m_blur.laplacian_variance,
            "resolved_features_per_mpix": m_blur.resolved_features_per_mpix,
        }
        for ck in ("S2", "S3", "S4", "S5")
    }
    verdict_blur = compare_mode_a_detail_against_baseline(cand_blur, base)
    assert verdict_blur["all_passed"] is False
    assert len(verdict_blur["regressions"]) == 16

    verdict_same = compare_mode_a_detail_against_baseline(base, base)
    assert verdict_same["all_passed"] is True


def test_forward_model_never_modifies_mode_a_pixels_or_detail_metrics() -> None:
    lin_chw, srgb_u8 = _make_synthetic_high_detail_galaxy(h=384, w=384, seed=99)
    for survey_id in ("sdss_dr17", "decals_dr10", "galex_gr6_7"):
        res = verify_forward_model_does_not_mutate_mode_a(
            mode_a_linear_chw=lin_chw,
            mode_a_srgb_u8=srgb_u8,
            mode_a_pixel_scale_arcsec=0.08,
            survey_id=survey_id,
        )
        assert res["mode_a_linear_sha256_preserved"] is True
        assert res["mode_a_srgb_sha256_preserved"] is True
        assert res["mode_a_detail_metrics_unchanged"] is True


def test_microscale_and_repetition_metrics_flag_tiling_stripes_and_round_blobs() -> None:
    """Verify repetition detector & stripe coherence catch periodic tiling and parallel stripes."""
    _, natural_u8 = _make_synthetic_high_detail_galaxy(h=384, w=384, seed=17)
    m_nat = compute_microscale_and_repetition_metrics(natural_u8)

    # Periodic 32x32 tiled duplicate pattern + parallel horizontal stripes must spike autocorr & stripe coherence!
    yy, xx = np.mgrid[0:384, 0:384].astype(np.float32)
    tile = 0.5 + 0.4 * np.sin(2 * np.pi * xx / 24.0) * np.sin(2 * np.pi * yy / 24.0)
    stripes = 0.5 + 0.45 * np.sin(2 * np.pi * yy / 14.0)
    tiled_rgb = np.stack([tile, tile * 0.8, tile * 0.6], axis=2)
    striped_rgb = np.stack([stripes, stripes * 0.85, stripes * 0.7], axis=2)

    m_tiled = compute_microscale_and_repetition_metrics(tiled_rgb)
    m_striped = compute_microscale_and_repetition_metrics(striped_rgb)

    assert m_tiled["max_off_origin_autocorr"] > m_nat["max_off_origin_autocorr"] + 0.35
    assert m_striped["dust_stripe_coherence"] > 0.80
    assert m_nat["structure_function_slope_zeta2"] > 0.05
