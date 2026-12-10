"""Unit and invariance tests for the CPU-only Phase 4 Quantitative Metric Suite."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.quantitative_metrics import (  # noqa: E402
    OfficialZoobotEvaluator,
    compare_1d_distributions,
    compute_bright_star_metrics,
    compute_colour_metrics,
    compute_frechet_and_mmd,
    compute_image_and_noise_metrics,
    compute_mode_a_consistency_and_detail,
    compute_statmorph_metrics,
    train_and_eval_real_vs_fake_cnn,
)


def _synthetic_sersic_cutout(n_idx: float, asym_clump: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-4.0, 4.0, 128), np.linspace(-4.0, 4.0, 128), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy + 1e-4)
    bn = 2.0 * n_idx - 0.324
    prof = np.exp(-bn * (np.power(r / 0.85, 1.0 / n_idx) - 1.0))
    if asym_clump > 0.0:
        # Asymmetric arm ridge + compact H II knots (sub-boxcar scale -> high S and high A)
        clump = asym_clump * (
            0.55 * np.exp(-((xx - 0.85) ** 2 + (yy - 0.55) ** 2) / 0.16)
            + 1.6 * np.exp(-((xx - 0.85) ** 2 + (yy - 0.55) ** 2) / 0.012)
            + 1.5 * np.exp(-((xx - 0.65) ** 2 + (yy - 0.78) ** 2) / 0.012)
            + 1.4 * np.exp(-((xx - 1.05) ** 2 + (yy - 0.32) ** 2) / 0.012)
        )
        prof = prof + clump
    noise = rng.normal(0.0, 0.004, size=(3, 128, 128))
    return (np.stack([prof * 0.45, prof * 0.85, prof * 1.15], axis=0) + noise).astype(np.float32)


def test_statmorph_discriminates_concentrated_elliptical_vs_clumpy_asymmetric_disc() -> None:
    ellip = _synthetic_sersic_cutout(n_idx=4.0, asym_clump=0.0, seed=1)
    disc_clumpy = _synthetic_sersic_cutout(n_idx=1.0, asym_clump=1.8, seed=2)

    m_e = compute_statmorph_metrics(ellip)
    m_d = compute_statmorph_metrics(disc_clumpy)

    assert m_e["concentration_c"] > m_d["concentration_c"]
    assert m_e["sersic_n"] > m_d["sersic_n"] + 1.0
    assert m_d["asymmetry_a"] > m_e["asymmetry_a"] + 0.08
    assert m_d["smoothness_s"] > m_e["smoothness_s"] + 0.01


def test_colour_gradient_and_bright_star_metrics() -> None:
    yy, xx = np.meshgrid(np.linspace(-2.0, 2.0, 128), np.linspace(-2.0, 2.0, 128), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    # Redder core (low g/r), bluer outskirts (high g/r) => negative d(g-r)/d(log R)
    r_band = np.exp(-r / 0.6)
    g_band = r_band * (0.45 + 0.55 * np.clip(r / 1.5, 0.0, 1.0))
    i_band = r_band * 1.25
    chw = np.stack([g_band, r_band, i_band], axis=0).astype(np.float32)
    cm = compute_colour_metrics(chw, r50_px=22.0)
    assert cm["color_grad_01"] < -0.15

    # Star with vertical bleed column + 4-vane spikes
    star = np.random.default_rng(3).normal(0.0, 0.002, size=(3, 128, 128)).astype(np.float32)
    star[:, 64, 40:89] += 0.15
    star[:, 28:101, 64] += 0.65  # stronger vertical bleed
    star[:, 62:67, 62:67] += 4.0
    bm = compute_bright_star_metrics(star)
    assert bm["spike_len_px"] >= 18.0
    assert bm["bleed_asym_ratio"] > 1.5


def test_mode_a_downsampling_conservation_and_identical_distribution_pass() -> None:
    gal = np.maximum(_synthetic_sersic_cutout(n_idx=1.5, seed=11), 0.0)
    ma = compute_mode_a_consistency_and_detail(gal)
    assert ma["conservation_passed"] is True
    assert ma["downsample_4x_flux_drift"] < 1e-5

    rng = np.random.default_rng(7)
    a = rng.normal(0.5, 0.1, size=60)
    b = rng.normal(0.51, 0.1, size=60)
    comp = compare_1d_distributions(a, b)
    assert comp["passed"] is True


def test_real_vs_fake_cnn_near_50_on_identical_and_near_100_on_obvious() -> None:
    rng = np.random.default_rng(55)
    same_a = [rng.integers(20, 180, size=(64, 64, 3), dtype=np.uint8) for _ in range(24)]
    same_b = [rng.integers(20, 180, size=(64, 64, 3), dtype=np.uint8) for _ in range(24)]
    eval_a = [rng.integers(20, 180, size=(64, 64, 3), dtype=np.uint8) for _ in range(24)]
    eval_b = [rng.integers(20, 180, size=(64, 64, 3), dtype=np.uint8) for _ in range(24)]
    res_same = train_and_eval_real_vs_fake_cnn(same_a, same_b, eval_a, eval_b, epochs=10)
    assert 0.30 <= res_same["accuracy"] <= 0.72

    obvious_fake_tr = [np.full((64, 64, 3), 240, dtype=np.uint8) for _ in range(24)]
    obvious_fake_ev = [np.full((64, 64, 3), 240, dtype=np.uint8) for _ in range(24)]
    res_diff = train_and_eval_real_vs_fake_cnn(same_a, obvious_fake_tr, eval_a, obvious_fake_ev, epochs=12)
    assert res_diff["accuracy"] >= 0.90


def test_official_zoobot_astronomy_encoder_and_disjoint_gz2_vote_head() -> None:
    zb = OfficialZoobotEvaluator()
    rng = np.random.default_rng(101)
    imgs_a = [rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8) for _ in range(8)]
    imgs_b = [rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8) for _ in range(8)]
    ea = zb.embed_rgb_batch(imgs_a)
    eb = zb.embed_rgb_batch(imgs_b)
    assert ea.shape == (8, 512)
    dist = compute_frechet_and_mmd(ea, eb)
    assert np.isfinite(dist["zoobot_fid"]) and dist["zoobot_fid"] >= 0.0
    votes = zb.predict_votes(ea)
    assert "f_spir" in votes and "f_smooth" in votes and "f_merg" in votes
    assert votes["f_spir"].shape == (8,)
    assert np.all((votes["f_spir"] >= 0.0) & (votes["f_spir"] <= 1.0))
