from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.realism_loop.forward_model import SURVEY_PROFILES, apply_mode_b_forward_model
from tools.realism_loop.population_and_3d_consistency import (
    evaluate_population_realism,
    evaluate_viewing_angle_3d_consistency_and_skirt,
)


def test_forward_model_correlated_shot_noise_and_roman_profile() -> None:
    """Verify Iter 13 SDSS shot-gain fix (1150 e-/nMgy), coadd-correlated shot noise, and Roman WFI profile."""
    assert SURVEY_PROFILES["sdss_dr17"].shot_gain_e_per_unit >= 1000.0
    assert "roman_wfi" in SURVEY_PROFILES
    roman = SURVEY_PROFILES["roman_wfi"]
    assert abs(roman.pixel_scale_arcsec - 0.11) < 1e-6
    assert roman.spider_type == "6vane_euclid"

    # Bright uniform disc region on a strongly correlated coadd (DECaLS lag-1 r = 0.553) must have
    # spatially correlated total (shot + sky) noise rather than 1-px white salt-and-pepper speckle!
    mode_a = np.full((3, 256, 256), 12.0, dtype=np.float32)
    mode_a_orig = mode_a.copy()
    degraded = apply_mode_b_forward_model(mode_a, mode_a_pixel_scale_arcsec=0.262, survey_id="decals_dr10", rng=42)
    assert np.array_equal(mode_a, mode_a_orig)
    patch = degraded[1, 48:-48, 48:-48].astype(np.float64)
    patch -= np.mean(patch)
    lag1_x = float(np.corrcoef(patch[:, :-1].ravel(), patch[:, 1:].ravel())[0, 1])
    assert lag1_x > 0.35, f"Expected coadd-correlated shot noise lag-1 r > 0.35, got {lag1_x:.4f}"


def test_population_level_realism_ge_200_galaxies() -> None:
    """Verify §4 population-level realism across >= 200 sampled galaxies."""
    res = evaluate_population_realism(n_galaxies=240, seed=20261210)
    assert res["n_galaxies"] == 240
    assert res["all_passed"], f"Population realism failed: {res['checks']} / {res['missing_diversity_flags']}"


def test_viewing_angle_3d_consistency_and_tng50_skirt_decomposition() -> None:
    """Verify §§ 5 & 6 multi-inclination 3D consistency and TNG50-SKIRT dust-free vs attenuated trends."""
    res = evaluate_viewing_angle_3d_consistency_and_skirt(
        preset="spiral",
        inclinations_deg=(0.0, 30.0, 60.0, 78.0, 88.0),
    )
    assert res["all_passed"], f"3D / TNG50-SKIRT consistency failed: {res['checks']}\n{res['inclination_series']}"
