"""Paired recreation scores (tools/realism_loop/paired.py) and their compare gating in loop.py.

Synthetic arrays only: nothing here reads /Volumes or loads the encoder.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from tools.realism_loop import loop, paired

from test_realism_loop import _score

# --------------------------------------------------------------------------- re-identification


@pytest.mark.unit
def test_planted_recreation_ranks_first_and_a_shuffled_pairing_ranks_at_chance():
    rng = np.random.default_rng(0)
    gallery = rng.normal(size=(2000, 16))
    targets = rng.choice(2000, 40, replace=False)
    renders = gallery[targets] + rng.normal(0, 0.05, (40, 16))
    planted = paired.reid_ranks(renders, gallery, targets)
    assert (planted == 1).all()
    shuffled = paired.reid_ranks(renders, gallery, np.roll(targets, 1))
    s = paired.rank_summary(shuffled, len(gallery))
    assert s["top1"] == 0.0
    assert 0.25 < s["median_percentile"] < 0.75  # chance is 0.5
    assert s["chance"]["median_rank"] == pytest.approx(1000.5)


@pytest.mark.unit
def test_a_tie_with_the_original_does_not_count_against_the_render():
    gallery = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [5.0, 5.0]])
    query = np.array([[0.0, 0.0]])
    assert paired.reid_ranks(query, gallery, [0]).tolist() == [1]
    # Original 1 away, a neighbour equally far, one strictly closer: rank 2.
    assert paired.reid_ranks(np.array([[0.0, 0.0]]), gallery[1:], [0]).tolist() == [1]
    assert paired.reid_ranks(np.array([[0.9, 0.0]]), gallery, [2]).tolist() == [3]


@pytest.mark.unit
def test_rank_summary_reports_chance_and_a_mean_log_rank_interval():
    s = paired.rank_summary(np.array([1, 1, 2, 50, 400]), 1000)
    assert s["top1"] == pytest.approx(0.4) and s["top10"] == pytest.approx(0.6)
    assert s["chance"]["top10"] == pytest.approx(0.01)
    lo, hi = s["mean_log10_rank_ci95"]
    assert lo < s["mean_log10_rank"] < hi
    # Constant ranks: the median interval collapses, which is why compare reads log rank.
    flat = paired.rank_summary(np.full(12, 3), 1000)
    assert flat["median_rank_ci95"] == [3.0, 3.0]


# --------------------------------------------------------------------------- noise model


def _galaxy(size=128, amp=5.0, r_e=8.0, angle=0.0):
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    xr = xx * np.cos(angle) + yy * np.sin(angle)
    yr = -xx * np.sin(angle) + yy * np.cos(angle)
    disc = amp * np.exp(-1.678 * np.hypot(xr, 2 * yr) / r_e)
    return disc[None] * np.array([0.6, 1.0, 1.2])[:, None, None]


SKY = np.array([0.016, 0.026, 0.044])


def _observe(truth, rng):
    var = SKY[:, None, None] ** 2 + np.maximum(truth, 0) / paired.GAIN
    return truth + rng.standard_normal(truth.shape) * np.sqrt(var)


@pytest.mark.unit
def test_sky_sigma_is_the_corner_mad():
    rng = np.random.default_rng(1)
    obs = _observe(_galaxy(), rng)
    _, sigma = paired.sky_and_sigma(obs)
    assert sigma == pytest.approx(SKY, rel=0.1)


@pytest.mark.unit
def test_denoised_copies_carry_one_draw_and_raw_copies_two():
    rng = np.random.default_rng(2)
    truth = np.zeros((3, 128, 128))  # flat sky, so smoothing loses no structure
    obs = _observe(truth, rng)
    den = paired.noise_copies(obs, 4, rng, smooth_px=2.0)
    raw = paired.noise_copies(obs, 4, rng, smooth_px=None)
    assert (den - truth).std(axis=(0, 2, 3)) == pytest.approx(SKY, rel=0.15)
    assert (raw - truth).std(axis=(0, 2, 3)) == pytest.approx(np.sqrt(2) * SKY, rel=0.1)


@pytest.mark.unit
def test_floor_distances_split_real_to_copy_and_copy_to_copy():
    real = np.zeros(4)
    copies = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    f = paired.floor_distances(real, copies)
    assert f["real_to_copy_median"] == pytest.approx(1.0)
    assert f["copy_to_copy_median"] == pytest.approx(np.sqrt(2))


@pytest.mark.unit
def test_paired_scores_use_the_two_draw_floor_and_report_both_diagnostics(monkeypatch):
    from realism_loop import judge as c4

    monkeypatch.setattr(loop, "bank_for", lambda cell: Path("spiral.npz"))
    monkeypatch.setattr(c4, "load_bank", lambda *args: (np.array([[20.0]]), np.array([3]), None))
    monkeypatch.setattr(c4, "holdout_ids", set)
    monkeypatch.setattr(loop, "vote_scores", lambda *args: {})
    stamp = _observe(_galaxy(), np.random.default_rng(0))
    k = paired.K_COPIES
    s = loop.paired_scores(
        None,
        {"readbacks": [{"id": "1", "uid": "dev_1", "catalogue": {"petroRad_r": 4.0}}]},
        {"1": stamp},
        {"dev_1": stamp, "dev_2": stamp},
        {"copies_denoised": [stamp] * k},
        {
            "render": np.array([[6.0]]),
            "real": np.array([[0.0], [12.0]]),
            "copies_raw": np.tile([[2.0], [-2.0]], (k // 2, 1)),
            "copies_denoised": np.tile([[4.0], [-4.0]], (k // 2, 1)),
            "orient": np.full((len(paired.ORIENTATIONS), 1), 2.0),
            "cache": np.array([[8.0]]),
        },
        ["1"],
    )
    assert s["distance_ratio"] == {
        "median": 3.0,
        "ci95": [3.0, 3.0],
        "median_denoised": 1.5,
        "median_copy_to_copy": 0.75,
        "median_population": 6.0,
        "floor_variant": "two-draw",
    }
    assert s["per_render"]["1"]["ratio"] == 3.0
    assert s["per_render"]["1"]["orientation_ratio"] == [1.0, 1.0, 1.0]
    assert s["domain_check"]["median_bench_vs_cache_ratio"] == 4.0


@pytest.mark.unit
def test_orientations_are_rot90_rot180_and_a_mirror():
    x = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3)
    r90, r180, flip = paired.orientations(x)
    assert np.array_equal(r180, x[:, ::-1, ::-1]) and np.array_equal(flip, x[:, :, ::-1])
    assert np.array_equal(np.rot90(r90, -1, axes=(1, 2)), x)


# --------------------------------------------------------------------------- pixels


@pytest.mark.unit
def test_two_noise_draws_of_one_galaxy_have_unit_chi2_and_a_flat_azimuthal_profile():
    rng = np.random.default_rng(3)
    truth = _galaxy()
    a, b = _observe(truth, rng), _observe(truth, rng)
    assert paired.reduced_chi2(a, b) == pytest.approx([1, 1, 1], abs=0.15)
    az = paired.azimuthal_residual(a, b, 40)
    assert max(az["rms_sigma"]) < 2.0
    # A galaxy twice as bright is far outside the noise.
    brighter = _observe(2 * truth, rng)
    assert paired.azimuthal_residual(brighter, b, 40)["rms_sigma"][1] > 10


@pytest.mark.unit
def test_azimuthal_profile_ignores_position_angle_but_chi2_does_not():
    rng = np.random.default_rng(4)
    a = _observe(_galaxy(amp=20.0, angle=0.0), rng)
    turned = _observe(_galaxy(amp=20.0, angle=np.pi / 2), rng)
    assert paired.azimuthal_residual(turned, a, 40)["rms_sigma"][1] < 3.0
    assert paired.reduced_chi2(turned, a)[1] > 5.0


# --------------------------------------------------------------------------- GZ2 vote probes


@pytest.mark.unit
def test_vote_probe_recovers_a_linear_direction_and_drops_unvoted_rows():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(600, 12))
    frac = np.clip(0.5 + 0.15 * x[:, 0] - 0.1 * x[:, 3], 0, 1)
    n = rng.integers(10, 60, 600).astype(float)
    frac_obs = frac.copy()
    frac_obs[:50] = np.nan  # a question the tree never reached
    n[50:80] = 0
    probe = paired.fit_vote_probe(x, frac_obs, n)
    assert probe["n_fit"] == 520 and probe["cv_r2"] > 0.9
    pred = paired.ridge_predict(probe["params"], x)
    assert np.abs(pred - frac).mean() < 0.02 and pred.min() >= 0 and pred.max() <= 1


@pytest.mark.unit
def test_vote_agreement_uses_the_vote_counts():
    frac = np.array([0.5, 0.5, 0.9, np.nan])
    n = np.array([10, 400, 40, 30])
    exact = paired.vote_agreement(frac, frac, n)
    assert exact["n"] == 3 and exact["weighted_mae"] == 0 and exact["within_beta95"] == 1
    off = paired.vote_agreement(np.array([0.65, 0.65, 0.9, 0.1]), frac, n)
    # 0.15 off is inside the 10-vote posterior and outside the 400-vote one.
    assert off["within_beta95"] == pytest.approx(2 / 3)
    assert off["weighted_mae"] == pytest.approx(0.15 * 410 / 450)


def _metadata(path, rows):
    header = ["object_id"]
    for task, answer in paired.VOTE_QUESTIONS.values():
        header += [f"{task}_{answer}_count", f"{task}_{answer}_fraction", f"{task}_zz_other_count"]
    header = list(dict.fromkeys(header))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, header)
        w.writeheader()
        for oid, f, n in rows:
            row = {h: 0 for h in header}
            row["object_id"] = oid
            for task, answer in paired.VOTE_QUESTIONS.values():
                # Each task's counts sum to n whichever of its answers the fixture names.
                row[f"{task}_{answer}_count"] = 0
                row[f"{task}_zz_other_count"] = n
                row[f"{task}_{answer}_fraction"] = f if n else ""
            w.writerow(row)


@pytest.mark.unit
def test_vote_loader_keeps_only_requested_ids_and_caches(tmp_path):
    src, cache = tmp_path / "metadata.csv", tmp_path / "votes.json"
    _metadata(src, [("1", 0.8, 40), ("2", 0.2, 30), ("999", 0.5, 50), ("3", 0.0, 0)])
    votes = paired.gz2_votes(["1", "2", "3", "4"], cache, src)  # "4": a pretraining stamp
    assert votes["1"]["smooth"] == [0.8, 40.0] and votes["2"]["bar"] == [0.2, 30.0]
    assert votes["3"]["smooth"] == [None, 0.0] and votes["4"] is None
    stored = json.loads(cache.read_text())["rows"]
    assert set(stored) == {"1", "2", "3", "4"}  # 999 streamed past and was never kept
    src.unlink()  # served from the cache, absences included
    assert paired.gz2_votes(["1", "4"], cache, src)["4"] is None


# --------------------------------------------------------------------------- compare gating


LEGACY_FLOOR = "denoised (PSF-scale Gaussian) + one draw; real-to-copy median"


def _paired(log_rank=2.0, ratio=3.0, gallery="spiral.npz", floor="two-draw"):
    return {
        "gallery_bank": gallery,
        "reid": {
            "mean_log10_rank": log_rank,
            "mean_log10_rank_ci95": [log_rank - 0.2, log_rank + 0.2],
        },
        "distance_ratio": {
            "median": ratio,
            "ci95": [ratio - 0.3, ratio + 0.3],
            "floor_variant": floor,
        },
        "pixels": {"azimuthal_rms_r_median": 10.0, "azimuthal_rms_r_ci95": [8.0, 12.0]},
        "votes": {"render_mean_weighted_mae": 0.2, "render_mean_weighted_mae_ci95": [0.15, 0.25]},
    }


@pytest.mark.unit
@pytest.mark.parametrize("floor", ["two-draw", LEGACY_FLOOR])
def test_paired_metrics_carry_a_keep_when_both_scores_use_the_same_floor(floor):
    result = loop.compare_scores(
        _score(paired=_paired(2.0, floor=floor)), _score(paired=_paired(1.0, floor=floor))
    )
    assert result["verdict"] == "KEEP"
    assert result["metrics"]["paired.reid_log_rank"]["state"] == "improved"
    assert set(loop.PAIRED_PRIMARY) <= set(result["primary"])


@pytest.mark.unit
def test_an_old_score_without_paired_is_compared_on_the_rest_with_a_note():
    result = loop.compare_scores(_score(sw=4.0), _score(sw=3.2, paired=_paired()))
    assert result["verdict"] == "KEEP"
    assert not any(p.startswith("paired.") for p in result["primary"])
    assert "paired.reid_log_rank" not in result["metrics"]
    assert "paired metrics skipped, no paired section in baseline" in result["reasons"][-1]


@pytest.mark.unit
def test_paired_against_different_galleries_is_refused():
    with pytest.raises(ValueError, match="galleries"):
        loop.compare_scores(_score(paired=_paired()), _score(paired=_paired(gallery="x.npz")))


@pytest.mark.unit
def test_distance_ratio_with_different_floors_is_refused_even_when_secondary():
    with pytest.raises(ValueError, match=r"paired\.distance_ratio.*baseline: denoised.*two-draw"):
        loop.compare_scores(
            _score(paired=_paired(floor=LEGACY_FLOOR)),
            _score(paired=_paired()),
            primary=["c4.sliced_wasserstein"],
        )


@pytest.mark.unit
def test_distance_ratio_without_a_floor_label_is_refused():
    unlabelled = _paired()
    del unlabelled["distance_ratio"]["floor_variant"]
    with pytest.raises(ValueError, match=r"paired\.distance_ratio.*baseline: unlabelled"):
        loop.compare_scores(_score(paired=unlabelled), _score(paired=_paired()))


# --------------------------------------------------------------------------- recipes


@pytest.mark.unit
def test_new_recipes_map_to_existing_presets_without_flattening_them():
    expected = {
        "barred_spiral": "barred",
        "flocculent": "flocculent",
        "elliptical": "elliptical",
        "edge_on": "edge_on",
        "irregular": "dwarf_irr",
    }
    for morphology, preset in expected.items():
        recipe = loop.RECIPES[morphology]
        assert recipe["preset"] == preset and recipe["params"] == {"nFgStars": 0}
