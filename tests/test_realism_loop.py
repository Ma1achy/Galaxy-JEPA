"""The optimisation loop driver: job specs, readback units, the GPU lock, keep/drop verdicts and
reference QA, on synthetic data only (no GPU, no network, no bench files)."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time

import numpy as np
import pytest
from tools.realism_loop import loop
from tools.realism_loop.reference_qa import drop_glitched, single_band_glitch

ROW = {
    "specz": 0.03,
    "modelMag_r": 15.0,
    "petroRad_r": 12.0,
    "psfWidth_r": 1.3,
    "expAB_r": 0.5,
    "deVAB_r": 0.6,
}
CAMERA = {"mode": "orbit", "inclDeg": 22.0, "azDeg": 18.0, "paDeg": 0.0, "baseScale256": 75.9}


def _job(**overrides):
    return loop.build_job(
        "1237650000000000001",
        ROW,
        CAMERA,
        loop.RECIPES["spiral"],
        loop.BENCH_DIR / "x.f32",
        overrides,
    )


# --------------------------------------------------------------------------- job specs


@pytest.mark.unit
def test_field_content_is_on_by_default():
    job = _job()
    assert job["obs"]["enableDeepField"] is True
    assert job["obs"]["enableMilkyWayStars"] is False  # owner: no Milky Way stars; the camera is a spaceship
    assert job["obs"]["deepFieldDensity"] > 0
    assert job["params"]["nFgStars"] == 0  # test-hook stars, not a survey field


@pytest.mark.unit
def test_job_is_conditioned_on_the_catalogue_row():
    job = _job()
    assert job["bandIds"] == ["sdss.g", "sdss.r", "sdss.i"]
    assert job["linearWidth"] == job["linearHeight"] == loop.RENDER_PX == job["camera"]["width"]
    assert job["camera"]["baseScale256"] == pytest.approx(12.0 / 0.396 / 3.5)
    assert job["camera"]["inclDeg"] == pytest.approx(loop.inclination_deg(0.5))
    assert job["obs"]["redshiftZ"] == 0.03
    assert 125 < job["obs"]["distanceMpc"] < 140  # Planck18 D_L at z=0.03
    assert job["camera"]["paDeg"] == 0.0  # untouched fields come from the checkpoint camera
    assert _job()["params"]["seed"] == job["params"]["seed"]  # seeded by the target id


@pytest.mark.unit
def test_inclination_from_axis_ratio():
    assert loop.inclination_deg(1.0) == pytest.approx(0.0)
    assert loop.inclination_deg(0.18) == pytest.approx(90.0)
    assert loop.inclination_deg(0.05) == pytest.approx(90.0)  # thinner than q0 clips edge-on
    assert 55 < loop.inclination_deg(0.5) < 65


@pytest.mark.unit
def test_overrides_merge_and_unknown_keys_fail():
    job = _job(obs={"enableDeepField": False}, params={"arms": 4}, base_scale_factor=2.0)
    assert job["obs"]["enableDeepField"] is False
    assert job["obs"]["enableMilkyWayStars"] is False  # a patch, not a replacement
    assert job["params"]["arms"] == 4 and job["params"]["bar"] == 0.0
    assert job["camera"]["baseScale256"] == pytest.approx(2 * 12.0 / 0.396 / 3.5)
    with pytest.raises(KeyError, match="Unknown override"):
        _job(obsv={"x": 1})


@pytest.mark.unit
def test_missing_catalogue_field_fails_loudly():
    with pytest.raises(ValueError, match="expAB_r"):
        loop.build_job(
            "1", {**ROW, "expAB_r": None}, CAMERA, loop.RECIPES["spiral"], loop.BENCH_DIR / "x.f32"
        )


@pytest.mark.unit
def test_calibration_uses_the_aperture_not_the_field_and_records_units(tmp_path):
    n = loop.RENDER_PX
    frame = np.zeros((3, n, n), np.float32)
    frame[:, n // 2, n // 2] = [1.0, 2.0, 3.0]  # the galaxy
    frame[:, 5, 5] = 50.0  # a bright field star far outside 2 petroRad
    out, cal = loop.calibrate(frame, ROW)
    target = 10 ** ((22.5 - ROW["modelMag_r"]) / 2.5)
    assert out[1, n // 2, n // 2] == pytest.approx(target, rel=1e-5)
    assert cal["native_r_outside_aperture"] == pytest.approx(50.0)
    rec = loop.readback_record("1", ROW, tmp_path / "1.f32", tmp_path / "1.npy", cal)
    assert rec["readback_pixel_scale_arcsec"] == pytest.approx(0.099)
    assert rec["mode_b_pixel_scale_arcsec"] == 0.396
    assert rec["readback_flux_unit"] == rec["mode_b_flux_unit"] == "nMgy/px"
    assert "modelMag_r" in rec["readback_flux_rule"] and rec["amplitude"] == cal["amplitude"]


@pytest.mark.unit
def test_calibration_refuses_an_empty_aperture():
    with pytest.raises(ValueError, match="no r light"):
        loop.calibrate(np.zeros((3, loop.RENDER_PX, loop.RENDER_PX), np.float32), ROW)


@pytest.mark.unit
def test_target_selection_is_seeded_and_bounded():
    reals = {f"sdss_spirals_{i}": None for i in range(10)}
    a = loop.select_targets(reals, 4, 0, "cell")
    assert a == loop.select_targets(reals, 4, 0, "cell") and len(set(a)) == 4
    assert a != loop.select_targets(reals, 4, 1, "cell")
    with pytest.raises(ValueError, match="fewer than"):
        loop.select_targets(reals, 11, 0, "cell")


# --------------------------------------------------------------------------- GPU lock


@pytest.mark.unit
def test_lock_is_exclusive_and_released(tmp_path):
    path = tmp_path / ".gpu.lock"
    with loop.GpuLock(path, heartbeat=0.05):
        assert path.is_dir()
        with pytest.raises(TimeoutError):
            loop.GpuLock(
                path, timeout=0.2, max_backoff=0.05, sleep=lambda s: time.sleep(0.01)
            ).acquire()
    assert not path.exists()


@pytest.mark.unit
def test_lock_released_when_the_body_raises(tmp_path):
    path = tmp_path / ".gpu.lock"
    with pytest.raises(RuntimeError), loop.GpuLock(path):
        raise RuntimeError("render failed")
    assert not path.exists()


@pytest.mark.unit
def test_waiter_gets_the_lock_after_release(tmp_path):
    path = tmp_path / ".gpu.lock"
    holder = loop.GpuLock(path)
    holder.acquire()
    threading.Timer(0.1, holder.release).start()
    waiter = loop.GpuLock(path, timeout=5, max_backoff=0.05, sleep=lambda s: time.sleep(0.02))
    waiter.acquire()
    assert waiter.waited > 0.05
    waiter.release()


@pytest.mark.unit
def test_stale_lock_is_broken_but_a_fresh_one_is_not(tmp_path):
    path = tmp_path / ".gpu.lock"
    path.mkdir()
    old = time.time() - 31 * 60
    os.utime(path, (old, old))
    lock = loop.GpuLock(path, timeout=1)
    lock.acquire()  # 31 min untouched: a dead holder
    assert path.is_dir()
    lock.release()
    path.mkdir()  # touched now: a live holder
    with pytest.raises(TimeoutError):
        loop.GpuLock(path, timeout=0.1, sleep=lambda s: time.sleep(0.01)).acquire()
    assert path.is_dir()


@pytest.mark.unit
def test_another_agents_lock_with_an_owner_file_is_respected_then_broken_when_stale(tmp_path):
    path = tmp_path / ".gpu.lock"
    path.mkdir()
    (path / "owner.json").write_text('{"owner": "golden capture", "pid": 1}')
    waiter = loop.GpuLock(path, timeout=0.1, sleep=lambda s: time.sleep(0.01))
    assert waiter._holder() == "held by golden capture"
    with pytest.raises(TimeoutError):
        waiter.acquire()
    old = time.time() - 31 * 60
    os.utime(path, (old, old))
    with loop.GpuLock(path, timeout=1, owner="loop") as lock:
        assert json.loads((path / "owner.json").read_text())["token"] == lock.token
    assert not path.exists()


@pytest.mark.unit
def test_release_leaves_a_lock_that_someone_else_retook(tmp_path):
    path = tmp_path / ".gpu.lock"
    mine = loop.GpuLock(path, owner="me")
    mine.acquire()
    assert json.loads((path / "owner.json").read_text())["token"] == mine.token
    (path / "owner.json").write_text('{"token": "theirs", "owner": "golden capture"}')
    mine.release()
    assert path.is_dir()  # broken and retaken while we were away: not ours to remove


@pytest.mark.unit
def test_heartbeat_keeps_a_long_hold_fresh(tmp_path):
    path = tmp_path / ".gpu.lock"
    with loop.GpuLock(path, heartbeat=0.02):
        old = time.time() - 3600
        os.utime(path, (old, old))
        time.sleep(0.1)
        assert time.time() - path.stat().st_mtime < 5


# --------------------------------------------------------------------------- compare


def _score(sw=4.0, r50=3.0, gr=0.5, sersic=1.5, conc=2.8, **over):
    def c4(score):
        return {"score": score, "floor": 2.0, "floor_ci95": [1.5, 2.5]}  # noise 0.5

    def morph(render, real=0.0, floor=0.2):
        return {
            "render_median": render,
            "real_median": real,
            "delta": render - real,
            "floor_abs95": floor,
        }

    s = {
        "cell": "S2-spiral-isolated-sdss",
        "seed": 0,
        "targets": ["a", "b"],
        "c4": {
            "bank": "spiral.npz",
            "render": {"sliced_wasserstein": c4(sw), "energy_distance": c4(sw)},
            "matched_reals": {"sliced_wasserstein": c4(3.0), "energy_distance": c4(3.0)},
        },
        "morphology": {
            "r50_arcsec": morph(r50),
            "g_r": morph(gr),
            "sersic_n": morph(sersic),
            "concentration": morph(conc),
        },
    }
    s.update(over)
    return s


@pytest.mark.unit
def test_improvement_beyond_noise_is_kept():
    result = loop.compare_scores(_score(sw=4.0), _score(sw=3.2))  # 0.8 closer, noise 0.5
    assert result["verdict"] == "KEEP"
    assert result["metrics"]["c4.sliced_wasserstein"]["state"] == "improved"


@pytest.mark.unit
def test_improvement_within_noise_is_dropped():
    result = loop.compare_scores(_score(sw=4.0), _score(sw=3.7))  # 0.3 closer, noise 0.5
    assert result["verdict"] == "DROP"
    assert "no primary metric improved" in result["reasons"][0]


@pytest.mark.unit
def test_any_regression_beyond_tolerance_drops_even_with_a_gain():
    result = loop.compare_scores(_score(sw=4.0, gr=0.1), _score(sw=3.0, gr=0.5))
    assert result["verdict"] == "DROP"
    assert result["metrics"]["morph.g_r"]["state"] == "regressed"
    assert any("g_r" in r for r in result["reasons"])
    # A looser tolerance lets the same regression through.
    assert (
        loop.compare_scores(_score(sw=4.0, gr=0.1), _score(sw=3.0, gr=0.5), tolerance=3.0)[
            "verdict"
        ]
        == "KEEP"
    )


@pytest.mark.unit
def test_overshooting_the_reals_counts_as_distance_not_progress():
    # matched reals sit 1.0 above their floor; 1.6 above -> 1.0 below is further away.
    result = loop.compare_scores(_score(sw=3.6), _score(sw=1.0))
    assert result["metrics"]["c4.sliced_wasserstein"]["state"] == "regressed"


@pytest.mark.unit
def test_concentration_equivalent_sersic_n_has_no_vote():
    result = loop.compare_scores(_score(sersic=1.5), _score(sersic=9.0))
    assert "morph.sersic_n" not in result["metrics"] and result["verdict"] == "DROP"
    assert "morph.sersic_n" not in loop.PRIMARY_DEFAULT


@pytest.mark.unit
def test_only_named_primaries_carry_a_keep():
    base, cand = _score(r50=1.0), _score(r50=0.5)  # r50 0.5 closer, noise 0.2
    assert loop.compare_scores(base, cand)["verdict"] == "KEEP"
    only_c4 = loop.compare_scores(base, cand, primary=["c4.sliced_wasserstein"])
    assert only_c4["verdict"] == "DROP"


@pytest.mark.unit
@pytest.mark.parametrize("key,value", [("cell", "S1-x"), ("seed", 1), ("targets", ["a"])])
def test_incomparable_batches_are_refused(key, value):
    with pytest.raises(ValueError, match=key):
        loop.compare_scores(_score(), _score(**{key: value}))


@pytest.mark.unit
def test_morphology_floor_is_real_vs_real():
    rng = np.random.default_rng(0)
    reals = rng.normal(3.0, 0.5, 20)
    same = loop.morphology_deltas(rng.normal(3.0, 0.5, 10), reals)
    shifted = loop.morphology_deltas(rng.normal(5.0, 0.5, 10), reals)
    assert not same["beyond_floor"] and shifted["beyond_floor"]
    assert shifted["delta_ci95"][0] > 1.0 and shifted["floor_split"] == [10, 10]


@pytest.mark.unit
def test_log_line_carries_date_sha_cell_hypothesis_deltas_verdict(tmp_path):
    result = loop.compare_scores(_score(sw=4.0), _score(sw=3.2))
    result.update(cell="S2-spiral-isolated-sdss", hypothesis="wider discs", candidate_sha="abc1234")
    path = tmp_path / "c.json"
    path.write_text(json.dumps(result))
    log = tmp_path / "loop_log.md"
    args = argparse.Namespace(compare=path, hypothesis=None, cell=None, verdict=None, deltas=None)
    line = loop.append_log(args, log)
    assert " | abc1234 | S2-spiral-isolated-sdss | wider discs | " in line
    assert "c4.sliced_wasserstein 4->3.2 (+1.6σ)" in line and "g_r" not in line  # unmoved
    assert line.endswith("| KEEP") and log.read_text().count("\n- ") == 1


# --------------------------------------------------------------------------- reference QA


def _stamp(seed=0, size=128):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] - size / 2
    galaxy = np.exp(-(xx**2 + yy**2) / (2 * 6.0**2))
    star = np.exp(-((xx - 30) ** 2 + (yy + 20) ** 2) / (2 * 1.5**2))
    sky = np.array([0.02, 0.035, 0.06])[:, None, None]
    colours = np.array([0.5, 1.0, 1.4])[:, None, None]
    red_star = np.array([0.4, 1.0, 3.0])[:, None, None]
    return (
        5 * galaxy * colours + 8 * star * red_star + rng.normal(0, 1, (3, size, size)) * sky
    ).astype(np.float32)


@pytest.mark.unit
def test_clean_stamp_with_galaxy_and_red_star_passes():
    assert single_band_glitch(_stamp()) is None


@pytest.mark.unit
def test_single_band_cross_is_flagged():
    stamp = _stamp()
    cy, cx = 90, 40
    ringing = 11.6 * (-0.3) ** np.abs(np.arange(-12, 13))  # +11.6 core with alternating lobes
    stamp[2, cy - 12 : cy + 13, cx] += ringing
    stamp[2, cy, cx - 12 : cx + 13] += ringing
    glitch = single_band_glitch(stamp)
    assert glitch is not None and glitch["band"] == 2
    assert glitch["max"] > 10 and glitch["min"] < -3
    assert abs(glitch["centre_yx"][0] - cy) <= 3 and abs(glitch["centre_yx"][1] - cx) <= 3
    kept, dropped = drop_glitched({"clean": _stamp(1), "cross": stamp})
    assert list(kept) == ["clean"] and list(dropped) == ["cross"]


@pytest.mark.unit
def test_same_cross_in_every_band_is_astronomy_not_a_glitch():
    stamp = _stamp()
    for b in range(3):
        stamp[b, 90, 30:50] += 5.0
    assert single_band_glitch(stamp) is None


@pytest.mark.unit
def test_noise_free_synthetic_stamp_does_not_divide_by_zero():
    stamp = _stamp() * 0
    stamp[:, 64, 64] = 1.0
    assert single_band_glitch(stamp) is None


# --------------------------------------------------------------------------- morphology


def _exponential_disc(r_e_px: float, star: bool, seed: int = 0, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    disc = np.exp(-1.678 * np.hypot(xx, yy) / r_e_px)  # Sersic n=1, b_1 = 1.678
    img = disc[None] * np.array([0.6, 1.0, 1.2])[:, None, None] * 2.0
    if star:
        img += 50 * np.exp(-((xx - 80) ** 2 + (yy + 70) ** 2) / 4.0)[None]
    return (img + rng.normal(0, 0.03, (3, size, size))).astype(np.float32)


@pytest.mark.unit
def test_morphology_measures_the_central_source_and_ignores_field_stars():
    clean = loop.morphology_row(_exponential_disc(10.0, star=False))
    starred = loop.morphology_row(_exponential_disc(10.0, star=True))
    assert clean["r50_arcsec"] == pytest.approx(10.0 * 0.396, rel=0.1)
    assert clean["sersic_n"] == pytest.approx(1.0, abs=0.25)
    # Corner-sky error (~0.001 nMgy) times a ~5000 px footprint is a few hundredths of a mag.
    assert clean["g_r"] == pytest.approx(-2.5 * np.log10(0.6), abs=0.06)
    for key in loop.MORPH_METRICS:
        assert starred[key] == pytest.approx(clean[key], rel=0.05, abs=0.02)


@pytest.mark.unit
def test_morphology_of_an_empty_stamp_is_nan_not_a_default():
    row = loop.morphology_row(np.random.default_rng(0).normal(0, 0.03, (3, 256, 256)))
    assert all(np.isnan(v) for v in row.values())


@pytest.mark.unit
def test_zero_noise_metric_is_excluded_not_counted():
    base = _score(sw=4.0)
    cand = _score(sw=4.0, conc=0.5)
    for s in (base, cand):
        s["morphology"]["concentration"]["floor_abs95"] = 0.0
    result = loop.compare_scores(base, cand, primary=["c4.sliced_wasserstein"])
    assert "morph.concentration" not in result["metrics"]
    assert any("zero real-vs-real noise" in r for r in result["reasons"])


# --------------------------------------------------------------------------- visual judge tier


@pytest.mark.unit
def test_visual_tier_runs_the_blind_judge_on_the_same_frames(monkeypatch):
    from test_visual_judge import FakeClient, _galaxy

    client = FakeClient(answer=1)
    monkeypatch.setattr(loop.vj, "make_client", lambda: client)
    cell = loop.vj.Cell(scale="S2", morphology="spiral", scene="isolated", instrument="sdss")
    renders = {f"r{i}": _galaxy(100 + i) for i in range(3)}
    reals = {f"real{i}": _galaxy(i) for i in range(6)}
    args = argparse.Namespace(trials=8, yes=False, max_cost=1.0)
    out = loop.visual_scores(cell, "sdss_dr17", renders, reals, "haiku", args)
    assert out["model"] == "claude-haiku-5-5" and len(out["records"]) == 8
    (summary,) = out["summary"].values()
    assert summary["cell_id"] == "S2-spiral-isolated-sdss" and summary["render_trials"] > 0
    assert {c[0] for c in client.calls} >= {"count"}  # costed before anything is sent
