"""The C4 survey-match judge: leak-free bank and control ordering, on synthetic data only."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.judge import (  # noqa: E402
    assert_clean,
    eligible_ids,
    holdout_ids,
    judge,
    probe_split,
    read_renders,
)


def _manifest(tmp_path: Path, holdout: list[str], dev: list[str]) -> Path:
    entries = [{"object_id": o, "split": "HOLDOUT"} for o in holdout]
    entries += [
        {
            "object_id": "m104_sombrero",
            "split": "HOLDOUT",
            "extra": {"paired_object_id": holdout[0]},
        }
    ]
    entries += [{"object_id": o, "split": "DEV"} for o in dev]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"entries": entries}))
    return path


@pytest.mark.invariant
def test_bank_excludes_holdout_and_probe_val_test(tmp_path: Path) -> None:
    cache_ids = list(range(1237650000000000000, 1237650000000004000))
    holdout = [str(o) for o in cache_ids[::97]]
    manifest = _manifest(tmp_path, holdout, [str(cache_ids[1])])
    excluded = holdout_ids(manifest)
    assert excluded == frozenset(int(o) for o in holdout)  # DEV and non-integer ids stay out

    eligible, counts = eligible_ids(cache_ids, excluded)
    split = probe_split(cache_ids)
    assert eligible.isdisjoint(excluded)
    assert eligible.isdisjoint(split.val | split.test)
    assert counts["holdout_in_cache"] == len(holdout) and counts["probe_test"] > 0

    with pytest.raises(ValueError, match="HOLDOUT"):
        assert_clean([*sorted(eligible)[:10], int(holdout[0])], excluded)
    with pytest.raises(ValueError, match="probe val/test"):
        assert_clean([next(iter(split.test))], excluded)


@pytest.mark.invariant
def test_exclusion_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, ["42"], [])
    with pytest.raises(ValueError, match="No HOLDOUT id matched"):
        eligible_ids(list(range(1000, 2000)), holdout_ids(manifest))


def test_floor_is_below_a_shifted_batch_on_every_statistic() -> None:
    rng = np.random.default_rng(0)
    bank = rng.standard_normal((1500, 16))
    near = rng.standard_normal((40, 16))
    blobs = rng.standard_normal((40, 16)) * 0.3 + 2.0
    kwargs = {"draws": 8, "ref_size": 600, "k": 5, "seed": 0}
    real, blob = judge(bank, near, **kwargs), judge(bank, blobs, **kwargs)
    for name in ("sliced_wasserstein", "energy_distance", "median_nn_distance"):
        assert blob[name]["floor"] < blob[name]["score"]
        assert blob[name]["fraction_draws_worse_than_floor"] == 1.0
    for name in ("precision", "recall", "coverage"):
        assert blob[name]["score"] < blob[name]["floor"]
    # A batch from the bank's own distribution sits on its floor.
    assert abs(real["energy_distance"]["score"]) < blob["energy_distance"]["score"] / 10


def test_judge_refuses_batches_it_cannot_score() -> None:
    bank = np.zeros((100, 4))
    with pytest.raises(ValueError, match="too small"):
        judge(bank, np.zeros((5, 4)), draws=1, ref_size=50, k=5, seed=0)
    with pytest.raises(ValueError, match="disjoint"):
        judge(bank, np.zeros((10, 4)), draws=1, ref_size=95, k=5, seed=0)


def test_readback_must_be_sdss_gri_of_declared_shape(tmp_path: Path) -> None:
    frame = np.ones((3, 32, 32), dtype="<f4")
    frame.tofile(tmp_path / "a.f32")
    job = {
        "id": "a",
        "bandIds": ["sdss.g", "sdss.r", "sdss.i"],
        "linearOutPath": "a.f32",
        "linearWidth": 32,
        "linearHeight": 32,
    }
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"jobs": [job]}))
    [(rid, read)] = read_renders(spec)
    assert rid == "a" and read.shape == (3, 32, 32)

    spec.write_text(json.dumps({"jobs": [{**job, "linearWidth": 64}]}))
    with pytest.raises(ValueError, match="floats"):
        read_renders(spec)
    spec.write_text(json.dumps({"jobs": [{**job, "bandIds": ["hst.f435w", "sdss.r", "sdss.i"]}]}))
    with pytest.raises(ValueError, match="SDSS g,r,i"):
        read_renders(spec)
