"""Reassign the stock clocks by packed SSP-age rank in fixed arm/radius bins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--prior", type=Path, required=True)
parser.add_argument("--packed", type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent
sys.path.insert(0, str(args.packed))
from attribute import checked_buffer

prior = json.loads((args.prior / "intervention.json").read_text())
meta = json.loads((args.prior / "exp0094-inputs.json").read_text())
unit = meta["cameraScalePx"] * meta["scenePixelArcsec"]
out = {}

for seed, earlier in prior["results"].items():
    stock = checked_buffer(args.packed, meta["seeds"][seed]["paths"]["base"]).reshape(-1, 16)
    stock_hash = sha256(stock.tobytes()).hexdigest()
    assert stock_hash == earlier["baselineHash"] == earlier["offHash"]
    raw = (args.prior / earlier["sidecarFile"]).read_bytes()
    assert sha256(raw).hexdigest() == earlier["sidecarSha256"]
    side = np.frombuffer(raw, "<f8").reshape(-1, 10)
    ids = side[:, 0].astype(int)
    assert np.array_equal(side[:, 6:8].astype("<f4"), stock[ids, :2])
    assert np.all(np.diff(ids) > 0) and np.all(side[:, 4] < 10)
    assert (len(stock), len(ids)) == (26000, earlier["target"])
    grouping = np.stack((side[:, 1], np.floor(side[:, 2] * unit / 5)), axis=1)
    _, keys = np.unique(grouping, axis=0, return_inverse=True)
    new_clock = side[:, 3].copy()
    unequal_age_pairs, tied_age_pairs = 0, 0
    for group in np.unique(keys):
        indices = np.flatnonzero(keys == group)
        # Preserve pre-existing relative clock order within exactly tied packed ages.
        order = np.lexsort((ids[indices], side[indices, 3], side[indices, 4]))
        ranked = indices[order]
        sorted_clocks = np.sort(side[indices, 3])
        new_clock[ranked] = sorted_clocks
        assert np.array_equal(np.sort(new_clock[indices]), sorted_clocks)
        unequal_age_pairs += np.count_nonzero(np.diff(side[ranked, 4]))
        tied_age_pairs += np.count_nonzero(np.diff(side[ranked, 4]) == 0)
        assert np.all(np.diff(new_clock[ranked]) >= 0)
    delta = side[:, 5] * 0.03 * (new_clock - side[:, 3])
    x, y = side[:, 6:8].T
    c, s = np.cos(delta), np.sin(delta)
    off, candidate = stock.copy(), stock.copy()
    candidate[ids, :2] = np.stack((x*c-y*s, x*s+y*c), axis=1).astype("<f4")
    assert sha256(off.tobytes()).hexdigest() == stock_hash
    stock_words, candidate_words = stock.view("<u4"), candidate.view("<u4")
    assert np.array_equal(stock_words[:, 2:], candidate_words[:, 2:])
    unchanged = np.ones(len(stock), dtype=bool)
    unchanged[ids] = False
    assert np.array_equal(stock_words[unchanged], candidate_words[unchanged])
    actual = np.arctan2(candidate[ids, 1].astype(float), candidate[ids, 0].astype(float))
    expected = side[:, 9] + side[:, 5] * 0.03 * new_clock
    diff = actual - expected
    phase_error = np.max(np.abs(np.arctan2(np.sin(diff), np.cos(diff))))
    assert phase_error < 2e-7
    max_radius_error = np.max(np.abs(np.linalg.norm(candidate[ids, :2].astype(float), axis=1) -
                                    np.linalg.norm(stock[ids, :2].astype(float), axis=1)))
    assert max_radius_error < 3e-7
    rank_side = np.c_[side, new_clock, delta].astype("<f8")
    candidate_name, side_name = f"{seed}-rank-coupled.f32", f"{seed}-rank-sidecar.f64"
    (root / candidate_name).write_bytes(candidate.tobytes())
    (root / side_name).write_bytes(rank_side.tobytes())
    out[seed] = {
        "baselineHash": stock_hash, "offHash": sha256(off.tobytes()).hexdigest(),
        "candidateFile": candidate_name, "candidateSha256": sha256(candidate.tobytes()).hexdigest(),
        "sidecarFile": side_name, "sidecarSha256": sha256(rank_side.tobytes()).hexdigest(),
        "target": len(ids), "changed": int(np.any(stock_words != candidate_words, axis=1).sum()),
        "groups": int(np.unique(keys).size), "phaseErrorRad": float(phase_error),
        "radiusErrorHr": float(max_radius_error),
        "adjacentRanksAtDifferentAges": int(unequal_age_pairs), "adjacentRanksAtSameAge": int(tied_age_pairs),
        "deltaPhaseRadQ10Q50Q90": np.quantile(delta, [.1, .5, .9]).tolist(),
    }
print(json.dumps({"priorInterventionSha256": sha256((args.prior / "intervention.json").read_bytes()).hexdigest(),
                  "sidecarColumns": [*prior["sidecarColumns"], "rankAssignedClockMyr", "rankDeltaPhaseRad"],
                  "results": out}, indent=2, allow_nan=False))
