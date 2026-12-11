"""Phase-identity audit on exact EXP-0176 camera packed witnesses."""
from collections import defaultdict
import json
from pathlib import Path
import sys

MASK = (1 << 32) - 1
MULTIPLIER = 747796405
data = json.loads(Path(sys.argv[1]).read_text())
scene_seed = data["seed"]


def phase(seed_id, idx):
    return seed_id ^ ((idx * MULTIPLIER + scene_seed) & MASK)


def per_key(rows, key):
    out = defaultdict(set)
    for row in rows:
        out[key(row)].add(row["packedRowSha"])
    return out


frames = []
by_digest = defaultdict(set)
for frame in data["outputs"]:
    ordinary = [row for row in frame["hii"] if row["detailHalf"] == 15647]
    for row in ordinary:
        assert phase(row["seedId"], row["slot"]) == row["phaseSeed"]
        by_digest[row["packedRowSha"]].add(row["phaseSeed"])
    stable = [phase(row["seedId"], row["seedId"]) for row in ordinary]
    changes = sum(before["phaseSeed"] != after for before, after in zip(ordinary, stable))
    assert changes == sum(r["slot"] != r["seedId"] for r in ordinary)
    frames.append({
        "pan_macro_slot": frame["pan_macro_slot"], "zoom": frame["zoom"],
        "ordinary_rows": len(ordinary), "rephased_if_seed_replaces_slot": changes,
        "distinct_packed_row_collisions_by_seed_id": sum(len(digest) > 1 for digest in per_key(ordinary, lambda row:row["seedId"]).values()),
        "distinct_seed_id_collisions_in_stable_phase": len(set(row["seedId"] for row in ordinary)) - len(set(stable)),
        "stock_low2_values": sorted(set(row["phaseSeed"] & 3 for row in ordinary)),
        "stable_low2_values": sorted(set(seed & 3 for seed in stable)),
    })
print(json.dumps({"scene_seed":scene_seed, "frames":frames, "ordinary_planned_rows":sum(f["ordinary_rows"] for f in frames),
                  "rows_rephased":sum(f["rephased_if_seed_replaces_slot"] for f in frames),
                  "unique_packed_row_digests":len(by_digest),
                  "unique_packed_rows_observed_with_multiple_stock_phases":sum(len(v)>1 for v in by_digest.values())},indent=2))
