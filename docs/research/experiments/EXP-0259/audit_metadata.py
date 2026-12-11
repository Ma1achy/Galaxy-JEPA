"""Audit the legacy extension preflight without opening observations."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from tools.realism_loop.expand_iter13_references import (
    DEV_TARGETS,
    HOLDOUT_TARGETS,
    select_multi_instrument_targets,
)

root = Path(sys.argv[1])
paths = [root / name for name in ("manifest.json", "manifest_iter13_extended.json", "holdout_sha256.txt")]
initial = {p.name: p.read_bytes() for p in paths}
frozen = json.loads(initial["manifest.json"])
legacy = json.loads(initial["manifest_iter13_extended.json"])["extended_cutouts"]
selected = set(select_multi_instrument_targets(frozen, DEV_TARGETS, HOLDOUT_TARGETS))
selected_counts = Counter(row[0] for row in selected)
legacy_result = {split: {"eligible": 0, "excluded": 0} for split in ("DEV", "HOLDOUT")}
for row in legacy:
    key = (row["split"], row["target"], row["ra"], row["dec"], row["fov_deg"])
    legacy_result[row["split"]]["eligible" if key in selected else "excluded"] += 1
assert all(p.read_bytes() == initial[p.name] for p in paths)
report = {
    "frozen_metadata_rows": len(frozen["entries"]),
    "old_coordinates_seeded": sum(
        row.get("ra_deg") is not None and row.get("dec_deg") is not None
        and row.get("split") in ("DEV", "HOLDOUT")
        for row in frozen.get("cutouts", [])
    ),
    "planned_candidates": {"DEV": len(DEV_TARGETS), "HOLDOUT": len(HOLDOUT_TARGETS)},
    "eligible_candidates": dict(selected_counts),
    "legacy_rows": legacy_result,
    "input_file_hashes": {name: sha256(data).hexdigest() for name, data in initial.items()},
}
print(json.dumps(report, sort_keys=True, indent=2))
