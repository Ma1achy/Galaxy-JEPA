"""Compare the coordinate-frame intervention against fixed analytic columns."""

import json
from pathlib import Path
import sys

import numpy as np

from prefilter import check_invariants


root = Path(sys.argv[1])
stock = json.loads((root / "stock.json").read_text())
world = json.loads((root / "world.json").read_text())
report = {
    "matrix_invariants": check_invariants(),
    "rows": len(stock["rows"]),
    "exact_zero_controls": stock["zero_controls"] == world["zero_controls"],
    "archived_rays": {},
}
assert report["exact_zero_controls"]
for case in sorted({r["scene"] for r in stock["rows"]}):
    original = [r for r in stock["rows"] if r["scene"] == case]
    updated = [r for r in world["rows"] if r["scene"] == case]
    for a, b in zip(original, updated, strict=True):
        for key in ("section", "eye", "ray", "point_position", "analytic_tau_v_by_cloud", "routing_coarse_fine"):
            assert a[key] == b[key]
    ref = np.array([r["transmission"]["analytic"] for r in original])
    before = np.array([r["transmission"]["atlas_dense"] for r in original])
    after = np.array([r["transmission"]["atlas_dense"] for r in updated])
    baseline_errors = np.abs(before - ref)
    candidate_errors = np.abs(after - ref)
    scope = {"count": len(original)}
    for field, errors in (("stock", baseline_errors), ("world", candidate_errors)):
        scope[field] = {
            "mean_by_band": errors.mean(axis=0).tolist(),
            "worst_by_band": errors.max(axis=0).tolist(),
        }
    scope["largest_transmission_delta_by_band"] = np.abs(after - before).max(axis=0).tolist()
    scope["decreased_error_cells_by_band"] = np.sum(candidate_errors < baseline_errors - 1e-10, axis=0).tolist()
    scope["increased_error_cells_by_band"] = np.sum(candidate_errors > baseline_errors + 1e-10, axis=0).tolist()
    report["archived_rays"][case] = scope
print(json.dumps(report, indent=2))
