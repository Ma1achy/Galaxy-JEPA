"""Summarise the fixed EXP-0174 centreline and packed witnesses."""

import json
from pathlib import Path
from statistics import median
import sys


def region_summary(rows):
    values = sorted(row["errorDeg"] for row in rows)
    return {
        "samples": len(values),
        "median_degrees": median(values),
        "p95_degrees_nearest_lower": values[int(0.95 * (len(values) - 1))],
        "maximum_degrees": max(values),
    }


root = Path(sys.argv[1])
geometry = json.loads((root / "stock.json").read_text())
packed = json.loads((root / "stock-packed.json").read_text())
out = {
    "baseline_commit": "3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac",
    "null_control": region_summary(geometry["nullControl"]["rows"]),
    "branch_removal_changed_cases": sum(case["differsWithoutBranches"] for case in geometry["measured"]),
    "derivative_unresolved_cases": sum(case["unresolved"] for case in geometry["measured"]),
    "presets": {},
    "packed": packed,
}
for preset in ("spiral", "barred"):
    rows = [row for case in geometry["measured"] if case["preset"] == preset for row in case["rows"]]
    regions = sorted({row["region"] for row in rows})
    out["presets"][preset] = {
        name: region_summary([row for row in rows if row["region"] == name])
        for name in regions
    }
print(json.dumps(out, indent=2))
