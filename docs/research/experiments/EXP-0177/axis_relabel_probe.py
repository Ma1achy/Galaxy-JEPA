"""Check sampling of the same tilted cloud under an equivalent axis relabelling."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from stock import COARSE_EXTENT, integrate_cloud, make_cascade, sample_cascade
from world import make_cascade as world_cascade

axes = np.array([.04, .015, .009])
basis = Rotation.from_euler("xyz", [17, -41, 31], degrees=True).as_matrix()
offset = np.array([.14, .08, -.02])
fine_extent = np.array([1.028022, 1.028022, .596253])
reference = {"axis": axes, "rotation": basis, "center": offset, "tau": .4}
relabelled = {**reference, "axis": axes[[2, 0, 1]], "rotation": basis[:, [2, 0, 1]]}
direction = np.array([.2, .91, .363180397488146])
direction /= np.linalg.norm(direction)
eye = offset - .8 * direction
directions = [direction, np.array([0., 0., 1.])]
coefficient_fuv = 1.56
steps = 16384

rows = []
for phase in [0., .25, .5, .75]:
    center = np.array([0., 0., phase * 2 * fine_extent[2] / 30])
    for direction in directions:
        eye = offset - .8 * direction
        coordinates = eye + ((np.arange(steps) + .5) * .8 / steps)[:, None] * direction
        analytic = [integrate_cloud(cloud, eye, direction, 0., .8) for cloud in [reference, relabelled]]
        np.testing.assert_allclose(*analytic, atol=2e-12, rtol=0)
        record = {"grid_phase": phase, "direction": direction.tolist(), "analytic_tau": analytic[0]}
        for name, baker in [("stock", make_cascade), ("world", world_cascade)]:
            entries = []
            fields = []
            for cloud in [reference, relabelled]:
                coarse, _ = baker([cloud], np.zeros(3), COARSE_EXTENT, center, fine_extent, False)
                fine, _ = baker([cloud], center, fine_extent, center, fine_extent, True)
                density = sample_cascade(coarse, coordinates, np.zeros(3), COARSE_EXTENT, False)
                density += sample_cascade(fine, coordinates, center, fine_extent, True)
                entries.append(float(np.sum(density) * .8 / steps))
                fields.append((coarse, fine))
            record[name] = {
                "tau_by_encoding": entries,
                "transmission_at_sensitivity_coefficient_1_56": [float(np.exp(-coefficient_fuv * tau)) for tau in entries],
                "different_resolved_texels": sum(
                    int(np.count_nonzero(fa != fb))
                    for fa, fb in zip(*fields, strict=True)
                ),
            }
        assert record["world"]["different_resolved_texels"] == 0
        rows.append(record)
assert any(row["stock"]["different_resolved_texels"] > 0 for row in rows)
print(json.dumps({"coefficient": coefficient_fuv, "rays": rows}, indent=2))
