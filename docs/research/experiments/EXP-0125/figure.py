"""Plot archived directional and profile scale sensitivity."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
rows = json.loads((root / "report.json").read_text())["source_root_cases"]
fig, (mid, rays) = plt.subplots(1, 2, figsize=(10.8, 4.7), width_ratios=(2.4, 1.0), layout="constrained")
colors = ["#b94430", "#264e78"]
for i, row in enumerate(rows):
    for band, color in enumerate(colors):
        marks = np.array([x["after_3d_shape_calibration"][band] for x in row["native_midpoint"]])
        at = i + (band - 0.5)*0.35
        mid.vlines(at, marks.min(), marks.max(), color=color, lw=1.4)
        mid.scatter(np.full(marks.shape, at), marks, color=color, s=16)
for i, row in enumerate(row for row in rows if row["diameter"] == 9):
    for band, color in enumerate(colors):
        y = [x["calibrated_intrinsic"][band] for x in row["reference_full_ray_qmc"]]
        at = i + (band - 0.5)*0.26
        rays.scatter(np.full(len(y), at), y, color=color, s=18, label=("F657N","F814W")[band] if i == 0 else None)
mid.set_xticks(range(len(rows)), [f'{r["source"]["galaxy_seed"]}, {r["diameter"]:.0f}' for r in rows], rotation=37)
mid.set_xlabel("Fixture seed and synthetic log₂ profile scale")
mid.set_ylabel("Integrated unattenuated shape / packed target")
mid.set_title("Current midpoint and taper approximations", loc="left")
mid.set_ylim(0.68, 1.53)
rays.set_xticks(range(3), [str(r["source"]["galaxy_seed"]) for r in rows if r["diameter"]==9])
rays.set_xlabel("Fixture seed at profile scale 9")
rays.set_title("Full-ray quadrature", loc="left")
rays.set_ylim(0.983, 1.015)
rays.legend(frameon=False, loc="upper right", fontsize=9)
for ax in (mid, rays):
    ax.axhline(1, color="#777777", linestyle="--", lw=1)
    ax.grid(axis="y", alpha=0.25)
fig.suptitle("A fixed intrinsic H II normalization closes full-ray flux across directions", fontsize=13)
fig.savefig(root / "intrinsic-ray-closure.png", dpi=145)
