"""Shared-stretch image comparison for the EXP-0129 numerical screen."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
root = parser.parse_args().directory
maps = np.load(root / "maps.npz")
report = json.loads((root / "report.json").read_text())
labels = ["Positive reference", "Flat Gaussian", "One fitted Gaussian", "Two fitted Gaussians",
          "Two-fit signed residual"]
fig, axes = plt.subplots(4, 5, figsize=(12, 9.5), layout="constrained")
fig.suptitle("H II spatial reduction • synthetic F657N • one root, fixed profile scale 8.5")
for i, key in enumerate(maps.files):
    row = maps[key]
    vmax = row[0].max()
    residual = (row[3] - row[0]) / vmax
    view = next(case["direction"] for case in report["cases"]
                if case["seed"] == 628 and case["scale"] == 8.5
                and case["band"] == "F657N" and case["direction"] == [[0,0,1],[1,0,0],[1,1,1],[1,-2,1]][i])
    for j, ax in enumerate(axes[i]):
        if j < 4:
            ax.imshow(row[j], cmap="magma", vmin=0, vmax=vmax, origin="lower", interpolation="nearest")
        else:
            ax.imshow(residual, cmap="RdBu_r", vmin=-1, vmax=1, origin="lower", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        if i == 0:
            ax.set_title(labels[j], fontsize=9)
    axes[i, 0].set_ylabel(str(view), fontsize=9)
fig.savefig(root / "projection.png", dpi=150)
