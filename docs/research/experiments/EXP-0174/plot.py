"""Plot the numeric comparison without implying observed pitch accuracy."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt

source = Path(sys.argv[1])
report = json.loads((source / "stock.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True, sharey=True)
for ax, name, title in zip(axes, ("spiral", "barred"), ("Grand design preset", "Strong bar preset")):
    for row in report["measured"]:
        if row["preset"] != name:
            continue
        ax.scatter(
            [case["r"] - row["tip"] for case in row["rows"]],
            [case["errorDeg"] for case in row["rows"]],
            s=8,
            alpha=0.55,
            label=f"Seed {row['seed']}",
        )
    ax.axvline(0, color="#575f6c", linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Radius from bar tip, in disc scale lengths")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylim(0, 96)
    ax.grid(axis="y", alpha=0.25)
axes[0].set_ylabel("Unoriented tangent difference (degrees)")
axes[1].legend(loc="upper right", frameon=False, fontsize=8)
fig.savefig(sys.argv[2], dpi=165)
