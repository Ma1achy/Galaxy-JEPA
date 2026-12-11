"""Plot the verified canonical S6 continuity receipt with registered windows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(analysis, output):
    rows = sorted(analysis["all_centres_ranked"], key=lambda row: row["centre"])
    centres = [row["centre"] for row in rows]
    ratios = [row["ratio"] for row in rows]
    focal = set(analysis["focal_four_centres"]["set_to_zero"])
    touched = set(analysis["eight_touching_centres"]["set_to_zero"])
    fig, (main, geometry) = plt.subplots(
        2, 1, sharex=True, figsize=(9.5, 5.3), layout="constrained",
        gridspec_kw={"height_ratios": (3, 1)},
    )
    main.plot(centres, ratios, color="#506176", linewidth=0.9, zorder=1)
    groups = (
        ([row for row in rows if row["centre"] in focal], "#8a2f43", "Held focal centres", "o"),
        ([row for row in rows if row["centre"] not in touched and row["above_frozen_threshold"]],
         "#1a6972", "Exceedances outside both windows", "s"),
    )
    for selected, color, label, marker in groups:
        main.scatter([row["centre"] for row in selected], [row["ratio"] for row in selected],
                     color=color, label=label, marker=marker, s=24, zorder=3)
    main.axhline(analysis["threshold"], color="#262626", linestyle="--", linewidth=1,
                 label="Frozen limit")
    main.set(ylabel="Absolute normalized flux curvature", title="Canonical S6 continuity on accepted stock")
    main.legend(loc="upper left", frameon=False)
    for axis in (main, geometry):
        for start, end in ((34, 37), (52, 55)):
            axis.axvspan(start - .5, end + .5, color="#f3e4e8", zorder=0)
        axis.grid(axis="y", linewidth=.5, alpha=.3)
    geometry.plot(centres, [row["distance_hr"] for row in rows], color="#506176")
    geometry.set(yscale="log", ylabel="Distance (hR)", xlabel="Frozen camera frame")
    fig.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.analysis.read_bytes()), args.output)
