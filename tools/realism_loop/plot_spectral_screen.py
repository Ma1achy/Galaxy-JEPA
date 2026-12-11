"""Plot the two controlled FUV screen experiments from their saved JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def save_screen_plot(control: Path, no_floor: Path, output: Path) -> None:
    tau_grid = np.linspace(2.5, 9.2, 200)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True, layout="constrained")
    arms = ((control, "Existing raster cutoff"), (no_floor, "Opacity cutoff disabled"))
    for ax, (path, title) in zip(axes, arms, strict=True):
        rows = json.loads(path.read_text())
        ax.plot(tau_grid, np.exp(-tau_grid), color="#494952", ls=":", label="Beer–Lambert")
        form = (
            ("mono", "FUV alone", "#b1453d", "o"),
            ("mixed", "FUV with companion bands", "#156b8b", "s"),
        )
        for mode, label, color, marker in form:
            arm = [row for row in rows if row["mode"] == mode]
            unobscured = next(row["central"] for row in arm if row["tau"] == 0)
            tau = np.array([row["tau"] for row in arm])
            observed = np.array([row["central"] / unobscured for row in arm])
            positive = (tau > 0) & (observed > 0)
            ax.scatter(tau[positive], observed[positive], label=label, color=color, marker=marker)
            zero = (tau > 0) & (observed == 0)
            ax.scatter(tau[zero], np.full(zero.sum(), 3e-5), marker="v", color=color, s=24)
        ax.axvline(-np.log(.0015), color="#8c8c92", ls="--", lw=1, label="Existing opacity threshold")
        ax.set(title=title, xlabel="Nominal central FUV optical depth", yscale="log",
               ylim=(2.5e-5, .1), xlim=(2.5, 9.3))
        ax.grid(True, which="major", alpha=.2)
    axes[0].set_ylabel("Transmitted centre flux / unobscured flux")
    axes[1].legend(loc="upper right", fontsize=7)
    fig.text(.5, -.015, "Downward triangles mark zero output. The diffuse emission cutoff is active in both panels.",
             ha="center", fontsize=9)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save_screen_plot(
        args.artifact_dir / "screen_reference.json",
        args.artifact_dir / "screen_without_floor.json",
        args.output,
    )


if __name__ == "__main__":
    main()
