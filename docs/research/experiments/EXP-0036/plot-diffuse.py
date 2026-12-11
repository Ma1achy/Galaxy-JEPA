"""Render matched diffuse before/after crops and their measured row profiles."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.capture / "ablation.json").read_text())
    band = 1
    k_ext = manifest["setup"]["kExt"][band]
    band_id = manifest["setup"]["obs"]["bandIds"][band]
    captures = [item for item in manifest["results"] if item["key"] == "components"]
    rows = []
    for item in captures:
        data = np.fromfile(args.capture / item["filename"], dtype="<f4").reshape(item["shape"])
        rows.append(data[:-1].reshape(7, 3, 540, 960)[:, :, 222:350, 96:864])
    tops = {
        item["view_id"]: max(float(np.quantile(data[5].sum(axis=0, dtype=np.float64), .995)), 1e-20)
        for item, data in zip(captures, rows, strict=True) if not item["enableDust"]
    }

    fig, axes = plt.subplots(len(captures), 4, figsize=(15, 6.7), width_ratios=[3., 3., 3., 2.], layout="constrained")
    titles = ("Before foreground attenuation", "After foreground attenuation",
              f"Effective τV · {band_id}", "Integrated row flux")
    for i, (item, data) in enumerate(zip(captures, rows, strict=True)):
        label = ("Centre" if "centre" in item["view_id"] else "Along arm")
        label += " · dust" if item["enableDust"] else " · clear"
        before = data[5].sum(axis=0, dtype=np.float64)
        after = data[2].sum(axis=0, dtype=np.float64)
        threshold = np.quantile(data[5, band], .995) * 1e-3
        tau = np.full(before.shape, np.nan, dtype=np.float64)
        valid = data[5, band] > threshold
        ratio = np.divide(data[2, band], data[5, band], out=np.zeros_like(before), where=valid)
        tau[valid] = -np.log(np.clip(ratio[valid], 1e-30, 1.0)) / k_ext

        for j, image in enumerate((before, after, tau)):
            ax = axes[i, j]
            if j < 2:
                normalized = np.arcsinh(image / (0.03 * tops[item["view_id"]])) / np.arcsinh(1 / .03)
                ax.imshow(normalized, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            else:
                optical = ax.imshow(tau, cmap="magma", vmin=0, vmax=3, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(label)

        ax = axes[i, 3]
        y = np.arange(222, 350) + .5
        normalizer = float(before.sum(axis=1).max())
        for values, colour, name in [(before, "#267894", "Before"), (after, "#9a553a", "After")]:
            ax.plot(values.sum(axis=1) / normalizer, y, color=colour, label=name)
        ax.set_ylim(350, 222)
        ax.set_xlim(0, 1.025)
        ax.set_yticks([230, 285, 340])
        if i == 0:
            ax.legend(loc="upper right", fontsize=8)

    for ax, title in zip(axes[0], titles, strict=True):
        ax.set_title(title)
    fig.colorbar(optical, ax=axes[:, 2], label="Dimensionless optical depth", shrink=.6, location="bottom")
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
