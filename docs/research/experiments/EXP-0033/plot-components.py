"""Display fixed midplane crops with one shared stretch for each sightline."""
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
    captures = [item for item in manifest["results"] if item["key"] == "components"]
    rows = []
    for item in captures:
        raw = (args.capture / item["filename"]).read_bytes()
        bands = np.frombuffer(raw, dtype="<f4").reshape(item["shape"])
        rows.append(bands[:-1].reshape(5, 3, *item["shape"][1:]).sum(axis=1, dtype=np.float64)[:, 222:350, 96:864])
    fig, axes = plt.subplots(len(captures), 7, figsize=(17, 6), layout="constrained")
    vmax = {(item["view_id"]): max(float(np.quantile(row[0], .99)), 1e-20) for item, row in zip(captures, rows) if item["enableDust"]}
    panels = ["Total", "Compact stellar", "Diffuse stellar", "Material", "In-scatter",
              "Without compact", "Without diffuse"]
    for i, (item, row) in enumerate(zip(captures, rows, strict=True)):
        label = "Centre" if "centre" in item["view_id"] else "Along arm"
        label += " · dust" if item["enableDust"] else " · clear"
        images = [*row, row[2:].sum(axis=0), row[[1, 3, 4]].sum(axis=0)]
        top = vmax[item["view_id"]]
        for j, (img, panel) in enumerate(zip(images, panels, strict=True)):
            ax = axes[i, j]
            intensity = np.arcsinh(img / (0.03 * top)) / np.arcsinh(1 / 0.03)
            ax.imshow(intensity, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(panel)
            if j == 0:
                ax.set_ylabel(label)
    fig.suptitle("S5 raster component attribution in fixed midplane crops")
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
