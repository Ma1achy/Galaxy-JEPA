"""Plot registered native spectral pairs with fixed paired display ranges."""
import argparse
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
    comparisons = [
        ("interior-mono", 0, "F657N, z = 0.023"),
        ("interior-mixed", 1, "F657N in mixed bands, z = 0.023"),
        ("interior-mixed", 0, "F814W control, z = 0.023"),
        ("knot-mono", 0, "F657N knot control, z = 0.025"),
    ]
    fig, axes = plt.subplots(len(comparisons), 3, figsize=(10, 11), layout="constrained")
    for row, (tag, channel, label) in zip(axes, comparisons, strict=True):
        before, after = (
            np.fromfile(args.capture / arm / f"{tag}-raster.bin", dtype="<f4")
            .reshape(3, 256, 256)[channel].astype(np.float64)
            for arm in ("control", "candidate")
        )
        if not (np.isfinite(before).all() and np.isfinite(after).all()):
            raise ValueError(f"Nonfinite raster in {tag}")
        both = np.concatenate((before.ravel(), after.ravel()))
        positive = both[both > 0]
        high = np.percentile(positive, 99.7)
        softening = high / 30
        for panel, data in zip(row[:2], (before, after), strict=True):
            panel.imshow(np.arcsinh(np.maximum(data, 0) / softening), cmap="gray",
                         interpolation="nearest", vmin=0, vmax=np.arcsinh(30))
        diff = after - before
        bound = np.quantile(np.abs(diff[diff != 0]), .995) if np.any(diff) else 1
        mappable = row[2].imshow(diff, cmap="coolwarm", vmin=-bound, vmax=bound, interpolation="nearest")
        fig.colorbar(mappable, ax=row[2], shrink=.72, format="%.1g")
        row[0].set_ylabel(label)
        for panel in row:
            panel.set(xticks=[], yticks=[])
    for panel, label in zip(axes[0], ("Baseline", "Candidate", "Signed difference"), strict=True):
        panel.set_title(label)
    fig.suptitle("Native linear raster with paired display stretch")
    fig.savefig(args.output, dpi=132)


if __name__ == "__main__":
    main()
