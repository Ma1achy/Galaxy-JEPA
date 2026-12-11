"""Plot matched native bands and optical depth with the pressure mask visible."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from analyse import crop_bounds, pressure_mask, read, registered_points
from tools.realism_loop.verify_native_capture import verify_pair


def plot(capture, output, geometry):
    receipt = (capture / "result.json").read_bytes()
    if receipt != Path(__file__).with_name("native-receipt.json").read_bytes():
        raise ValueError("Capture receipt differs from the archived seed-2207 run")
    manifest = json.loads(receipt)
    size = manifest["size"]
    crop = geometry["crop"]
    frames = {frame["tag"]: frame for frame in manifest["frames"]}
    repeats = [
        verify_pair(
            capture, left, capture, right,
            required_buffers=("foreground", "transmission"),
        )
        for left, right in (("off", "restore"), ("dust", "dust-repeat"))
    ]
    if not all(result["exact_replay"] for result in repeats):
        raise ValueError("The underlying native repeat failed")
    tiles = sorted(set().union(*(result["excluded_tiles"] for result in repeats)))
    region = crop_bounds(crop)
    valid = pressure_mask(size, tiles)[region]
    mask_outline = (~valid).astype(float)

    images = []
    for tag in ("off", "dust"):
        frame = frames[tag]
        rgb = read(capture, frame, "raster", size, crop)
        tau = read(capture, frame, "emission", size, crop)[3]
        images.append((*rgb[:, region[0], region[1]], tau))
    outer = registered_points(
        geometry, geometry["windows_center_inner_outer_rd"]["third_ring_control"]
    )[0] - np.array([crop["x"], crop["y"]])
    outer = np.concatenate((outer, outer[:1]))

    fig, axes = plt.subplots(
        4, 3, figsize=(8.0, 8.5), layout="constrained", facecolor="white"
    )
    labels = (*[band.rsplit(".", 1)[-1].upper() for band in manifest["bands"]], r"Native accumulated $\tau_V$")
    for row, (label, baseline, treatment) in enumerate(zip(labels, *images)):
        a, b, d = axes[row]
        high = float(np.quantile(np.r_[baseline[valid], treatment[valid]], 0.995))
        if high <= 0:
            raise ValueError(f"Non-positive display reference for {label}")
        for panel, values in ((a, baseline), (b, treatment)):
            scaled = np.arcsinh(np.maximum(values, 0.0) / (high * 0.08))
            panel.imshow(np.ma.masked_where(~valid, scaled), vmin=0,
                         vmax=np.arcsinh(12.5), cmap="gray", interpolation="nearest")
        delta = treatment - baseline
        limit = float(np.quantile(np.abs(delta[valid]), 0.995))
        if limit <= 0:
            limit = 1e-12
        image = d.imshow(
            np.ma.masked_where(~valid, delta), cmap="RdBu_r",
            norm=TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit), interpolation="nearest",
        )
        d.plot(outer[:, 0], outer[:, 1], color="#b68b15", linewidth=0.65, alpha=0.92)
        fig.colorbar(image, ax=d, shrink=0.70, format="%.2g")
        for panel in (a, b, d):
            panel.set_facecolor("#d8d3c8")
            if mask_outline.any() and valid.any():
                panel.contour(mask_outline, [0.5], colors="#695f50", linewidths=0.6)
            panel.set(xticks=[], yticks=[])
        a.set_ylabel(label)
    for ax, title in zip(axes[0], ("Legacy", "Dust relocation", "Relocation minus legacy")):
        ax.set_title(title, fontsize=9)
    fig.suptitle("Synthetic seed 2207 · primary host · 448² · t=0", fontsize=13)
    fig.supxlabel("Beige excludes tile pressure. Gold traces the third-ring centre.\n"
                  "Display clipping and signed linear scales are per row.", fontsize=9)
    fig.savefig(output, dpi=144)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    geometry = json.loads(Path(__file__).with_name("geometry.json").read_text())
    plot(args.capture, args.output, geometry)


if __name__ == "__main__":
    main()
