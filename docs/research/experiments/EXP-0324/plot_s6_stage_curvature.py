"""Display pressure-free signed stage differences from the exact stock witness."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import SymLogNorm
import matplotlib.pyplot as plt
import numpy as np


def plot(args):
    sys.path.insert(0, str(args.packet))
    from verify_geometry import bands, bitmap, load_frame, pressure_free

    raw = (args.capture / "result.json").read_bytes()
    manifest = json.loads(raw)
    if not manifest["runnerComplete"] or manifest["errors"]:
        raise ValueError("Incomplete native witness")
    frames = {row["index"]: load_frame(args.capture, row, 256, 144) for row in manifest["frames"]}
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.8), layout="constrained")
    norms = SymLogNorm(linthresh=.03, vmin=-14, vmax=14)
    colors = plt.get_cmap("RdBu_r").with_extremes(bad="#d7dce1")
    results = []
    for axes_row, centre in zip(axes, (15, 33), strict=True):
        poses = range(centre - 1, centre + 2)
        keep = bitmap(pressure_free([frames[i] for i in (*poses, *(89-j for j in poses))]))
        a, b, c = [bands(frames[i]) for i in poses]
        scene, raster = [(a[key] - 2*b[key] + c[key]).sum(axis=0) for key in ("scene", "clamped_fg")]
        residual = scene-raster
        panels = [scene, raster, residual]
        titles = ["Composed scene", "Foreground raster", "Scene minus raster"]
        for axis, panel, title in zip(axes_row, panels, titles, strict=True):
            handle = axis.imshow(np.ma.array(panel, mask=~keep), cmap=colors, norm=norms,
                                 interpolation="nearest", origin="upper")
            axis.set_title(f"Frame {centre} · {title}", fontsize=9)
            axis.set_axis_off()
        values = np.abs(residual[keep])
        top = np.argsort(-values, kind="stable")
        largest = np.argwhere(keep)[top[0]]
        results.append({
            "centre": centre, "strict_pixels": int(keep.sum()),
            "signed_total_residual": float(residual[keep].sum()),
            "absolute_total_residual": float(values.sum()),
            "fraction_absolute_residual_in_top_100": float(values[top[:100]].sum() / values.sum()),
            "largest_pixel_xy": [int(largest[1]), int(largest[0])],
            "largest_pixel_signed": float(residual[tuple(largest)]),
        })
    fig.suptitle("S6 signed flux curvature on common unthinned support")
    fig.colorbar(handle, ax=axes, shrink=.86, label="Sum over three native linear bands")
    fig.savefig(args.figure, dpi=160)
    print(json.dumps({"receipt_sha256": sha256(raw).hexdigest(), "windows": results}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packet", "capture", "figure"):
        parser.add_argument(name, type=Path)
    plot(parser.parse_args())
