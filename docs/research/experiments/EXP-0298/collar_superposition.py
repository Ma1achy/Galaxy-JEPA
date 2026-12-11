"""Exploratory linear-intensity check at the frozen EXP-0298 collar."""

import argparse
import json
from pathlib import Path

import numpy as np

from analyse import contrast, frozen_geometry, gates, pressure_mask, read, sample, strict_footprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.capture / "result.json").read_text())
    if not meta["runnerComplete"] or meta.get("fatal") or meta["errors"]:
        raise ValueError("Incomplete native sequence")
    here = Path(__file__).parent
    layout = json.loads((here / "layout-448.json").read_text())
    plan = json.loads((here / "prospective.json").read_text())
    size = meta["size"]
    crop = plan["fixed_crop_for_collar_sidebands"]
    frames = {frame["tag"]: frame for frame in meta["frames"]}
    checks, exact = gates(args.capture, frames, size, crop, meta["adapterCaps"]["nativePairs"])
    tiles = sorted(set().union(*(set(pair["pressure_union"]) for pair in checks.values())))
    _, rays, _, _, collar = frozen_geometry(layout, plan)
    if not exact or not strict_footprint(pressure_mask(size, tiles), collar).all():
        raise ValueError("Rejected repeat or fixed collar coverage")
    off, relocated_dust, relocated_emitters, combined = [
        np.stack([sample(band, collar) for band in read(args.capture, frames[mode], "raster", size, crop)])
        for mode in ("off", "dust-only", "emitters", "combined")
    ]
    expected = relocated_dust + relocated_emitters - off
    report = {"fixed_rays": len(rays), "excluded_tiles": tiles, "contrast_check": {}}
    for band, legacy, predicted, actual in zip(
        ("F814W", "F657N", "F555W"), off, expected, combined,
    ):
        floor = max(float(np.median(legacy[legacy > 0])) * 1e-6, 1e-30)

        def log_profile(field):
            return np.median(np.log(np.maximum(field, floor)), axis=1)

        change = log_profile(actual) - log_profile(legacy)
        report["contrast_check"][band] = {
            "actual_combined": contrast(log_profile(actual)),
            "linear_intensity_prediction": contrast(log_profile(predicted)),
            "actual_minus_linear_prediction": contrast(log_profile(actual)) - contrast(log_profile(predicted)),
            "unclamped_nonpositive_prediction_count": int(np.count_nonzero(predicted <= 0)),
            "relative_l1_unclamped_prediction": float(np.sum(np.abs(actual - predicted)) / np.sum(np.abs(actual))),
            "central_ring_median_log_change": float(change[:3].mean()),
            "inner_shoulder_median_log_change": float(change[3:6].mean()),
            "outer_shoulder_median_log_change": float(change[6:].mean()),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
