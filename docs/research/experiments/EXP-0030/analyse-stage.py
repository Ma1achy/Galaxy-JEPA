"""Compare horizontal structure in fixed native linear camera controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def structural_power(image):
    height, width = image.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(height), np.fft.fftfreq(width), indexing="ij")
    radial = np.hypot(fx, fy)
    usable = (radial >= 1 / 48) & (radial <= 1 / 6)
    along_rows = usable & (np.abs(fy) >= 2 * np.abs(fx))
    along_columns = usable & (np.abs(fx) >= 2 * np.abs(fy))
    window = np.hanning(height)[:, None] * np.hanning(width)[None, :]
    power = np.abs(np.fft.fft2(window * (image - image.mean()))) ** 2
    y_power, x_power = power[along_rows].mean(), power[along_columns].mean()
    return {
        "row_variation": float(y_power / window.sum() ** 2),
        "column_variation": float(x_power / window.sum() ** 2),
        "row_to_column": float(y_power / x_power) if x_power > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    root = args.capture
    manifest = json.loads((root / "ablation.json").read_text())
    height, width = manifest["height"], manifest["width"]
    assert (height, width) == (540, 960)
    results, planes = {}, {}
    for item in manifest["results"]:
        f = root / item["name"]
        raw = f.read_bytes()
        shape = item["shape"]
        assert shape == [3, height, width]
        bands = np.frombuffer(raw, dtype="<f4").reshape(shape)
        assert np.all(np.isfinite(bands))
        # The unweighted sum of channels is a structural diagnostic, not photometry.
        image = bands.sum(axis=0, dtype=np.float64)
        results[item["name"]] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "band_sum": bands.sum(axis=(1, 2), dtype=np.float64).tolist(),
            "display_midplane_crop": structural_power(image[222:350, 96:864]),
            "display_offplane_crop": structural_power(image[70:198, 96:864]),
        }
        if item["view_id"] in ("s1_distant_incl48", "return_external"):
            planes[item["view_id"], item["enableDust"], item["stage"]] = bands

    revisit = {}
    for enabled in (True, False):
        for stage in ("raster", "scene"):
            first = planes["s1_distant_incl48", enabled, stage]
            last = planes["return_external", enabled, stage]
            denom = np.abs(first).sum(dtype=np.float64)
            revisit[f"{enabled}/{stage}"] = {
                "exact": bool(np.array_equal(first, last)),
                "relative_l1": (float(np.abs(first - last).sum(dtype=np.float64) / denom)
                                if denom > 0 else None),
            }
    print(json.dumps({"captures": results, "return_to_external": revisit}, indent=2))


if __name__ == "__main__":
    main()
