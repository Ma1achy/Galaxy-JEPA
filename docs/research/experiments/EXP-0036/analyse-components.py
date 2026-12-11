"""Same-dispatch raster component attribution for the EXP-0030 S5 crops."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CROPS = {"midplane": (slice(222, 350), slice(96, 864)), "offplane": (slice(70, 198), slice(96, 864))}


def structural_power(image):
    height, width = image.shape
    fy, fx = np.meshgrid(np.fft.fftfreq(height), np.fft.fftfreq(width), indexing="ij")
    radial = np.hypot(fx, fy)
    usable = (radial >= 1 / 48) & (radial <= 1 / 6)
    rows = usable & (np.abs(fy) >= 2 * np.abs(fx))
    columns = usable & (np.abs(fx) >= 2 * np.abs(fy))
    window = np.hanning(height)[:, None] * np.hanning(width)[None, :]
    power = np.abs(np.fft.fft2(window * (image - image.mean()))) ** 2
    row_power = float(power[rows].mean() / window.sum() ** 2)
    column_power = float(power[columns].mean() / window.sum() ** 2)
    return {
        "row_variation": row_power,
        "column_variation": column_power,
        "row_to_column": row_power / column_power if column_power > 0 else None,
    }


def stats(bands):
    image = bands.sum(axis=0, dtype=np.float64)
    return {
        "band_sum": bands.sum(axis=(1, 2), dtype=np.float64).tolist(),
        "crops": {name: structural_power(image[roi]) for name, roi in CROPS.items()},
    }


def relative_l1(reference, sample):
    denominator = np.abs(reference).sum(dtype=np.float64)
    return float(np.abs(sample.astype(np.float64) - reference).sum() / denominator) if denominator else None


def compare_capture(groups, packed, before, after, enable_dust):
    height, width = packed.shape[1:]
    processed = packed[:-1].reshape(len(groups), 3, height, width)
    total, contributions = processed[0], processed[1:]
    reconstruction = contributions.sum(axis=0, dtype=np.float64)
    tau_v = packed[-1]
    if not enable_dust:
        np.testing.assert_array_equal(tau_v, 0)
    np.testing.assert_array_less(-1e-7, tau_v)
    closure = relative_l1(total, reconstruction)
    if closure is None:
        raise ValueError("The full raster is empty")
    metrics = {group: stats(planes) for group, planes in zip(groups, processed, strict=True)}
    metrics["reconstructed"] = stats(reconstruction)
    for index, name in enumerate(groups[1:]):
        metrics[f"without_{name}"] = stats(reconstruction - contributions[index])
    return {
        "closure_relative_L1": closure,
        "closure_within_1e-4": closure <= 1e-4,
        "closure_midplane_relative_L1": relative_l1(total[:, 222:350, 96:864], reconstruction[:, 222:350, 96:864]),
        "closure_signed_band_fraction": ((reconstruction - total).sum(axis=(1, 2))
                                         / total.sum(axis=(1, 2), dtype=np.float64)).tolist(),
        "closure_max_abs_flux": float(np.abs(reconstruction - total).max()),
        "raster_before_after_relative_L1": relative_l1(before, after),
        "raster_before_components_full_relative_L1": relative_l1(before, total),
        "raster_after_components_full_relative_L1": relative_l1(after, total),
        "tau_v_nonzero_fraction": float(np.mean(tau_v > 0)),
        "tau_v_median": float(np.median(tau_v)),
        "tau_v_max": float(np.max(tau_v)),
        "metrics": metrics,
    }


def analyse(root):
    manifest = json.loads((root / "ablation.json").read_text())
    height, width = manifest["height"], manifest["width"]
    if (height, width) != (540, 960):
        raise ValueError("The EXP-0030 diagnostic crops require a 960x540 raster")
    groups = manifest["groups"]
    if groups != ["full", "compact_stellar", "diffuse_stellar", "material", "inscatter"]:
        raise ValueError("Unexpected component packing")
    volumes, digests = {}, {}
    for item in manifest["results"]:
        name = item["filename"]
        blob = (root / name).read_bytes()
        plane = np.frombuffer(blob, dtype="<f4").reshape(item["shape"])
        if not np.all(np.isfinite(plane)):
            raise ValueError(f"Nonfinite raster in {name}")
        volumes.setdefault((item["view_id"], item["enableDust"]), {})[item["key"]] = plane
        digests[name] = hashlib.sha256(blob).hexdigest()
    result = {}
    for (view, enable_dust), data in volumes.items():
        key = f"{view}/{'dust' if enable_dust else 'clear'}"
        result[key] = compare_capture(groups, data["components"], data["before"], data["after"], enable_dust)
    return {"schema_version": 1, "image_sha256": digests, "captures": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyse(args.capture), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
