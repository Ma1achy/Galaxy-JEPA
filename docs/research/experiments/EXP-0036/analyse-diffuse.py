"""Same-membership foreground transmission and diffuse profile statistics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CROPS = {"midplane": (slice(222, 350), slice(96, 864)), "offplane": (slice(70, 198), slice(96, 864))}
GROUPS = ["full", "compact_stellar", "diffuse_stellar", "material", "inscatter",
          "diffuse_before_foreground", "diffuse_weighted_foreground_tau_v"]


def relative_l1(reference, actual):
    denominator = np.abs(reference).sum(dtype=np.float64)
    return float(np.abs(actual.astype(np.float64) - reference).sum() / denominator) if denominator else None


def directional(image):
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
    return dict(row_power=row_power, column_power=column_power,
                row_to_column=row_power / column_power if column_power > 0 else None)


def profile(image, y_start):
    rows = image.sum(axis=1, dtype=np.float64)
    total = float(rows.sum())
    if total <= 0:
        return None
    edges = np.arange(len(rows) + 1, dtype=np.float64) + y_start
    centres = edges[:-1] + .5
    cdf = np.r_[0., np.cumsum(rows)] / total
    p16, median, p84 = np.interp([.16, .5, .84], cdf, edges)
    mean = rows @ centres / total
    return dict(flux=total, row_y_median_px=float(median), width_central68_px=float(p84-p16),
                rms_about_mean_px=float(np.sqrt(rows @ ((centres - mean) ** 2) / total)), **directional(image))


def tau_stats(incident, observed, weighted_tau, cumulative_tau, k_ext):
    incident = incident.astype(np.float64)
    observed = observed.astype(np.float64)
    weight = incident.sum(axis=(1, 2))
    measured = observed.sum(axis=(1, 2)) / weight
    raw_tau_v = weighted_tau.sum(axis=(1, 2), dtype=np.float64) / weight
    integrated_tau_v = -np.log(np.maximum(measured, 1e-30)) / k_ext
    median_by_band, row_tau_profiles = [], []
    for e, a, k in zip(incident, observed, k_ext, strict=True):
        mask = e > 0
        eff = -np.log(np.clip(a[mask] / e[mask], 1e-30, 1)) / k
        sort = np.argsort(eff)
        cumulative = np.cumsum(e[mask][sort])
        median_by_band.append(float(np.interp(.5 * cumulative[-1], cumulative, eff[sort])))
        row_e, row_a = e.sum(axis=1), a.sum(axis=1)
        row_eff = -np.log(np.clip(row_a / np.maximum(row_e, 1e-30), 1e-30, 1)) / k
        row_tau_profiles.append([float(v) if supply > 0 else None for v, supply in zip(row_eff, row_e, strict=True)])
    return dict(flux_transmission=measured.tolist(), effective_aperture_tau_v=integrated_tau_v.tolist(),
                emission_weighted_mean_foreground_tau_v=raw_tau_v.tolist(),
                emission_weighted_median_pixel_effective_tau_v=median_by_band,
                row_effective_tau_v=row_tau_profiles,
                raster_cumulative_tau_v_quantiles=np.quantile(cumulative_tau, [.05, .5, .95]).tolist(),
                max_pixel_excess_above_emitted=float((observed - incident).max()))


def analyse(root):
    manifest = json.loads((root / "ablation.json").read_text())
    if manifest["groups"] != GROUPS or (manifest["width"], manifest["height"]) != (960, 540):
        raise ValueError("Unexpected diffuse diagnostic geometry")
    k_ext = np.asarray(manifest["setup"]["kExt"], dtype=np.float64)
    grouped, digests = {}, {}
    for item in manifest["results"]:
        name = item["filename"]
        data = (root / name).read_bytes()
        raster = np.frombuffer(data, dtype="<f4").reshape(item["shape"])
        if not np.isfinite(raster).all():
            raise ValueError(f"Nonfinite raster in {name}")
        grouped.setdefault((item["view_id"], item["enableDust"]), {})[item["key"]] = raster
        digests[name] = hashlib.sha256(data).hexdigest()

    result, pre_emission = {}, {}
    for (view, dust), arrays in grouped.items():
        full, compact, attenuated, material, scatter, incident, weighted_tau = (
            arrays["components"][:-1].reshape(len(GROUPS), 3, 540, 960)
        )
        cumulative_tau = arrays["components"][-1]
        transparent_error = None
        if not dust:
            np.testing.assert_array_equal(cumulative_tau, 0)
            np.testing.assert_array_equal(weighted_tau, 0)
            transparent_error = relative_l1(incident, attenuated)
            if transparent_error > 2e-6:
                raise ValueError(f"Transparent diffuse limit drift: {transparent_error}")
        reconstruction = np.sum([compact, attenuated, material, scatter], axis=0, dtype=np.float64)
        pre_emission[view, dust] = incident
        key = f"{view}/{'dust' if dust else 'clear'}"
        result[key] = dict(raster_before_after_relative_l1=relative_l1(arrays["before"], arrays["after"]),
                           raster_before_total_relative_l1=relative_l1(arrays["before"], full),
                           raster_after_total_relative_l1=relative_l1(arrays["after"], full),
                           same_dispatch_closure_relative_l1=relative_l1(full, reconstruction),
                           transparent_diffuse_relative_l1=transparent_error, crops={})
        for crop_name, (ys, xs) in CROPS.items():
            before, after = incident[:, ys, xs], attenuated[:, ys, xs]
            bolometric_display = {"before": before.sum(axis=0, dtype=np.float64),
                                  "after": after.sum(axis=0, dtype=np.float64)}
            result[key]["crops"][crop_name] = {
                "display_sum": {name: profile(im, ys.start) for name, im in bolometric_display.items()},
                "per_band_before": [profile(im, ys.start) for im in before],
                "per_band_after": [profile(im, ys.start) for im in after],
                "opacity": tau_stats(before, after, weighted_tau[:, ys, xs], cumulative_tau[ys, xs], k_ext),
            }
    for view, _ in grouped:
        selected_dust, selected_clear = pre_emission[view, True], pre_emission[view, False]
        result[f"{view}/dust"]["admitted_emission_vs_clear"] = {
            "full_relative_L1_to_clear": relative_l1(selected_clear, selected_dust),
            "crops_relative_L1_to_clear": {
                name: relative_l1(selected_clear[:, ys, xs], selected_dust[:, ys, xs])
                for name, (ys, xs) in CROPS.items()
            },
            "band_sum_ratio_to_clear": (selected_dust.sum(axis=(1, 2), dtype=np.float64)
                                        / selected_clear.sum(axis=(1, 2), dtype=np.float64)).tolist(),
        }
    return {"schema_version": 1, "kExt": k_ext.tolist(), "bands": manifest["setup"]["obs"]["bandIds"],
            "image_sha256": digests, "captures": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(analyse(args.capture), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
