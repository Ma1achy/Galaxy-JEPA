"""Replay the registered nebular-band builder between runtime redshift knots."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np


BANDS = ("hst.wfc3.f657n", "hst.wfc3.f555w", "hst.acs.f814w", "sdss.r")
Z_TEST = (0.0, 0.005, 0.01, 0.015, 0.020, 0.02203, 0.023, 0.024, 0.025, 0.030)
TRACKED_HASH = "c005ee1b0eb39f9650858ef25a69a2089bfee5932c2f1e9bb9e7ebba38d1f5a3"
SOURCE_HASH = "652d75ff4f51c1b4f55ef962ee77505a7160f2170e3a776ece3b5d455ea10d58"


def read_json(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SED source hash for {path}")
    return json.loads(data)


def response(profile_dir, band):
    name = band["svo_filter_id"].replace("/", "__") + ".xml"
    raw = (profile_dir / name).read_bytes()
    if sha256(raw).hexdigest() != band["svo_xml_sha256"]:
        raise ValueError(f"Wrong throughput profile {name}")
    table = ET.fromstring(raw)
    points = np.array(sorted(
        (float(row[0].text), float(row[1].text)) for row in table.iter("TR")
    ))
    wavelengths, efficiency = points.T
    if np.any(np.diff(wavelengths) <= 0) or not np.all(efficiency >= 0):
        raise ValueError(f"Invalid throughput profile {name}")
    return wavelengths, efficiency


def linear_at(z, knots, values):
    hi = int(np.clip(np.searchsorted(knots, z), 1, len(knots) - 1))
    lo = hi - 1
    t = (z - knots[lo]) / (knots[hi] - knots[lo])
    return (1 - t) * values[lo] + t * values[hi]


def run(args):
    sys.path.insert(0, str(args.repo / "tools"))
    from fix_sed_nebular_band_integrals import (
        build_highres_nebular_grid,
        integrate_band_union_grid,
    )
    runtime = read_json(args.repo / "configs/spectra/default_sed_v2.json", TRACKED_HASH)
    read_json(args.repo / "web/src/photometric/default_sed_v2.json", TRACKED_HASH)
    pre = read_json(args.pre_fix, SOURCE_HASH)
    knots = np.array(runtime["grids"]["redshift_z"])
    metallicity = np.array(runtime["grids"]["log10_z_solar"])
    log_age = np.array(runtime["grids"]["log10_age_yr"])
    iz, ia = np.abs(metallicity).argmin(), np.abs(log_age - 6.0).argmin()
    if (metallicity[iz], log_age[ia]) != (0.0, 6.0):
        raise ValueError("Missing registered solar one-Myr template")
    native = np.asarray(pre["scrubber"]["star_neb_delta"], dtype=np.float64)
    wave_rest, fnu_rest = build_highres_nebular_grid(
        np.geomspace(0.098, 1020.0, 257), native, metallicity
    )
    output = {"pre_fix_sha256": SOURCE_HASH, "runtime_sha256": TRACKED_HASH,
              "redshift_knots": knots.tolist(),
              "template": {"log_metallicity_solar": float(metallicity[iz]),
                           "log_age_yr": float(log_age[ia])}, "bands": {}}
    curves = {}
    z_curve = np.linspace(0, 0.04, 241)
    for bid in BANDS:
        band = runtime["bands"][bid]
        wave, transmission = response(args.profiles, band)
        data = np.array(band["star_neb_delta_by_z"])

        def exact(z):
            return np.maximum(0, integrate_band_union_grid(
                wave_rest, fnu_rest, wave * 1e-4, transmission,
                redshift_z=z, detector_type=band["detector_type"],
            ))

        checked = np.array([exact(z) for z in knots])
        worst = float(np.max(np.abs(data - checked)))
        if worst > 5.1e-7:
            raise ValueError(f"Builder endpoints disagree for {bid}: {worst}")
        rows = []
        for z in Z_TEST:
            table = linear_at(z, knots, data)
            ref = exact(z)
            delta = table - ref
            count_positive = int(np.count_nonzero(ref > 1e-6))
            rows.append({
                "z": z, "reference": float(ref[iz, ia]), "runtime": float(table[iz, ia]),
                "runtime_to_reference": float(table[iz, ia] / ref[iz, ia])
                if ref[iz, ia] > 1e-6 else None,
                "max_abs_error_all_110_rows": float(np.max(np.abs(delta))),
                "positive_reference_rows": count_positive,
            })
        output["bands"][bid] = {"profile_sha256": band["svo_xml_sha256"],
                                "max_knot_abs_error": worst, "sampled": rows}
        curves[bid] = ([float(exact(z)[iz, ia]) for z in z_curve],
                       [float(linear_at(z, knots, data)[iz, ia]) for z in z_curve])
        if bid == BANDS[0]:
            peak = float(transmission.max())
            samples = {
                "rest_H_alpha": 6562.8,
                "MUSE_in_window_peak_air_A": 6703.72265625,
                "MUSE_local_peak_air_A": 6702.47265625,
                "systemic_H_alpha_at_z_0p02203_A": 6562.8 * 1.02203,
            }
            output["f657n_profile_diagnostics"] = {
                "peak_nominal_transmission": peak,
                "wave_support_A": [float(wave[0]), float(wave[-1])],
                "transmission_relative_to_profile_peak":
                    {key: [float(np.interp(wl + shift, wave, transmission,
                                           left=0.0, right=0.0) / peak)
                           for shift in (0.0, 2.0)] for key, wl in samples.items()},
                "wavelength_shift_sensitivity_A": [0.0, 2.0],
            }
    if args.figure:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(9, 6.0), layout="constrained")
        for axis, (bid, (ref, table)) in zip(axes.flat, curves.items(), strict=True):
            axis.plot(z_curve, ref, label="Direct integration", color="#126c74")
            axis.plot(z_curve, table, "--", label="Runtime interpolation", color="#bd5230")
            axis.axvline(0.02203, color="#536173", ls=":", alpha=0.8)
            axis.set(xlabel="Redshift", ylabel="Nebular template coefficient", title=bid)
        axes[0, 0].legend(loc="best")
        fig.suptitle("Solar-metallicity, 1 Myr nebular template")
        fig.savefig(args.figure, dpi=140)
        plt.close(fig)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("pre_fix", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("--figure", type=Path)
    print(json.dumps(run(parser.parse_args()), indent=2, allow_nan=False))
