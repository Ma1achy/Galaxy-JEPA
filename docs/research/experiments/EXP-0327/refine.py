"""Build a bounded F657N-only nebular redshift refinement prototype."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np


SIDECAR_VERSION = "f657n-nebular-redshift-v1"
BAND = "hst.wfc3.f657n"
STEP = 0.000025
CALIBRATION_GOAL = 0.003
VALIDATION_LIMIT = 0.005
FLOOR = 1e-5


def interpolation(z, x, tables):
    hi = np.clip(np.searchsorted(x, z, side="right"), 1, len(x) - 1)
    lo = hi - 1
    share = ((z - x[lo]) / (x[hi] - x[lo]))[:, None, None]
    return (1.0 - share) * tables[lo] + share * tables[hi]


def discrepancy(pred, ref):
    return np.abs(pred - ref) / np.maximum(FLOOR / CALIBRATION_GOAL, ref)


def generate(args):
    sys.path.insert(0, str(args.witness))
    from audit import TRACKED_HASH, SOURCE_HASH, read_json, response

    sys.path.insert(0, str(args.repo / "tools"))
    from fix_sed_nebular_band_integrals import (
        build_highres_nebular_grid,
        integrate_band_union_grid,
    )
    current = read_json(args.repo / "configs/spectra/default_sed_v2.json", TRACKED_HASH)
    older = read_json(args.template, SOURCE_HASH)
    raw = np.asarray(older["scrubber"]["star_neb_delta"], dtype=np.float64)
    metallicity = np.asarray(current["grids"]["log10_z_solar"], dtype=np.float64)
    wave_rest, fnu_rest = build_highres_nebular_grid(
        np.geomspace(0.098, 1020.0, 257), raw, metallicity
    )
    band = current["bands"][BAND]
    wave, trans = response(args.profiles, band)
    wave_um = wave * 1e-4

    def refracted(z):
        return np.maximum(0, integrate_band_union_grid(
            wave_rest, fnu_rest, wave_um, trans, redshift_z=float(z),
            detector_type=band["detector_type"],
        ))

    calibration = np.linspace(0, 0.05, 2001)
    validation = (calibration[1:] + calibration[:-1]) / 2
    assert np.isclose(calibration[1], STEP)
    reference = np.array([refracted(z) for z in calibration])
    indices = [0, 1000, len(calibration) - 1]
    values = np.round(reference, 6)
    coarse = np.array(band["star_neb_delta_by_z"][:3])
    np.testing.assert_array_equal(values[indices], coarse)

    while True:
        fitted = interpolation(calibration, calibration[indices], values[indices])
        score = discrepancy(fitted, reference).max(axis=(1, 2))
        at = int(score.argmax())
        if score[at] <= CALIBRATION_GOAL:
            break
        if at in indices:
            raise ValueError("Knot rounding cannot meet the calibration criterion")
        indices.append(at)
        indices.sort()

    knots, tables = calibration[indices], values[indices]
    holdout = np.array([refracted(z) for z in validation])
    fitted = interpolation(validation, knots, tables)
    coarse_fitted = interpolation(validation, np.array([0, 0.025, 0.05]), coarse)
    worst = float(discrepancy(fitted, holdout).max())
    if worst > VALIDATION_LIMIT:
        raise ValueError(f"Independent midpoint validation failed: {worst}")
    payload = {"schema_version": SIDECAR_VERSION, "band": BAND,
               "runtime_base_sha256": TRACKED_HASH, "template_source_sha256": SOURCE_HASH,
               "filter_sha256": band["svo_xml_sha256"], "redshift_z": knots.tolist(),
               "star_neb_delta_by_z": tables.tolist()}
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps({
        "band": BAND, "range_z": [0.0, 0.05],
        "calibration_redshifts": len(calibration),
        "held_midpoints": len(validation), "rows_per_redshift": 110,
        "knots": len(indices), "sidecar_bytes": args.output.stat().st_size,
        "old_max_abs_held_error": float(np.abs(coarse_fitted-holdout).max()),
        "new_max_abs_held_error": float(np.abs(fitted-holdout).max()),
        "new_max_scaled_held_error": worst,
        "new_max_scaled_calibration_error": float(score.max()),
        "all_original_overlap_knots_bitwise_equal": True,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("witness", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("profiles", type=Path)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args())
