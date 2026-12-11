"""Independently repeat the held phase/profile budget screen with frozen policies."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import scipy

from moments import WAVELENGTHS, measured, phase, points, tint_coefficients

HERE = Path(__file__).resolve().parent


def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()


def selected_roots(prior, bank, rule):
    known = {case["source"]["phase_seed"] for case in prior["records"]}
    known.add(rule["excluded_phase_id"])
    permitted = [
        row for row in bank["hii"]
        if row["phaseSeed"] not in known
        and row["slot"] != rule["excluded_slot"]
        and row["detailHalf"] == rule["detail_half"]
    ]
    assert len({row["phaseSeed"] for row in permitted}) == len(permitted)
    salt = rule["phase_hash_salt"]
    return sorted(
        permitted, key=lambda row: sha256(f"{salt}:{row['phaseSeed']}".encode()).digest()
    )[:rule["root_count"]]


def moment_pair(result):
    return np.stack((result["positive_moments"], result["signed_moments"]))


def fp32_bands(moments, tint):
    return np.float32(moments).astype(np.float64) @ tint


def prediction(calibration, knots, size, tint):
    values = np.stack([calibration[float(knot)] for knot in knots])
    flattened = values.reshape(len(knots), -1)
    interpolated = [np.interp(size, knots, column) for column in flattened.T]
    return fp32_bands(np.array(interpolated).reshape(2, 3), tint)


def summarise(rows, policies, primary, threshold):
    result = {}
    for scope in ("in_domain", "tail"):
        subset = [row for row in rows if row["scope"] == scope]
        result[scope] = {}
        for policy in policies:
            result[scope][policy] = {}
            for target in ("assigned", "signed_compatibility"):
                errors = np.abs([row["errors"][policy][target] for row in subset])
                row_idx, band_idx = np.unravel_index(errors.argmax(), errors.shape)
                failed = np.argwhere(errors > threshold)
                result[scope][policy][target] = {
                    "root_profile_cells": len(subset),
                    "primary_cells_pass": int(np.all(errors[:, primary] <= threshold, axis=1).sum()),
                    "all_six_cells_pass": int(np.all(errors <= threshold, axis=1).sum()),
                    "worst_primary": float(errors[:, primary].max()),
                    "worst_all_six": float(errors.max()),
                    "worst_all_six_case": {
                        "slot": subset[row_idx]["slot"],
                        "q8_code": subset[row_idx]["q8_code"],
                        "wavelength_um": float(WAVELENGTHS[band_idx]),
                    },
                    "failed_band_cases": [
                        {
                            "slot": subset[i]["slot"],
                            "q8_code": subset[i]["q8_code"],
                            "wavelength_um": float(WAVELENGTHS[j]),
                            "signed_error": subset[i]["errors"][policy][target][j],
                        }
                        for i, j in failed
                    ],
                }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path, help="EXP-0165 report.json")
    parser.add_argument("bank", type=Path, help="EXP-0150 packed-seeds.json")
    parser.add_argument("texture", type=Path, help="EXP-0150 turbulence.npy")
    args = parser.parse_args()

    spec = json.loads((HERE / "preregister.json").read_text())
    prior = json.loads(args.prior.read_text())
    bank = json.loads(args.bank.read_text())
    texture = np.load(args.texture, allow_pickle=False)
    texture_hash = sha256(texture.tobytes()).hexdigest()
    assert texture_hash == "2d5ae8db6cda60bc856799cf87921531c73612ea3f3380674dd845a26f3f80e1", texture_hash

    roots = selected_roots(prior, bank, spec["selection"])
    frozen = prior["profiles_based_on_shader_transitions"]
    original = prior["profiles_original"]
    size_keys = {
        size: code for codes_key in ("in_domain_held_q8_codes", "tail_check_held_q8_codes")
        for code in spec[codes_key] for size in (code / spec["profile_divisor"],)
    }
    assert set(size_keys).isdisjoint((*frozen, *original, *prior["held_profiles"]))
    for x, code in size_keys.items():
        is_tail = code in spec["tail_check_held_q8_codes"]
        assert is_tail == (x < min(frozen) or x > max(frozen))
    primary = spec["primary_band_indices"]
    assert list(WAVELENGTHS[primary]) == [0.6567, 0.8057]
    cal_spec = spec["calibration_scramble_power_and_seed"]
    val_spec = spec["validation_scramble_power_and_seed"]
    assert len({cal_spec[1], val_spec[1], prior["calibration_qmc"][1], prior["validation_qmc"][1]}) == 4
    cal_points, cal_weight = points(*cal_spec, True)
    val_points, val_weight = points(*val_spec, True)
    tint = tint_coefficients(WAVELENGTHS)
    rows = []
    output_knots = {}

    for root in roots:
        angle = phase(root["phaseSeed"])
        calibration = {
            size: moment_pair(measured(texture, cal_points, cal_weight, angle, size))
            for size in sorted(set((*frozen, *original, *size_keys)))
        }
        output_knots[str(root["slot"])] = {
            str(x): calibration[x].tolist() for x in sorted(set((*frozen, *original)))
        }

        for size, code in size_keys.items():
            held = measured(texture, val_points, val_weight, angle, size)
            actual = moment_pair(held) @ tint
            predicted = {
                "exp0165_frozen_profile_linear": prediction(calibration, frozen, size, tint),
                "exp0165_original_linear": prediction(calibration, original, size, tint),
                "direct_fixed_profile_cpu_control": fp32_bands(calibration[size], tint),
            }
            errors = {}
            for policy, pred in predicted.items():
                assert np.all(actual > 0) and np.all(pred > 0)
                errors[policy] = {
                    "assigned": (actual[0] / pred[0] - 1.0).tolist(),
                    "signed_compatibility": (actual[0] * pred[1] / (pred[0] * actual[1]) - 1.0).tolist(),
                }
            rows.append({
                "slot": root["slot"],
                "phase_id": root["phaseSeed"],
                "q8_code": code,
                "log2_profile": size,
                "scope": "tail" if code in spec["tail_check_held_q8_codes"] else "in_domain",
                "calibration_direct_moments": calibration[size].tolist(),
                "held_moments": moment_pair(held).tolist(),
                "held_negative_sample_fraction": held["negative_sample_fraction"],
                "held_pdr_tau_sha256": held["pdr_tau_sha256"],
                "errors": errors,
            })

    print(json.dumps({
        "program_inputs": {
            "prior_sha256": hash_file(args.prior),
            "bank_sha256": hash_file(args.bank),
            "bank_packed_macro_sha256": bank["macroSha256"],
            "preregister_sha256": hash_file(HERE / "preregister.json"),
            "texture_file_sha256": hash_file(args.texture),
            "texture_data_sha256": texture_hash,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "test_spec": spec,
        "wavelengths_um": WAVELENGTHS.tolist(),
        "roots": roots,
        "frozen_knots": frozen,
        "original_knots": original,
        "knots_by_slot": output_knots,
        "summary": summarise(rows, spec["policies"], primary, spec["one_percent_limit"]),
        "cases": rows,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
