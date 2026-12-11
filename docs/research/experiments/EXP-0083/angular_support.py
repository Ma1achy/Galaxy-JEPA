"""Evaluate finite phase and coherent-null sensitivity to wedge orientation."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-0079"))
from compare_source import thin_projection
from finite import displacements, rotate
from phase_scan import DISK_X, PHI, measure


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    with gzip.open(args.input, "rt") as stream:
        rows = json.load(stream)["rows"]

    output = {}
    starts = np.arange(0, 360, 15)
    for label, row in rows.items():
        offsets, gates, _ = displacements(int(label), row)
        weights = np.array([packet["continuum"] for packet in row["packed"]])
        amplitude = np.sqrt(np.sum(weights * offsets**2) / np.sum(weights * gates**2))
        null = (-1 if np.sum(weights * offsets) < 0 else 1) * amplitude * gates
        fields = [
            thin_projection(rotate(row["packed"], shift), 22)[0]["all_diffuse_disc_f814w"]
            for shift in (np.zeros_like(offsets), offsets, null)
        ]
        field, trial, null_field = fields
        flux_ratio = float(np.abs(trial - field).sum() / field.sum())
        rows_by_wedge = {}
        for start_deg in starts:
            excluded = ((np.rad2deg(PHI) - start_deg + 1e-6) % 360) < 54
            mask = np.broadcast_to(~excluded, DISK_X.shape)
            stats = [measure(values, mask, True) for values in (field, trial, null_field)]
            folds = np.array([[fold["coherence"] for fold in out["cross_validated_main_run"]] for out in stats])
            assert folds.shape == (3, 2)
            rows_by_wedge[str(start_deg)] = {
                "coherence": folds.tolist(),
                "phase_support_counts": [out["n_reliable_phase_bins"] for out in stats],
                "held_out_radial_counts": [
                    [fold["n_test_bins"] for fold in out["cross_validated_main_run"]] for out in stats
                ],
                "trial_minus_control": (folds[1] - folds[0]).tolist(),
                "trial_minus_coherent_null": (folds[1] - folds[2]).tolist(),
            }
        output[label] = {
            "polar_sampling_relative_l1": flux_ratio,
            "start_angles": rows_by_wedge,
        }
    print(json.dumps({"wedge_width_deg": 54, "seeds": output}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
