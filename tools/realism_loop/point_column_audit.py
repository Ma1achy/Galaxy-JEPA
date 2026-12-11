"""Compare manufactured WebGPU point-source transmission with native Gaussian columns."""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .gaussian_transport_reference import gaussian_ray_optical_depth


def audit_point_columns(report: dict) -> dict:
    """Use packed scene values and exact observer-side integrals as the reference."""
    records = []
    groups = {}
    for row in report["cases"]:
        optical_depth_v = 0.0
        for cloud in row["materials"]:
            tau_v0 = struct.unpack("<e", cloud["tauV0Bits"].to_bytes(2, "little"))[0]
            scale = np.asarray(cloud["scale"])
            extinction = tau_v0 / (math.sqrt(2 * math.pi) * scale.min())
            optical_depth_v += float(gaussian_ray_optical_depth(
                np.asarray(row["position"]),
                np.asarray(row["towardObserver"]),
                np.asarray(cloud["centre"]),
                scale,
                Rotation.from_quat(cloud["quaternion"]).as_matrix(),
                extinction,
                stop=math.inf if row.get("rayStop") is None else row["rayStop"],
            ))

        expected = np.exp(-optical_depth_v * np.asarray(report["kExt"]))
        clear = np.asarray(row["clear"])
        forward = np.asarray(row["forward"]) / clear
        reversed_ = np.asarray(row["reversed"]) / clear
        error = np.maximum(np.abs(forward - expected), np.abs(reversed_ - expected))
        order_delta = np.abs(forward - reversed_)
        key = f"{row['view']}/{row['scene']}"
        groups.setdefault(key, []).append((error, order_delta))
        records.append({
            "view": row["view"], "scene": row["scene"], "depth": row["depth"],
            "opticalDepthV": optical_depth_v, "expected": expected.tolist(),
            "forward": forward.tolist(), "reversed": reversed_.tolist(),
        })

    def summarize(rows: list) -> dict:
        errors, order = np.asarray(rows).transpose(1, 0, 2)
        return {
            "meanAbsoluteError": errors.mean(axis=0).tolist(),
            "maxAbsoluteError": errors.max(axis=0).tolist(),
            "maxOrderDelta": order.max(axis=0).tolist(),
        }

    return {
        "rasterMode": report["rasterMode"], "bands": report["bands"], "caseCount": len(records),
        "overall": summarize([row for group in groups.values() for row in group]),
        "byViewAndScene": {key: summarize(rows) for key, rows in groups.items()},
        "cases": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.measurement.read_text())
    args.output.write_text(json.dumps(audit_point_columns(report), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
