"""Read exact packed DEV placement captures and characterize host-plane geometry."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def quantile(data, fraction):
    return float(np.quantile(data, fraction)) if len(data) else None


def measure(record):
    gas = np.asarray(record["gasState"], dtype=float).reshape(-1, 9)
    selected = np.asarray([p["tracer"] for p in record["packed"]], dtype=int)
    off = np.asarray([p["off"] for p in record["packed"]]).reshape(-1, 3)
    on = np.asarray([p["on"] for p in record["packed"]]).reshape(-1, 3)
    frame = record["physicalFrame"]
    camera = record["camera"]
    assert camera["mode"] == "orbit" and camera["persp"] == 0
    rotation = np.asarray(record["projection"]).reshape(3, 3)[:2]
    scale = record["scale"]
    sizes = np.asarray([camera["width"], camera["height"]])
    cores = np.asarray(frame["cores"])
    projected_cores = (cores - camera["panGal"]) @ rotation.T * scale + sizes / 2 - 0.5

    def host_axes(index, host):
        basis = np.asarray([host["e1"], host["e2"]])
        physical_scale = frame["scale"] * host["rd"]
        planar_to_detector = rotation @ basis.T * scale * physical_scale
        return basis, physical_scale, planar_to_detector

    apertures = []
    for i, host in enumerate(frame["hosts"]):
        _, _, matrix = host_axes(i, host)
        radii = np.unique(gas[gas[:, 0] == i, 1])
        extent = np.linalg.norm(matrix, axis=1) * radii[2] if len(radii) >= 3 else None
        apertures.append(extent)

    hosts = []
    for i, host in enumerate(frame["hosts"]):
        here = np.flatnonzero(gas[:, 0] == i)
        if not len(here):
            hosts.append({"host": i, "identification": ["no gas tracers"]})
            continue
        basis, physical_scale, matrix = host_axes(i, host)
        major, minor = np.linalg.svd(matrix, compute_uv=False)
        ratio = minor / major
        radii = np.unique(gas[here, 1])
        all_gap = np.diff(radii)
        inner_gap = float(all_gap[:2].min() * minor)
        in_frame = bool(np.all(projected_cores[i] - apertures[i] >= -0.5) and
                        np.all(projected_cores[i] + apertures[i] <= sizes - 0.5))
        other = 1 - i
        overlap = (None if apertures[other] is None else
                   bool(np.all(np.abs(projected_cores[i] - projected_cores[other]) <=
                               apertures[i] + apertures[other])))

        def planar(points):
            return np.linalg.norm((points - cores[i]) @ basis.T, axis=1) / physical_scale

        current = planar(gas[:, 4:7])
        scale_drift = np.abs(current[here] - gas[here, 1])
        with_outer = here[gas[here, 3] >= 0]
        ordered = current[gas[with_outer, 3].astype(int)] > current[with_outer]
        inner = gas[with_outer, 1] <= radii[1]
        inner_order = float(ordered[inner].mean())
        chosen = gas[selected, 0] == i
        ids = selected[chosen]
        initial_radius = gas[ids, 1]
        neighbors = gas[ids, 2:4].astype(int)
        defined = neighbors >= 0
        if len(ids):
            assert np.all(gas[neighbors[defined], 0] == i)
        gap_by_neighbor = np.abs(gas[neighbors, 1] - initial_radius[:, None])
        local_gap = np.where(defined, gap_by_neighbor, 0).sum(axis=1) / defined.sum(axis=1)
        assert np.all(local_gap > 0)
        off_radius, on_radius = planar(off[chosen]), planar(on[chosen])
        off_phase = (off_radius - initial_radius) / local_gap
        on_phase = (on_radius - initial_radius) / local_gap
        moved = np.any(on[chosen] != off[chosen], axis=1)
        displacement = np.linalg.norm(on[chosen] - off[chosen], axis=1) / physical_scale
        radial_displacement = (on_radius - off_radius) / local_gap

        def subgroup(mask):
            if not np.any(mask):
                return {"n": 0}

            def stats(phase):
                subset = phase[mask]
                return {
                    "near_parent_fraction": float(np.mean(np.abs(subset) <= 0.1)),
                    "phase_coherence_squared": float(np.abs(np.mean(np.exp(2j * np.pi * subset))) ** 2),
                }

            return {
                "n": int(mask.sum()),
                "moved": int(moved[mask].sum()),
                "median_displacement_rd": quantile(displacement[mask], 0.5),
                "p90_displacement_rd": quantile(displacement[mask], 0.9),
                "median_signed_radial_change_local_gap": quantile(radial_displacement[mask], 0.5),
                "off": stats(off_phase),
                "on": stats(on_phase),
            }

        controls = []
        if not record["geometry"].startswith("nominal"):
            controls.append("lensed display not represented")
        if ratio < 0.25:
            controls.append("axis ratio below quarter")
        if inner_gap < 2:
            controls.append("inner minor-axis gap below two pixels")
        if not in_frame:
            controls.append("first-three-ring ellipse leaves viewport")
        if overlap:
            controls.append("other host inner aperture boxes overlap")
        if inner_order < 0.95:
            controls.append("less than 95 percent of inner gas radial neighbors ordered")
        if not np.any(moved):
            controls.append("no observed source relocation")
        hosts.append({
            "host": i,
            "gas_count": int(len(here)),
            "radii_initial_rd": radii.tolist(),
            "plane_angle_deg": math.degrees(math.acos(min(1, float(ratio)))),
            "projected_disc_axis_ratio": float(ratio),
            "min_inner_gap_minor_px": inner_gap,
            "projected_core_px": projected_cores[i].tolist(),
            "inner_aperture_box_overlaps_other_gas_host": overlap,
            "inner_aperture_in_viewport": in_frame,
            "neighbor_order_fraction": float(ordered.mean()),
            "inner_neighbor_order_fraction": inner_order,
            "p90_parent_radius_drift_rd": quantile(scale_drift, 0.9),
            "identification": controls or ["passes source geometry flags only"],
            "all": subgroup(np.ones(len(ids), dtype=bool)),
            "interior": subgroup((initial_radius > radii[0]) & (initial_radius < radii[-1])),
            "innermost": subgroup(initial_radius == radii[0]),
            "inner_two": subgroup(initial_radius <= radii[1]),
        })
    return {
        "name": record["name"], "seed": record["seed"], "time": record["time"],
        "phase": record["phase"], "stored_step": record["storedStep"],
        "camera_incl_deg": camera["inclDeg"], "geometry": record["geometry"],
        "counts": record["counts"], "ledger": record["ledger"],
        "macro_hashes": record["macroHashes"], "residual": record["residual"], "hosts": hosts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.capture.open() as rows:
        records = [measure(json.loads(line)) for line in rows]
    assert len(records) == len({(row["seed"], row["time"]) for row in records}) == 18
    args.output.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
