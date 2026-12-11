"""Finite column test over actual packed LOD readbacks."""
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import unpack_from
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from tools.realism_loop.gaussian_transport_reference import gaussian_ray_optical_depth

root = Path(sys.argv[1])
table_path = Path(sys.argv[2])
table = json.loads(table_path.read_bytes())
bands = ["galex.fuv", "sdss.g", "jwst.miri.f770w"]
k_ext = np.array([table["bands"][key]["k_ext_by_z"][0] for key in bands])


def read(name):
    contents = (root / name).read_bytes()
    assert sha256(contents).hexdigest() == hashes[name]
    return contents


def gaussian(contents, index):
    raw = unpack_from("<3fI4f4ff4eI", contents, 64 * index)
    pos = np.array(raw[:3])
    scale = np.array(raw[4:7])
    orientation = Rotation.from_quat(raw[8:12]).as_matrix()
    tau = float(raw[15])
    return pos, scale, orientation, tau


def ray_column(record, origins, direction, limit):
    pos, scale, basis, tau = record
    normalization = tau / (math.sqrt(2 * math.pi) * scale.min())
    return gaussian_ray_optical_depth(origins, direction, pos, scale, basis, normalization, 0, limit)


def compare(parent, children):
    pos, axes, basis, _ = parent
    covariance = (basis * axes**2) @ basis.T
    local_dirs = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.], [1., -2., .5]])
    results = []
    for axis, local_direction in enumerate(local_dirs):
        for sign in [-1, 1]:
            direction = sign * basis @ local_direction / np.linalg.norm(local_direction)
            least_aligned = np.eye(3)[np.argmin(np.abs(direction))]
            first = np.cross(direction, least_aligned)
            first /= np.linalg.norm(first)
            second = np.cross(direction, first)
            relative_scale = 1 / np.linalg.norm((direction @ basis) / axes)
            radius_a = math.sqrt(first @ covariance @ first)
            radius_b = math.sqrt(second @ covariance @ second)
            distances = np.arange(-2, 2.01, .5)
            grid_a, grid_b = np.meshgrid(distances, distances, indexing="ij")
            offsets = grid_a.ravel()[:, None] * first * radius_a + grid_b.ravel()[:, None] * second * radius_b
            start = 8 * max(axes)
            origins = pos + offsets - direction * start
            for depth in [-1., -.5, 0., .5, 1., None]:
                limit = 2 * start if depth is None else start + depth * relative_scale
                baseline = ray_column(parent, origins, direction, limit)
                refined = sum(ray_column(child, origins, direction, limit) for child in children)
                for weight in [.5, 1.]:
                    opacity = (1 - weight) * baseline + weight * refined
                    transmission_a = np.exp(-baseline[:, None] * k_ext)
                    transmission_b = np.exp(-opacity[:, None] * k_ext)
                    delta = abs(transmission_a - transmission_b)
                    results.append({
                        "direction": axis, "sign": sign, "depth_parent_ray_sigma": depth, "refinement_weight": weight,
                        "mean_abs_tau_error": float(np.mean(abs(opacity - baseline))),
                        "worst_abs_tau_error": float(np.max(abs(opacity - baseline))),
                        "mean_abs_transmission_by_band": delta.mean(axis=0).tolist(),
                        "max_abs_transmission_by_band": delta.max(axis=0).tolist(),
                        "centre_tau_parent_refined": [float(baseline[40]), float(opacity[40])],
                    })
    return results


hashes = {name: digest for digest, name in (row.split() for row in (root / "raw.sha256").read_text().splitlines())}
setup = json.loads((root / "fixtures.json").read_text())
baselines = read("splats.bin")
products = {name: read(f"output/{name}-a.bin") for name in ("stock", "overlay")}
result = {}
for fixture in setup["rows"]:
    parent = gaussian(baselines, fixture["index"])
    if parent[3] == 0:
        continue
    cases = {}
    for name, payload in products.items():
        assert payload[64*fixture["index"]:64*(fixture["index"]+1)] == baselines[64*fixture["index"]:64*(fixture["index"]+1)]
        children = [
            gaussian(payload, setup["nBase"] + (fixture["slotBase"] + child) % setup["capacity"])
            for child in range(4)
        ]
        cases[name] = compare(parent, children)
    result[fixture["name"]] = cases
print(json.dumps({
    "bands": bands, "band_coefficients": k_ext.tolist(),
    "sed_sha256": sha256(table_path.read_bytes()).hexdigest(), "ray_count_per_row": 81,
    "products": result,
}, indent=2, allow_nan=False))
