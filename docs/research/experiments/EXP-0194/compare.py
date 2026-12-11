"""Replay two independently diagnosed defects against analytic limits."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.spatial.transform import Rotation

import stock
import emitter
from rotation import rotated_grid

from tools.realism_loop.gaussian_transport_reference import (
    gaussian_ray_optical_depth,
    mixed_emission_transmission,
)

HERE = Path(__file__).resolve().parent


def scene(axes, quat, optical_depth, flags=5):
    values = np.zeros(16, dtype=np.float32)
    words = values.view(np.uint32)
    words[3] = (flags << 14) | (7 << 8) | (1 << 20)
    values[4:7] = axes
    values[8:12] = quat
    values[12] = 1.0
    words[13] = np.asarray([2.0, 0.4], dtype="<f2").view("<u4")[0]
    words[14] = np.asarray([optical_depth, 1.3], dtype="<f2").view("<u4")[0]
    return stock.decode_raw_splat_buffer(values.tobytes())


def compare_columns():
    result = []
    axes = np.array([0.23, 0.12, 0.07])
    cyclic = [2, 0, 1]
    for theta in [0, 45, 90]:
        basis = Rotation.from_euler("y", theta, degrees=True).as_matrix()
        for cells in [64, 128]:
            entry = {"rotation_degrees": theta, "cells_per_axis": cells, "encodings": []}
            for ordered, ordered_basis in [(axes, basis), (axes[cyclic], basis[:, cyclic])]:
                fixture = scene(ordered, Rotation.from_matrix(ordered_basis).as_quat(), 0.6)
                actual_basis = Rotation.from_quat(fixture.quat[0]).as_matrix()
                sigma = fixture.scale[0].astype(float)
                tau = float(fixture.tau_v0[0])
                target_volume = 2 * math.pi * tau * np.prod(sigma) / sigma.min()
                ray = np.eye(3)
                offsets = np.array([[0, 0.017, 0.019], [0.016, 0, 0.018], [0.019, 0.018, 0]])
                origins = offsets - ray
                reference = gaussian_ray_optical_depth(
                    origins, ray, np.zeros(3), sigma, actual_basis,
                    tau / (math.sqrt(2 * math.pi) * sigma.min()), 0, 2,
                )
                row = {"reference_columns": reference.tolist(), "reference_integrated_extinction": target_volume}
                for label, builder in [("stock", stock.build_3d_dust_extinction_grid), ("rotated", rotated_grid)]:
                    grid, *spacing = builder(fixture, cells, cells, cells, 1, 1)
                    optical = [
                        float(stock._integrate_optical_depth_rays(grid, eye[None], d, 1, 1, 2048)[0])
                        for eye, d in zip(origins, ray, strict=True)
                    ]
                    row[label] = {
                        "columns": optical,
                        "integrated_extinction": float(grid.sum(dtype=float) * np.prod(spacing)),
                        "mean_column_error": float(np.mean(np.abs(optical / reference - 1))),
                    }
                entry["encodings"].append(row)
            a, b = entry["encodings"]
            for field in ["reference_columns", "reference_integrated_extinction"]:
                np.testing.assert_allclose(a[field], b[field], atol=3e-8)
            np.testing.assert_allclose(a["rotated"]["columns"], b["rotated"]["columns"], atol=3e-8)
            result.append(entry)
    return result


def compare_emission(sed_path):
    lookup = stock.FspsDl07Lookup(sed_path)
    band = "jwst.miri.f770w"
    quat = [0, 0, 0, 1]
    axes = [0.12] * 3
    zero = np.zeros((96, 96, 96), dtype=np.float32)

    def run(module, fixture, grid, seed):
        return module.run_peeloff_mcrt_band(
            fixture, grid, lookup, band, incl_deg=0, img_px=64,
            n_photons=32768, extent_xy=1, extent_z=1, seed=seed,
        )

    emitter_only = scene(axes, quat, 0, flags=1)
    both = scene(axes, quat, 0)
    clear = run(stock, emitter_only, zero, 11)
    lost = run(stock, both, zero, 11)
    restored = run(emitter, both, zero, 11)
    assert clear["direct_flux_nmgy"] > 0 and lost["direct_flux_nmgy"] == 0
    for key in clear:
        np.testing.assert_array_equal(clear[key], restored[key])

    dusty = scene(axes, quat, 2)
    grid, *_ = rotated_grid(dusty, 96, 96, 96, 1, 1)
    # In the projected spherical Gaussian, u=e^(-R²/2σ²) is uniform
    # under the luminosity measure, so integrate the co-spatial escape
    # factor over that radial measure independently of the packet code.
    tau = float(dusty.tau_v0[0]) * lookup.bands[band]["k_ext_by_z"][0]
    analytic = quad(lambda u: float(mixed_emission_transmission(tau * u)), 0, 1)[0]
    samples = [run(emitter, dusty, grid, seed) for seed in [11, 29, 47, 71]]
    observed = [row["direct_flux_nmgy"] / row["unattenuated_flux_nmgy"] for row in samples]
    assert all(row["scattered_flux_nmgy"] == 0 for row in samples)
    return {
        "band": band,
        "line_centre_tau_at_band": tau,
        "stock_dual_role_direct_nmgy_in_clear_case": lost["direct_flux_nmgy"],
        "restored_dual_role_direct_nmgy_in_clear_case": restored["direct_flux_nmgy"],
        "emitter_only_and_restored_exact": True,
        "analytic_direct_fraction": analytic,
        "restored_direct_fractions": observed,
    }


print(json.dumps({
    "source_head": (HERE / "source-head.txt").read_text().strip(),
    "stock_source_sha256": hashlib.sha256((HERE / "stock.py").read_bytes()).hexdigest(),
    "finite_columns": compare_columns(),
    "dust_emission": compare_emission(Path(sys.argv[1])),
}, indent=2, allow_nan=False))
