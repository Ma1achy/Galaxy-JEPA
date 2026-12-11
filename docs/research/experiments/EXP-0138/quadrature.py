"""Intrinsic 3D and projected-midpoint H II shape calibration, CPU only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from textured_cpu import RESOLUTION, bake, mix, phase, shell, smooth, texture_sample

ROOT = Path(__file__).resolve().parent
DETAIL = float(np.float16(1.32))
WAVELENGTHS = np.array([0.6567, 0.8057])
TAGS = ("F657N", "F814W")
R_MAX = math.sqrt(11.2)


def quadrature_range(count, a, b):
    x, w = np.polynomial.legendre.leggauss(count)
    return (a + b + (b - a) * x) / 2, w * (b - a) / 2


def orbit_axes(d):
    d = np.asarray(d, dtype=float)
    d = d / np.linalg.norm(d)
    trial = np.eye(3)[np.argmin(np.abs(d))]
    u = np.cross(d, trial)
    u = u / np.linalg.norm(u)
    return u, np.cross(d, u), d


def band_tints(zone):
    # Match source approximation at effective wavelengths with redshift zero.
    w = WAVELENGTHS
    oiii = np.exp(-((w - 0.498) / 0.11) ** 2)
    uv = np.exp(-((w - 0.19) / 0.09) ** 2)
    hanii = np.exp(-((w - 0.662) / 0.13) ** 2)
    pah = np.exp(-((np.log10(w) - np.log10(5.5)) / 0.38) ** 2)
    inner = 0.84 + 0.52 * np.maximum(oiii, 0.75 * uv) - 0.16 * hanii
    outer = 0.86 + 0.48 * np.maximum(hanii, 0.85 * pah) - 0.14 * oiii
    z = np.asarray(zone)[:, None] * 0.85
    return mix(1.0, np.where(z < 0, inner, outer), np.minimum(np.abs(z), 1.0))


def source_witnesses():
    rows = json.loads((ROOT / "root-inputs.json").read_text())
    assert all(row["detail_half_word"] == 15688 for row in rows)
    return [{**row, "phase_xyz": phase(row["phase_seed"])} for row in rows]


def sampled_shape(table, at, p, diam):
    signed, tau, zone = shell(table, at, p, DETAIL, diam)
    tint = band_tints(zone)
    corrected = np.maximum(signed, 0.0)
    assert np.array_equal(signed[signed >= 0], corrected[signed >= 0])
    assert np.all(tau >= 0) and np.all(tint > 0)
    return signed[:, None] * tint, corrected[:, None] * tint, tau


def volume(table, p, diam, counts):
    nr, nm, nt = counts
    r, rw = quadrature_range(nr, 0.0, R_MAX)
    mu, mw = quadrature_range(nm, -1.0, 1.0)
    a = (np.arange(nt) + 0.25) * (2 * np.pi / nt)
    xy = np.sqrt(1.0 - mu**2)
    frame = np.stack(np.broadcast_arrays(xy[:, None] * np.cos(a), xy[:, None] * np.sin(a),
                                         mu[:, None]), axis=-1)
    pts = (r[:, None, None, None] * frame[None]).reshape(-1, 3)
    weight = np.broadcast_to((rw * r**2 * np.exp(-0.5*r*r))[:, None, None] * mw[None, :, None]
                             * (2*np.pi/nt), (nr, nm, nt)).reshape(-1)
    normal = weight.sum()
    raw, floor, _ = sampled_shape(table, pts, p, diam)
    bare = np.einsum("n,nb->b", weight, raw) / normal
    floor_norm = np.einsum("n,nb->b", weight, floor) / normal
    return {"grid": list(counts), "flat_norm": float(normal), "signed": bare, "floor": floor_norm,
            "spectral_scale": 1.0 / floor_norm}


def line_samples(axes, q_max, nr, nt):
    r, rw = quadrature_range(nr, 0.0, math.sqrt(q_max))
    angle = (np.arange(nt) + 0.125) * 2 * np.pi / nt
    plane = np.cos(angle[:, None]) * axes[0] + np.sin(angle[:, None]) * axes[1]
    pts = (r[:, None, None] * plane[None]).reshape(-1, 3)
    q = np.repeat(r*r, nt)
    jacobian = np.repeat(rw*r, nt) * (2 * np.pi / nt)
    return pts, q, jacobian


def rendered_midpoint(table, p, diam, direction, mode, qmax, intrinsic_floor_norm):
    pts, q, jac = line_samples(orbit_axes(direction), qmax, 54, 384)
    w = math.exp2(diam)
    # Production diameter is packed in steps of 1/16. Inputs here are exact steps.
    assert diam == round(diam * 16) / 16
    assert math.log2(w) == diam
    et = 0.74 if mode == 2 else mix(0.72, 0.46, smooth(6.5, 9.2, diam))
    taper = smooth(qmax, qmax * et, q)
    g = taper * np.exp(-q / 2)
    eff = np.where(g >= 0.008, diam, min(diam, 5.4))
    raw, floor, pdr_tau = sampled_shape(table, pts, p, eff)
    factor = 1.042 if mode == 2 else 1.074
    weights = jac * g * factor / (2 * np.pi)
    bv = np.einsum("n,nb->b", weights, raw)
    fv = np.einsum("n,nb->b", weights, floor)
    return {"plane_direction": direction, "present_mode": mode, "q_max": qmax, "taper_inner_fraction":et,
            "flat_flux": float(weights.sum()), "signed": bv.tolist(), "floor": fv.tolist(),
            "after_3d_shape_calibration": (fv / intrinsic_floor_norm).tolist(),
            "pdr_tau_range": [float(pdr_tau.min()), float(pdr_tau.max())],
            "negative_gain_weight_fraction": float(weights[raw[:,0] < 0].sum() / weights.sum())}


def ray_integral(table, p, diam, direction, spectral_scale, counts):
    nr, nt, nz = counts
    axes = orbit_axes(direction)
    at, q, jac = line_samples(axes, R_MAX**2, nr, nt)
    z, wz = quadrature_range(nz, -1.0, 1.0)
    zmax = np.sqrt(np.maximum(R_MAX**2 - q, 0.0))
    locz = zmax[:, None] * z
    atz = (at[:, None, :] + locz[..., None] * axes[2]).reshape(-1, 3)
    raw, floor, pdr_tau = sampled_shape(table, atz, p, diam)
    gauss = np.exp(-0.5 * (q[:, None] + locz**2))
    weights = wz[None, :] * zmax[:, None] * gauss * jac[:, None]
    weighted = weights.reshape(-1)
    normal = weighted.sum()
    original_emitted = np.einsum("n,nb->b", weighted, raw) / normal
    floor_emitted = np.einsum("n,nb->b", weighted, floor) / normal
    final = floor * spectral_scale
    # Manufactured foreground screen with fixed geometry and scaled PDR opacity.
    # This tests operation ordering and remains outside the normalization measure.
    k = np.array([0.82, 0.60])
    tau = 0.30 + 0.21 * pdr_tau
    trans = np.exp(-tau[:, None] * k)
    attenuated = np.einsum("n,nb->b", weighted, final * trans) / normal
    assert np.all(attenuated < np.einsum("n,nb->b", weighted, final) / normal)
    return {"direction": direction, "grid": list(counts), "flat_norm": float(normal),
            "signed": original_emitted.tolist(), "floor": floor_emitted.tolist(),
            "calibrated_intrinsic": (floor_emitted*spectral_scale).tolist(),
            "calibrated_after_manufactured_screen": attenuated.tolist(),
            "manufactured_tau_sha256": hashlib.sha256(tau.tobytes()).hexdigest()}


def ray_qmc(table, p, diam, direction, spectral_scale, power, scramble):
    # Uniform sampling measure in the 3D sphere, parameterized by projected
    # radius, ray angle and depth on the chord. Gaussian weight is applied below.
    x = qmc.Sobol(3, scramble=True, seed=scramble).random_base2(power)
    axes = orbit_axes(direction)
    radius = R_MAX * np.sqrt(1.0 - (1.0 - x[:, 0])**(2.0/3.0))
    angle = 2 * np.pi * x[:, 1]
    los = (2*x[:, 2]-1)*np.sqrt(R_MAX**2 - radius**2)
    loc = (radius*np.cos(angle))[:, None] * axes[0] + (radius*np.sin(angle))[:, None] * axes[1] + los[:, None] * axes[2]
    weights = np.exp(-0.5 * (radius**2 + los**2))
    raw, floor, pdr = sampled_shape(table, loc, p, diam)
    pre = np.einsum("n,nb->b", weights, floor*spectral_scale)/weights.sum()
    tau = 0.30 + 0.21*pdr
    k = np.array([0.82, 0.60])
    transmission = np.exp(-tau[:, None]*k)
    post = np.einsum("n,nb->b", weights, floor*spectral_scale*transmission)/weights.sum()
    assert np.all(post < pre)
    return {"direction":direction, "scramble":scramble, "samples":2**power,
            "flat_norm": float(weights.mean()*(4/3)*np.pi*R_MAX**3),
            "calibrated_intrinsic":pre.tolist(),
            "calibrated_after_manufactured_screen":post.tolist(),
            "manufactured_tau_sha256": hashlib.sha256(tau.tobytes()).hexdigest()}


def geometry_check():
    transform = np.array([[0.071, 0.019, -0.004], [0.009, 0.031, 0.008], [-0.021, 0.0, 0.013]])
    world_d = np.array([0.0, 0.0, 1.0])
    dt = np.linalg.solve(transform, world_d)
    eu, ev, _ = orbit_axes(dt)
    tangents = np.stack((transform @ eu, transform @ ev), axis=-1)
    s_eff, base = 5073.0, 187.0
    area = abs(np.linalg.det(tangents[:2])) * s_eff**2
    chord = 1.0 / np.linalg.norm(dt)
    raster_ratio = area * chord / (abs(np.linalg.det(transform)) * base**2)
    assert math.isclose(raster_ratio, (s_eff/base)**2, rel_tol=2e-15)
    return {"local_to_world": transform.tolist(), "s_eff": s_eff, "base256": base,
            "pixel_sum_per_lut_nmgy_as_continuous_quadrature": raster_ratio,
            "predicted": (s_eff/base)**2}


def radial_flat_check():
    result = []
    for mode, diam, qmax in ((1, 4.0, 5.0), (1, 4.0, 7.2), (1, 9.0, 7.2),
                             (2, 4.0, 7.2), (2, 4.0, 11.2)):
        t = 0.74 if mode == 2 else mix(0.72, 0.46, smooth(6.5, 9.2, diam))
        comp = 1.042 if mode == 2 else 1.074
        q, w = quadrature_range(90, qmax*t, qmax)
        exact = comp * (1 - math.exp(-qmax*t/2) + (w * np.exp(-q/2) * smooth(qmax, qmax*t, q)).sum()/2)
        result.append({"mode": mode, "diameter": diam, "q_max": qmax, "taper":t, "comp": comp,
                       "flat_profile_flux_over_ideal": float(exact)})
    return result


def numeric_out(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texel-cache", type=Path, default=ROOT/"turbulence.npy")
    args = parser.parse_args()
    if args.texel_cache.exists():
        table = np.load(args.texel_cache)
    else:
        table = bake()
        np.save(args.texel_cache, table)
    assert table.dtype == np.uint8 and table.shape == (RESOLUTION,)*3 + (4,)
    check = np.array([[0.125, 0.25, 0.375]])
    np.testing.assert_array_equal(texture_sample(table, check), texture_sample(table, check+np.array([1, -2, 3])))
    dirs = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    rows = []
    for inp in source_witnesses():
        p = inp["phase_xyz"]
        for diam in (4.0, 6.0, 9.0):
            coarse = volume(table, p, diam, (38, 60, 120))
            refined = volume(table, p, diam, (54, 92, 180))
            rel = np.abs(coarse["floor"]/refined["floor"] - 1)
            assert rel.max() < 0.025, rel
            mid = [rendered_midpoint(table, p, diam, d, mode, qmax, refined["floor"])
                   for mode, qmax in [(1, 7.2), (2, 11.2)] for d in dirs]
            rendered = [ray_integral(table, p, diam, d, refined["spectral_scale"], (34, 108, 46))
                        for d in dirs] if diam == 9.0 else []
            qmc_rays = [ray_qmc(table, p, diam, d, refined["spectral_scale"], 19, 43+i)
                        for i, d in enumerate(dirs)] if diam == 9.0 else []
            for ray in qmc_rays:
                np.testing.assert_allclose(ray["calibrated_intrinsic"], 1.0, rtol=0, atol=0.018)
            rows.append({"source":inp, "diameter":diam, "coarse":coarse, "refined":refined,
                         "absolute_refinement_fraction":rel, "native_midpoint":mid,
                         "reference_full_ray_initial":rendered, "reference_full_ray_qmc":qmc_rays})
    out = {"pinned_head":(ROOT/"source-head.txt").read_text().strip(), "packed_ordinary_hii_detail":DETAIL,
           "bands": list(TAGS), "centers_um":WAVELENGTHS,
           "geometry":geometry_check(), "radial_flat":radial_flat_check(),
           "cpu_bake_sha256":hashlib.sha256(table.tobytes()).hexdigest(),
           "cpu_bake_mean_channels_8bit":np.mean(table,axis=(0,1,2)),
           "source_root_cases":rows}
    print(json.dumps(out, default=numeric_out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
