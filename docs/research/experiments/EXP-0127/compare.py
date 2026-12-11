"""Compare deterministic H II line quadrature against a high-node positive reference."""
import argparse
import hashlib
import json
from pathlib import Path
from math import pi, sqrt

import numpy as np
from scipy.special import erf, erfinv, roots_legendre
from scipy.stats import qmc

from quadrature import band_tints, orbit_axes, sampled_shape, source_witnesses, DETAIL, R_MAX, WAVELENGTHS
from textured_cpu import bake, shell, smooth

ROOT = Path(__file__).resolve().parent
SCALES = (5.0, 7.5, 9.5)
NODES = (1, 2, 3, 4, 5, 8, 12, 16, 24, 32)
LINEAR_NODES = (2, 3, 5, 9, 17, 33)
METHODS = ("legendre", "gaussian_cdf", "linear")
EXTINCTION_PROXY = np.array([0.82, 0.60])


def directions(count):
    z = 1.0 - 2.0 * (np.arange(count) + 0.5) / count
    theta = (np.arange(count) + 0.37) * pi * (3.0 - sqrt(5))
    r = np.sqrt(1.0 - z**2)
    return np.stack((r*np.cos(theta), r*np.sin(theta), z), axis=-1)


def ray_origins(power, view):
    points = qmc.Sobol(2, scramble=True, seed=9143).random_base2(power)
    basis = orbit_axes(view)
    rho = R_MAX * np.sqrt(points[:, 0])
    theta = 2 * pi * points[:, 1]
    p = (rho * np.cos(theta))[:, None] * basis[0] + (rho * np.sin(theta))[:, None] * basis[1]
    return p, R_MAX*np.sqrt(1.0-points[:, 0]), basis[2]


def sample_along(table, phase, scale, origin, direction, z):
    shape = (*z.shape, 2)
    positions = (origin[:, None, :] + z[..., None]*direction).reshape(-1, 3)
    gain, _, zone = shell(table, positions, phase, DETAIL, scale)
    return (np.maximum(gain[:,None],0.0)*band_tints(zone)).reshape(shape)


def gauss_setup(nodes, segmented=False):
    if segmented:
        assert nodes%4==0
        intervals = nodes//4
        xv,wv = roots_legendre(4)
        segment = -1+(2*np.arange(intervals)+1)/intervals
        x=(segment[:,None]+xv/intervals).ravel()
        w=np.broadcast_to(wv/intervals,(intervals,4)).ravel()
    else:
        x, w = roots_legendre(nodes)
    assert nodes%2==0 or x[nodes//2]==0
    mass = np.sqrt(2*pi)
    return x, w, mass


def evaluate_gl(table, phase, scale, origin, direction, zmax, nodes, weighted_cdf=False, prepared=None):
    x, w, normal = prepared if prepared is not None else gauss_setup(nodes)
    c = erf(zmax / np.sqrt(2))
    target = c * normal * np.exp(-0.5*np.einsum("ni,ni->n", origin, origin))
    if weighted_cdf:
        z = np.sqrt(2) * erfinv(c[:, None] * x)
        weights = target[:, None] * np.broadcast_to(w / 2, z.shape)
    else:
        z = zmax[:, None] * x
        weights = np.exp(-0.5*z*z)*w
        weights *= (target / weights.sum(axis=1))[:, None]
    shape = sample_along(table, phase, scale, origin, direction, z)
    return np.einsum('mn,mnb->mb', weights, shape), z, weights, shape


def evaluate_linear(table, phase, scale, origin, direction, zmax, nodes, z_ref, w_ref, shape_ref):
    normalized_nodes = np.linspace(-1.0, 1.0, nodes)
    z = zmax[:, None] * normalized_nodes
    shape = sample_along(table, phase, scale, origin, direction, z)
    lo, hi = z[:, :-1], z[:, 1:]
    mass = np.sqrt(pi/2) * (erf(hi/np.sqrt(2))-erf(lo/np.sqrt(2)))
    m1 = np.exp(-0.5*lo*lo)-np.exp(-0.5*hi*hi)
    increment = hi-lo
    wr = (m1 - lo*mass) / increment
    wl = mass-wr
    assert np.min(wr) >= 0 and np.min(wl) >= 0
    integrated = np.einsum('mn,mnb->mb', wl, shape[:, :-1, :]) + np.einsum('mn,mnb->mb', wr, shape[:, 1:, :])
    integrated *= np.exp(-0.5*np.einsum("ni,ni->n", origin, origin))[:,None]
    xx = np.clip((z_ref/zmax[:, None]+1.0)/2*(nodes-1), 0.0, nodes-1)
    ii = np.minimum(np.floor(xx).astype(int), nodes-2)
    f = xx-ii
    batch = np.arange(len(z))[:, None]
    reconstructed = shape[batch, ii] * (1-f[..., None]) + shape[batch, ii+1] * f[..., None]
    slope_error = np.einsum('mn,mnb->b', w_ref, np.abs(reconstructed-shape_ref))
    depth_profile_l1 = slope_error/np.einsum('mn,mnb->b', w_ref, shape_ref)
    return integrated, depth_profile_l1


def metrics(candidate, reference, attenuation):
    intrinsic_delta = candidate-reference
    emerge = attenuation*reference
    emergence_delta = attenuation*intrinsic_delta
    intrinsic_sum = reference.sum(axis=0)
    emerge_sum = emerge.sum(axis=0)
    diff_contribution = np.abs(emergence_delta) / (emerge_sum[None, :] / len(attenuation))
    return {
        "intrinsic_fractional_flux_bias": (intrinsic_delta.sum(axis=0)/intrinsic_sum).tolist(),
        "intrinsic_ray_relative_l1": (np.abs(intrinsic_delta).sum(axis=0)/intrinsic_sum).tolist(),
        "post_transfer_fractional_flux_bias": (emergence_delta.sum(axis=0)/emerge_sum).tolist(),
        "post_transfer_ray_relative_l1": (np.abs(emergence_delta).sum(axis=0)/emerge_sum).tolist(),
        "post_transfer_p95_absolute_ray_error_over_mean_reference": np.percentile(diff_contribution, 95, axis=0).tolist(),
    }


def gaussian_geometry_check():
    # Integrate exact line weights over the projected support disk and compare
    # to the independent spherical integral of the same constant emissivity.
    x,w = roots_legendre(160)
    q = R_MAX**2*(1+x)/2
    disk = pi*R_MAX**2/2*np.sqrt(2*pi)*np.sum(w*np.exp(-0.5*q)*erf(np.sqrt((R_MAX**2-q)/2)))
    rr = R_MAX*(1+x)/2
    sphere = 4*pi*R_MAX/2*np.sum(w*rr**2*np.exp(-0.5*rr**2))
    assert abs(disk/sphere-1) < 1e-7
    return {"disk":float(disk), "sphere":float(sphere), "relative_difference":float(disk/sphere-1)}


def summarize(cases):
    costs = {}
    keys = cases[0]["methods"]
    for key in keys:
        rows = [x["methods"][key] for x in cases]
        l1 = np.array([x["post_transfer_ray_relative_l1"] for x in rows])
        bias = np.abs(np.array([x["post_transfer_fractional_flux_bias"] for x in rows]))
        costs[key] = {
            "median_case_band_absolute_flux_bias": float(np.median(bias)),
            "worst_case_band_absolute_flux_bias": float(bias.max()),
            "median_case_band_ray_l1": float(np.median(l1)),
            "p95_case_band_ray_l1": float(np.percentile(l1, 95)),
            "worst_case_band_ray_l1": float(l1.max()),
            "passes_all_screening_targets_2pct_bias_and_10pct_ray_l1": bool(bias.max() <= 0.02 and l1.max() <= 0.10),
            "extra_texture_taps_by_scale": [next(x["methods"][key]["extra_texture_taps"]
                                                for x in cases if x["profile_scale_log2"]==scale) for scale in SCALES],
        }
        if "shape_interpolation_l1" in rows[0]:
            interp = np.array([x["shape_interpolation_l1"] for x in rows])
            costs[key]["worst_case_band_depth_shape_interpolation_l1"] = float(interp.max())
    return costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--segmented", action="store_true")
    parser.add_argument("--refine-failed", type=Path)
    parser.add_argument("--texel-cache", type=Path, default=ROOT/"turbulence.npy")
    args=parser.parse_args()
    if args.texel_cache.exists():
        table = np.load(args.texel_cache, mmap_mode='r')
    else:
        table = bake()
        np.save(args.texel_cache, table)
    assert not (args.quick and args.segmented)
    rays_power, n_orient = ((5, 4) if args.quick else (6 if args.segmented else 7, 10))
    n_coarse, n_ref = ((128, 256) if args.quick else (2048,4096) if args.segmented else (512, 1024))
    earlier = {}
    if args.refine_failed:
        assert args.segmented
        prior = json.loads(args.refine_failed.read_text())
        assert prior["reference_nodes"]==[2048,4096] and prior["rays_per_case"]==2**rays_power
        earlier = {(x["source"]["seed"], x["profile_scale_log2"], x["local_direction_index"]):x
                   for x in prior["cases"]}
        n_coarse, n_ref = 4096,8192
    coarse_setup, ref_setup = gauss_setup(n_coarse, args.segmented), gauss_setup(n_ref, args.segmented)
    cases = []
    for root in source_witnesses():
        phase = root["phase_xyz"]
        for scale in SCALES:
            per_node = 3 if scale == 5.0 else 4
            for ix, d in enumerate(directions(n_orient)):
                last = earlier.get((root["galaxy_seed"],scale,ix))
                if last:
                    n = last["reference_gate"]
                    if max(abs(x) for x in n["post_transfer_fractional_flux_bias"])<=0.005 and max(n["post_transfer_ray_relative_l1"])<=0.02:
                        cases.append({**last,"reference_nodes":[2048,4096]})
                        continue
                origins, zmax, local_d = ray_origins(rays_power, d)
                _, _, tau_pdr = sampled_shape(table, origins, phase, scale)
                atten = np.exp(-np.minimum(0.34*tau_pdr[:, None]*smooth(6.4, 8.8, scale)*EXTINCTION_PROXY,
                                          4.2))*(1.0 + 0.18*smooth(6.4, 8.8, scale))
                atten *= np.exp(-0.30*EXTINCTION_PROXY)[None, :]
                reference, z_ref, w_ref, shape_ref = evaluate_gl(table, phase, scale, origins, local_d, zmax,
                                                               n_ref, prepared=ref_setup)
                coarse, *_ = evaluate_gl(table, phase, scale, origins, local_d, zmax, n_coarse, prepared=coarse_setup)
                ref_metric = metrics(coarse, reference, atten)
                arm = {}
                for method in METHODS:
                    nodes = LINEAR_NODES if method == "linear" else NODES
                    if args.segmented:
                        nodes += (65,129,193) if method=="linear" else (48,64,96,128,192)
                    for n in nodes:
                        if method == "linear":
                            estimate, e = evaluate_linear(table, phase, scale, origins, local_d, zmax,
                                                          n, z_ref, w_ref, shape_ref)
                        else:
                            estimate, *_ = evaluate_gl(table, phase, scale, origins, local_d, zmax, n,
                                                       weighted_cdf=method=="gaussian_cdf")
                        key = f"{method}_{n:02}"
                        arm[key] = {**metrics(estimate, reference, atten), "shape_evaluations_including_pdr_midpoint": n+(n%2==0),
                                    "extra_texture_taps": (n-(n%2))*per_node}
                        if method == "linear":
                            arm[key]["shape_interpolation_l1"] = e.tolist()
                cases.append({"source": {"seed":root["galaxy_seed"],"slot":root["slot"],"phase_seed":root["phase_seed"]},
                              "profile_scale_log2":scale, "local_direction_index":ix, "local_direction":d.tolist(),
                              "foreground_and_pdr_transfer_sha256":hashlib.sha256(atten.tobytes()).hexdigest(),
                              "reference_nodes":[n_coarse,n_ref], "reference_gate":ref_metric,
                              **({"superseded_reference_gate":last["reference_gate"]} if last else {}),
                              "methods":arm})
    limits = {
      "coarse_vs_reference_worst_absolute_band_bias":max(abs(x) for a in cases for x in a["reference_gate"]["post_transfer_fractional_flux_bias"]),
      "coarse_vs_reference_worst_band_ray_l1":max(x for a in cases for x in a["reference_gate"]["post_transfer_ray_relative_l1"])
    }
    limits["passes"] = limits["coarse_vs_reference_worst_absolute_band_bias"] <= 0.005 and limits["coarse_vs_reference_worst_band_ray_l1"] <= 0.02
    out = {"pinned_head":(ROOT/"source-head.txt").read_text().strip(),"quick":args.quick,
           "cpu_bake_sha256":hashlib.sha256(table.tobytes()).hexdigest(),
           "band_centers_um":WAVELENGTHS.tolist(),"cases_count":len(cases),"rays_per_case":2**rays_power,
           "reference_nodes":[n_coarse,n_ref],"reference_segmented_gl4":args.segmented,
           "reference_refined_case_count":sum("superseded_reference_gate" in row for row in cases),
           "reference_limits":limits,
           "constant_profile_gaussian_geometry_check":gaussian_geometry_check(),
           "candidate_summary":summarize(cases),
           "cases":cases}
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
