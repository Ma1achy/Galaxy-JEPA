"""Ownership and LOD sensitivity on the EXP-0072 generated catalogue."""
import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.distance import cdist
from tools.realism_loop.ionizing_photon_reference import trace_ionizing_photons


def analyze(scene, native, original):
    seed = scene["seed"]
    assert scene["packedSha"] == original["macro"]["sha256"]
    assert scene["baseSha"] == original["base"]["sha256"]
    ages = np.asarray(native["native_axes"]["log10_age_yr"])
    metals = np.asarray(native["native_axes"]["log10_z_solar"])
    q_per_lr = np.asarray(native["native_Q_H_per_s_per_lsun_r"])
    q_per_mass = np.asarray(native["native_Q_H_per_s_per_initial_msun"])
    rate = RegularGridInterpolator((metals, ages), np.log10(q_per_lr))
    formed_mass = RegularGridInterpolator((metals, ages), np.log10(q_per_lr/q_per_mass))
    rows = scene["rows"]
    by_class = {}
    for name in sorted(set(row["className"] for row in rows)):
        subset = [row for row in rows if row["className"] == name]
        coords = [(row["metallicity"], row["age"]) for row in subset]
        packed_coords = [(row["metallicityPacked"], row["agePacked"]) for row in subset]
        lr = 1e6*np.array([row["lr"] for row in subset])
        lr_packed = 1e6*np.array([row["lrPacked"] for row in subset])
        q = lr * 10**rate(coords)
        q_packed = lr_packed * 10**rate(packed_coords)
        particles = [dict(row, q=float(value)) for row, value in zip(subset, q)]
        by_class[name] = {
            "count": len(subset), "Lr_solar": float(lr.sum()), "Q_H_per_s": float(q.sum()),
            "SSP_equivalent_initial_mass_Msun": float((lr * 10**formed_mass(coords)).sum()),
            "packed_Q_per_s": float(q_packed.sum()),
            "packed_max_abs_rel_per_source_Q_delta": float(np.max(np.abs(q_packed / q - 1))),
            "max_legacy_f_neb": max(row["legacyNebularScale"] for row in subset),
            "count_with_hub": sum(row["hub"] is not None for row in subset),
            "hub_fraction_Q": sum(particle["q"] for particle in particles if particle["hub"] is not None) / q.sum(),
        }
        if name == "macroHii":
            hii = particles
        if name == "macroOb":
            ob = particles
    assert len({(record["className"], record["id"]) for record in rows}) == len(rows)
    assert set(record["id"] for record in hii).isdisjoint(record["id"] for record in ob)
    # Separately compare proximity within one physical scale, and actual common hub assignment.
    hii_points = [particle["xyz"] for particle in hii]
    ob_points = [particle["xyz"] for particle in ob]
    distances = cdist(hii_points, ob_points)
    hiihub = np.array([-1 if p["hub"] is None else p["hub"] for p in hii])
    obhub = np.array([-2 if p["hub"] is None else p["hub"] for p in ob])
    same_hub = hiihub[:, None] == obhub[None, :]
    joint_dist = np.where(same_hub, distances, np.inf)
    closest_any = distances.min(axis=1)
    closest_same = joint_dist.min(axis=1)
    weights = np.array([particle["lr"] for particle in hii])
    count_candidates = (joint_dist <= .10).sum(axis=1)
    def metric(distance):
        return {f"{limit} h_R": {"count": int((distance <= limit).sum()),
                                 "HII_optical_share": float(weights[distance <= limit].sum()/weights.sum())}
                for limit in (0.05, 0.10, 0.25)}
    finite = np.isfinite(closest_same)
    pairs = [(p["age"], ob[j]["age"]) for p, j, ok in zip(hii, joint_dist.argmin(axis=1), finite) if ok]
    age_diff = np.array([a-b for a,b in pairs])
    match = {
        "same_hub_any_distance_count": int(finite.sum()),
        "same_hub_any_distance_HII_optical_share": float(weights[finite].sum()/weights.sum()),
        "any_nearest": metric(closest_any),
        "same_hub_nearest": metric(closest_same),
        "same_hub_HII_multiple_candidates_within_0.10_count": int((count_candidates > 1).sum()),
        "median_abs_log10_age_diff_nearest_same_hub": float(np.median(abs(age_diff))),
        "p95_abs_log10_age_diff_nearest_same_hub": float(np.quantile(abs(age_diff), .95)),
    }
    # A one-owner manufactured transport closure for 24 real OB donor rates.
    # Gas terms here are purely fixtures. They are not inferred from distances or seeded hubs.
    a = np.array([.15, .25, .60])
    gas = np.array([[.22, .67], [1.,.01], [.1, 0.]])
    dust = np.array([[.10, .2], [.33, .1], [.2, 0.]])
    source_total, all_buckets = [], []
    for donor in ob[:24]:
        q = donor["q"]
        budget = trace_ionizing_photons(q,a,gas,dust,birth_gas_fraction=.58,birth_dust_fraction=.12)
        closure = fsum([budget.birth_gas, budget.birth_dust,
                        *budget.diffuse_gas.flat, *budget.diffuse_dust.flat, *budget.escaped.flat])
        source_total.append(q)
        all_buckets.append(closure)
    donor_checkout = {
        "first_24_authoritative_OB_Q_total": fsum(source_total),
        "transport_closure_relative": fsum(all_buckets)/fsum(source_total)-1,
        "HII_added_as_independent_source_over_OB_only_Q":
            by_class["macroHii"]["Q_H_per_s"] / by_class["macroOb"]["Q_H_per_s"],
    }
    assert abs(donor_checkout["transport_closure_relative"]) < 5e-15
    return dict(seed=seed, root_catalogue=dict(packedSha=scene["packedSha"],baseSha=scene["baseSha"],
                countSfHubs=scene["countHub"],cameraBaseLr=1e6*scene["cameraBaseLr"]),
                clazz=by_class, match=match, dose=donor_checkout, lod=scene["lod"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp0072", type=Path)
    parser.add_argument("--exp0075", type=Path, default=Path("exp0075.json"))
    parser.add_argument("--capture", type=Path, default=Path("capture.json"))
    args = parser.parse_args()
    original = json.loads(args.exp0072.read_text())["cases"]
    native = json.loads(args.exp0075.read_text())
    archive = {case["seed"]: case for case in original if case["variant"] == "baseline"}
    scenes = json.loads(args.capture.read_text())
    print(json.dumps([analyze(scene, native, archive[scene["seed"]]) for scene in scenes], indent=2))


if __name__ == "__main__":
    main()
