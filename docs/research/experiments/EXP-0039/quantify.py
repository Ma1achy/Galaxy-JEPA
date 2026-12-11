"""Face-on centroid control preserving selection and smooth radial/spine envelopes."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

WINDOWS = [[0.74, math.sqrt(0.74*2.40)], [math.sqrt(0.74*2.40), 2.40]]
EDGES = (0.020, 0.060)
TRIALS = 192
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('centroids', type=Path, help='JSONL or gzip-compressed input')
args = parser.parse_args()
controls = json.loads(Path(__file__).with_name('baseline-packed-hashes.json').read_text())


def wrap(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))


def xy(radius, phi):
    return np.column_stack((radius * np.cos(phi), radius * np.sin(phi)))


def summarize_radius(radius, vectors, low, high):
    """Guard query centres by the largest distance band before querying neighbours."""
    if len(radius) < 2:
        return None
    query = (radius - low >= EDGES[-1]) & (high - radius >= EDGES[-1])
    if np.count_nonzero(query) < 2:
        return None
    dist = cKDTree(vectors).query(vectors[query], k=2)[0][:, 1]
    return (
        np.count_nonzero(dist < EDGES[0]) / len(dist),
        np.count_nonzero((dist >= EDGES[0]) & (dist < EDGES[1])) / len(dist),
        float(np.median(dist)),
        len(dist),
    )


def parent_stats(rows):
    n = Counter(r["hub"] for r in rows if r["hub"] is not None)
    return {
        "rows_assigned_to_hub": n.total(),
        "distinct_hubs": len(n),
        "children_per_occupied_hub_quantiles": list(np.quantile(list(n.values()), [0.5, 0.9, 1])) if n else [],
    }


def experiment(rows, arm_samples, bounds, rng):
    low, high = bounds
    radius = np.array([r["r"] for r in rows])
    theta = np.array([r["phi"] for r in rows])
    centres = np.array([np.interp(radius, curve[:,0], curve[:,1]) for curve in arm_samples]).T
    residuals = wrap(theta[:, None] - centres)
    label = np.argmin(np.abs(residuals), axis=1)
    residual = residuals[np.arange(len(rows)), label]
    edges = np.geomspace(low, high, 5)
    band = np.clip(np.searchsorted(edges, radius, side="right") - 1, 0, 3)
    sectors = [np.flatnonzero((band == b) & (label == k)) for b in range(4) for k in range(arm_samples.shape[0])]
    points = xy(radius, theta)
    metric = summarize_radius(radius, points, low, high)
    query = np.flatnonzero((radius - low >= EDGES[-1]) & (high - radius >= EDGES[-1]))
    dxy, neighbors = cKDTree(points).query(points[query], k=2)
    dist, neighbor = dxy[:,1], neighbors[:,1]
    hub = np.array([r["hub"] if r["hub"] is not None else -1 for r in rows])
    sigma = np.array([r["halo"] for r in rows])
    same_hub = (hub[query] >= 0) & (hub[query] == hub[neighbor])
    close = dist < EDGES[0]
    assert metric is not None
    runs = {}
    for name in ("fixed_R_axisymmetric", "annulus_spine_conditioned"):
        samples = []
        for _ in range(TRIALS):
            if name == "fixed_R_axisymmetric":
                rr = radius
                phi = rng.uniform(-np.pi, np.pi, len(rows))
            else:
                # Condition on the exact count, arm and radial subannulus of each row.
                # Positions are otherwise independent. Keep pooled transverse
                # angular offsets including offsets of branch and spur members.
                rr = np.sqrt(rng.uniform(edges[band]**2, edges[band+1]**2))
                phi = np.zeros(len(rows))
                for inds in sectors:
                    if len(inds):
                        curve = arm_samples[label[inds[0]]]
                        phi[inds] = np.interp(rr[inds], curve[:,0], curve[:,1]) + rng.choice(residual[inds], len(inds))
            stat = summarize_radius(rr, xy(rr, phi), low, high)
            if stat is not None:
                samples.append(stat[:3])
        lev = np.array(samples)
        runs[name] = {"q05_q50_q95": np.quantile(lev, [.05,.5,.95], axis=0).tolist()}
    assert len(rows) == len({r["id"] for r in rows})
    return {
        "count": len(rows), "guarded_count": metric[3],
        "observed": list(metric[:3]),
        "axisymmetric_expected": runs["fixed_R_axisymmetric"],
        "spine_conditioned_expected": runs["annulus_spine_conditioned"],
        "median_primitive_major_sigma_hR": float(np.median([r["halo"] for r in rows])),
        "assigned_hub_multiplicity": parent_stats(rows),
        "fraction_close_nearest_links_same_hub": float(np.mean(same_hub[close])) if np.any(close) else None,
        "close_links": int(np.count_nonzero(close)),
        "fraction_nearest_within_larger_major_sigma": float(np.mean(dist < np.maximum(sigma[query], sigma[neighbor]))),
    }


report = {"count_metric_order": ["fraction_nn_less_than_0.02", "fraction_nn_from_0.02_to_0.06", "median_nn_hR"],
          "windows_R_over_hR": WINDOWS, "n_randomized_ensembles": TRIALS, "seeds": {}}
opener = gzip.open if args.centroids.suffix == '.gz' else open
for line in opener(args.centroids, 'rt', encoding='utf-8'):
    scene = json.loads(line)
    seed = scene['seed']
    assert scene["packedHash"] == controls[f"spiral-{seed}"]
    grouped = {k:[r for r in scene["rows"] if r["kind"] == k] for k in ("hii","ob","other_cluster")}
    assert sum(map(len, grouped.values())) == len({r["id"] for r in scene["rows"]})
    rng = np.random.default_rng(seed)
    arm = np.array(scene["armSamples"])
    measurements = []
    for interval in WINDOWS:
        low, high = interval
        hh = [r for r in grouped["hii"] if low <= r["r"] < high]
        ob = [r for r in grouped["ob"] if low <= r["r"] < high and r["age"] <= 7.0]
        # Ranks are assigned in each annulus before the shape is examined.
        bh = sorted(hh, key=lambda r: -r["nebularF657N"])[:len(hh)//2]
        bo = sorted(ob, key=lambda r: -r["lr"])[:len(ob)//2]
        measurements.append({
            "interval": interval,
            "hii": experiment(hh, arm, interval, rng),
            "hii_top_half_nebular_proxy": experiment(bh, arm, interval, rng),
            "ob_age_lte_10myr": experiment(ob, arm, interval, rng),
            "ob_age_lte_10myr_top_half_intrinsic_r": experiment(bo, arm, interval, rng),
        })
    report["seeds"][seed] = {
        "total": {k: len(v) for k,v in grouped.items()},
        "excluded_macro_clumps": scene["excludedByComponent"],
        "hubs_catalogue_size": len(scene["hubs"]),
        "hii_parent_stats_all_disc": parent_stats(grouped["hii"]),
        "ob_parent_stats_all_disc": parent_stats(grouped["ob"]),
        "all_macro_hash_matches_baseline": True,
        "annular": measurements,
    }
print(json.dumps(report, indent=2))
