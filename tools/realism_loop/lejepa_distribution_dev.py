"""CPU-only DEV embedding diagnostics with paired case bootstrap.

CLI input: an NPZ with observed and synthetic (N, D), case_ids (N,), an
optional weights (N,), and partition (scalar string "DEV"). Rows must be paired
by case ID before calling. No encoder or evaluator is loaded.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist


def compare_dev_embeddings(
    observed: np.ndarray,
    synthetic: np.ndarray,
    case_ids: Sequence[str],
    *,
    partition: str,
    weights: np.ndarray | None = None,
    projections: int = 128,
    projection_seed: int = 0,
    bootstrap_replicates: int = 1000,
    bootstrap_seed: int = 1,
    confidence: float = 0.95,
    coverage_quantile: float = 0.95,
) -> dict[str, Any]:
    """Compare paired, finite embedding banks with optional positive case weights.

    Sliced Wasserstein is the mean exact weighted 1-D W1 under fixed random
    unit directions. Energy distance squared is the nonnegative weighted
    empirical V-statistic (includes diagonal terms and has finite-sample bias).
    Observed coverage is the weighted share of observed rows within the
    calibrated radius of a synthetic row. Synthetic precision reverses the
    query. The radius is the weighted quantile of observed leave-one-out
    distances and uses the same Euclidean input geometry as the other metrics.

    Percentile intervals sample paired case rows uniformly with replacement
    and retain each sampled row's original weight. They condition on the
    directions, coverage radius and provided embeddings. Reported nearest IDs
    describe the original banks only. Supply one row per independent case.
    """
    if partition != "DEV":
        raise ValueError("This diagnostic accepts only the DEV partition")
    observed = np.asarray(observed, dtype=np.float64)
    synthetic = np.asarray(synthetic, dtype=np.float64)
    if observed.ndim != 2 or observed.shape != synthetic.shape or min(observed.shape) == 0:
        raise ValueError("Expected two nonempty (N, D) embedding banks with the same shape")
    if not np.isfinite(observed).all() or not np.isfinite(synthetic).all():
        raise ValueError("Embeddings must be finite")
    n, dimensions = observed.shape
    ids = list(case_ids)
    if len(ids) != n or any(not isinstance(cid, str) or not cid for cid in ids):
        raise ValueError("Supply one nonempty string case ID per paired row")
    if len(set(ids)) != n:
        raise ValueError("Case IDs must be unique")
    original_weights = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if (
        original_weights.shape != (n,)
        or not np.isfinite(original_weights).all()
        or np.any(original_weights <= 0)
    ):
        raise ValueError("Weights must be finite and positive, with one per row")
    if not isinstance(projections, (int, np.integer)) or projections < 1:
        raise ValueError("projections must be a positive integer")
    if not isinstance(bootstrap_replicates, (int, np.integer)) or bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be a nonnegative integer")
    if not 0 < confidence < 1 or not 0 < coverage_quantile <= 1:
        raise ValueError("Require 0 < confidence < 1 and 0 < coverage_quantile <= 1")

    # Canonical order makes seeded resampling and equal-distance ties reproducible.
    order = np.argsort(ids, kind="stable")
    ids = [ids[i] for i in order]
    observed = observed[order]
    synthetic = synthetic[order]
    case_weights = original_weights[order] / original_weights.max()
    case_weights /= case_weights.sum()
    if np.any(case_weights == 0):
        raise ValueError("Case weights span a range too large for float64 normalization")
    directions = np.random.Generator(np.random.PCG64(projection_seed)).standard_normal(
        (projections, dimensions)
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    projected = directions @ np.vstack((observed, synthetic)).T
    projection_order = np.argsort(projected, axis=1, kind="stable")
    spacing = np.diff(np.take_along_axis(projected, projection_order, axis=1), axis=1)
    cross_distance = cdist(observed, synthetic)
    obs_distance = cdist(observed, observed)
    synth_distance = cdist(synthetic, synthetic)
    if not all(
        np.isfinite(values).all()
        for values in (spacing, cross_distance, obs_distance, synth_distance)
    ):
        raise ValueError("Embedding magnitude exceeds the supported float64 distance range")

    # Case weights are shared by both banks, so the weighted quadratic form
    # can combine the three pairwise distance terms once before resampling.
    energy_kernel = cross_distance - obs_distance / 2 - synth_distance / 2
    nearest_obs = np.argmin(cross_distance, axis=0)
    nearest_synth = np.argmin(cross_distance, axis=1)
    if n > 1:
        np.fill_diagonal(obs_distance, np.inf)
        loo_distance = np.min(obs_distance, axis=1)
        loo_order = np.argsort(loo_distance, kind="stable")
        loo_cumulative = np.cumsum(case_weights[loo_order])
        radius_index = min(int(np.searchsorted(loo_cumulative, coverage_quantile)), n - 1)
        radius = float(loo_distance[loo_order[radius_index]])
        covered_pairs = cross_distance <= radius
    else:
        radius = None
        covered_pairs = None

    def metrics(probability: np.ndarray) -> dict[str, float | None]:
        signed_weights = np.concatenate((probability, -probability))
        imbalance = np.cumsum(signed_weights[projection_order], axis=1)[:, :-1]
        sliced = float(np.mean(np.sum(np.abs(imbalance) * spacing, axis=1)))
        energy_squared = max(0.0, float(probability @ energy_kernel @ probability) * 2)
        if covered_pairs is None:
            observed_coverage = synthetic_precision = None
        else:
            active = probability > 0
            observed_coverage = float(probability @ np.any(covered_pairs[:, active], axis=1))
            synthetic_precision = float(probability @ np.any(covered_pairs[active, :], axis=0))
        return {
            "sliced_wasserstein_1": sliced,
            "energy_distance_squared": energy_squared,
            "observed_coverage": observed_coverage,
            "synthetic_precision": synthetic_precision,
        }

    point = metrics(case_weights)
    intervals = {key: None for key in point}
    if n > 1 and bootstrap_replicates:
        rng = np.random.Generator(np.random.PCG64(bootstrap_seed))
        samples: dict[str, list[float]] = {key: [] for key in point}
        for _ in range(bootstrap_replicates):
            counts = np.bincount(rng.integers(n, size=n), minlength=n)
            sample_weights = counts * case_weights
            for key, estimate in metrics(sample_weights / sample_weights.sum()).items():
                if estimate is not None:
                    samples[key].append(estimate)
        alpha = (1.0 - confidence) / 2.0
        intervals = {
            key: np.quantile(sample, [alpha, 1.0 - alpha]).tolist() if sample else None
            for key, sample in samples.items()
        }

    effective_n = float(1.0 / np.sum(case_weights**2))
    return {
        "partition": partition,
        "n_cases": n,
        "dimensions": dimensions,
        "effective_n": effective_n,
        "small_sample_caveat": (
            "Effective N < 20. Treat point estimates and any bootstrap intervals as descriptive; "
            "the paired bootstrap cannot establish reliable tail coverage or significance here."
            if effective_n < 20
            else None
        ),
        "settings": {
            "projections": int(projections),
            "projection_seed": int(projection_seed),
            "bootstrap_replicates": int(bootstrap_replicates),
            "bootstrap_seed": int(bootstrap_seed),
            "confidence": confidence,
            "coverage_quantile": coverage_quantile,
        },
        "metrics": point,
        "conditional_paired_bootstrap_intervals": intervals,
        "coverage_radius": radius,
        "nearest_neighbors": [
            {
                "case_id": cid,
                "synthetic_for_observed": ids[nearest_synth[i]],
                "observed_to_synthetic_distance": float(cross_distance[i, nearest_synth[i]]),
                "observed_for_synthetic": ids[nearest_obs[i]],
                "synthetic_to_observed_distance": float(cross_distance[nearest_obs[i], i]),
            }
            for i, cid in enumerate(ids)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--projections", type=int, default=128)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--projection-seed", type=int, default=0)
    parser.add_argument("--bootstrap-seed", type=int, default=1)
    args = parser.parse_args()
    with np.load(args.bank, allow_pickle=False) as bank:
        report = compare_dev_embeddings(
            bank["observed"],
            bank["synthetic"],
            bank["case_ids"],
            partition=bank["partition"].item(),
            weights=bank["weights"] if "weights" in bank else None,
            projections=args.projections,
            projection_seed=args.projection_seed,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        )
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(output, end="")
    else:
        args.out.write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
