"""Compare already approved DEV embedding banks with exhaustive real half-splits."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from tools.realism_loop.lejepa_distribution_dev import compare_dev_embeddings

BANKS = {
    "baseline": "lejepa_c4_dev",
    "centered_psf": "lejepa_c4_centered",
    "centered_psf_matched_size": "lejepa_c4_radius",
}
EXPECTED = {
    "partition": "DEV",
    "checkpoint_sha256": "a2f0df46ecc3031b1a0c1bf72bea70ecf42bd6dccfbcc670f81b439d40887906",
    "pipeline_hash": "eab81d179579f2f083f11b2301a662db781bd395e664f5ba5d71041163d5abfd",
    "cohort_sha256": "0ae3d0e4cebfe5e239a0322bb95d2e4457e862a3dcb1399ab70771bba5d20a8b",
    "feature": "mean_b11",
}
METRICS = ("sliced_wasserstein_1", "energy_distance_squared")


def load(root, name):
    bank = root / (name + ".npz")
    sidecar = json.loads(bank.with_suffix(".json").read_text())
    if any(sidecar.get(key) != value for key, value in EXPECTED.items()):
        raise ValueError(f"Unexpected approved DEV bank provenance for {name}")
    digest = hashlib.sha256(bank.read_bytes()).hexdigest()
    if sidecar.get("bank_sha256") != digest:
        raise ValueError(f"Approved bank checksum differs for {name}")
    with np.load(bank, allow_pickle=False) as data:
        obs, syn, ids = (data[key] for key in ("observed", "synthetic", "case_ids"))
        if data["partition"].item() != "DEV" or "weights" in data:
            raise ValueError("Expected an unweighted DEV bank")
    if obs.shape != (12, 384) or syn.shape != obs.shape or len(set(ids)) != 12:
        raise ValueError("Unexpected approved cohort size or repeated ID")
    order = np.argsort(ids, kind="stable")
    return obs[order], syn[order], ids[order], digest


def scores(a, b, ids):
    result = compare_dev_embeddings(
        a, b, ids.tolist(), partition="DEV", projections=128, projection_seed=0,
        bootstrap_replicates=0
    )
    return [result["metrics"][metric] for metric in METRICS]


def summarize(values):
    return {
        metric: {
            "min": float(series.min()),
            "p05": float(np.quantile(series, 0.05, method="inverted_cdf")),
            "median": float(np.median(series)),
            "p95": float(np.quantile(series, 0.95, method="inverted_cdf")),
            "max": float(series.max()),
        }
        for metric, series in zip(METRICS, np.asarray(values).T, strict=True)
    }


def compare(root):
    banks = {label: load(root, name) for label, name in BANKS.items()}
    observed, _, ids, _ = banks["baseline"]
    for obs, _, bank_ids, _ in banks.values():
        if not np.array_equal(obs, observed) or not np.array_equal(bank_ids, ids):
            raise ValueError("Expected the same ordered real population in each bank")
    real = []
    cross = {label: [] for label in banks}
    paired = {label: [] for label in banks}
    all_indices = set(range(len(ids)))
    for half in itertools.combinations(range(1, len(ids)), 5):
        left = [0, *half]
        right = sorted(all_indices - set(left))
        real.append(scores(observed[left], observed[right], ids[left]))
        for key, (_, synthetic, _, _) in banks.items():
            cross[key].append(np.mean([
                scores(observed[left], synthetic[right], ids[left]),
                scores(observed[right], synthetic[left], ids[right]),
            ], axis=0))
            paired[key].append(np.mean([
                scores(observed[left], synthetic[left], ids[left]),
                scores(observed[right], synthetic[right], ids[right]),
            ], axis=0))

    cross = {label: np.asarray(values) for label, values in cross.items()}
    real = np.asarray(real)
    return {
        "bank_sha256": {label: bank[-1] for label, bank in banks.items()},
        "fixed_controls": EXPECTED,
        "unordered_splits": len(real),
        "cases_per_half": 6,
        "real_to_real": summarize(real),
        "cross_half_synthetic_to_real": {label: summarize(v) for label, v in cross.items()},
        "paired_half_synthetic_to_real": {label: summarize(v) for label, v in paired.items()},
        "share_cross_half_above_real_to_real": {
            label: dict(zip(METRICS, np.mean(v > real, axis=0).tolist(), strict=True))
            for label, v in cross.items()
        },
        "share_size_match_below_baseline": dict(zip(
            METRICS,
            np.mean(cross["centered_psf_matched_size"] < cross["baseline"], axis=0).tolist(),
            strict=True,
        )),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.bank_directory), indent=2, allow_nan=False))
