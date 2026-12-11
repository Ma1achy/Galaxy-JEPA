from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import wasserstein_distance
from tools.realism_loop.lejepa_distribution_dev import compare_dev_embeddings


def test_weighted_one_dimensional_estimators_match_reference() -> None:
    observed = np.array([[0.0], [2.0]])
    synthetic = np.array([[1.0], [4.0]])
    weights = np.array([1.0, 3.0])
    result = compare_dev_embeddings(
        observed, synthetic, ["a", "b"], partition="DEV", weights=weights, bootstrap_replicates=0
    )
    assert result["metrics"]["sliced_wasserstein_1"] == pytest.approx(
        wasserstein_distance(observed[:, 0], synthetic[:, 0], weights, weights)
    )
    assert result["metrics"]["energy_distance_squared"] == pytest.approx(2.375)
    assert result["effective_n"] == pytest.approx(1.6)


def test_identical_banks_remain_identical_during_paired_bootstrap() -> None:
    bank = np.array([[0.0, 0.0], [1.0, 4.0], [-2.0, 3.0]])
    result = compare_dev_embeddings(
        bank,
        bank,
        ["c", "a", "b"],
        partition="DEV",
        weights=np.array([2.0, 1.0, 3.0]),
        bootstrap_replicates=27,
    )
    assert result["metrics"] == pytest.approx(
        {
            "sliced_wasserstein_1": 0,
            "energy_distance_squared": 0,
            "observed_coverage": 1,
            "synthetic_precision": 1,
        }
    )
    for key, interval in result["conditional_paired_bootstrap_intervals"].items():
        assert interval == pytest.approx([result["metrics"][key]] * 2)


def test_weighted_coverage_nearest_ids_and_reordering() -> None:
    observed = np.array([[2.0], [1.0], [0.0]])
    synthetic = np.array([[20.0], [10.0], [0.0]])
    weights = np.array([3.0, 2.0, 1.0])
    result = compare_dev_embeddings(
        observed,
        synthetic,
        ["c", "b", "a"],
        partition="DEV",
        weights=weights,
        bootstrap_replicates=42,
        bootstrap_seed=3,
        coverage_quantile=0.5,
    )
    permutation = np.array([1, 2, 0])
    reordered = compare_dev_embeddings(
        observed[permutation],
        synthetic[permutation],
        ["b", "a", "c"],
        partition="DEV",
        weights=11 * weights[permutation],
        bootstrap_replicates=42,
        bootstrap_seed=3,
        coverage_quantile=0.5,
    )
    assert result == reordered
    assert result["coverage_radius"] == 1.0
    assert result["metrics"]["observed_coverage"] == pytest.approx(0.5)
    assert result["metrics"]["synthetic_precision"] == pytest.approx(1 / 6)
    assert result["nearest_neighbors"][1] == {
        "case_id": "b",
        "synthetic_for_observed": "a",
        "observed_to_synthetic_distance": 1.0,
        "observed_for_synthetic": "c",
        "synthetic_to_observed_distance": 8.0,
    }


def test_single_case_has_no_loo_radius_or_percentile_intervals() -> None:
    result = compare_dev_embeddings(np.zeros((1, 1)), np.ones((1, 1)), ["a"], partition="DEV")
    assert result["coverage_radius"] is None
    assert result["small_sample_caveat"]
    assert result["metrics"]["energy_distance_squared"] == 2.0
    assert result["metrics"]["observed_coverage"] is None
    assert all(v is None for v in result["conditional_paired_bootstrap_intervals"].values())


@pytest.mark.parametrize(
    ("case_ids", "kwargs", "message"),
    [
        (["a", "b"], {"partition": "HOLDOUT"}, "DEV"),
        (["a", "a"], {"partition": "DEV"}, "unique"),
        (["a", "b"], {"partition": "DEV", "weights": [0.0, 1.0]}, "positive"),
    ],
)
def test_invalid_inputs_are_rejected(case_ids, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        compare_dev_embeddings(np.ones((2, 1)), np.ones((2, 1)), case_ids, **kwargs)
