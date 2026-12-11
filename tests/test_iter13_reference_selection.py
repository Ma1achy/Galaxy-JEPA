from __future__ import annotations

import pytest

from tools.realism_loop.expand_iter13_references import select_multi_instrument_targets


def frozen_manifest() -> dict:
    return {
        "protocol_version": "splat_realism_bench_v2_frozen",
        "entries": [
            {"split": "DEV", "ra": 240.0, "dec": 0.0, "fov_deg": 0.02},
            {"split": "HOLDOUT", "ra": 359.95, "dec": 0.0, "fov_deg": 0.04},
        ],
    }


def test_selection_uses_frozen_entries_and_footprint_clearance() -> None:
    dev = [
        ("protected exact alias", 359.95, 0.0, 0.02),
        ("overlap across right ascension wrap", 0.015, 0.0, 0.06),
        ("safe field", 100.0, 0.0, 0.04),
        ("same split extension", 240.0, 0.0, 0.04),
    ]
    holdout = [("cross-split frozen alias", 240.0, 0.0, 0.04)]
    assert select_multi_instrument_targets(frozen_manifest(), dev, holdout) == [
        ("DEV", *dev[2]),
        ("DEV", *dev[3]),
    ]


def test_planned_cross_split_conflicts_are_rejected_without_order_dependence() -> None:
    dev = [("overlap DEV", 100.0, 0.0, 0.06), ("independent DEV", 120.0, 0.0, 0.04)]
    holdout = [("overlap HOLDOUT", 100.08, 0.0, 0.06), ("independent HOLDOUT", 140.0, 0.0, 0.04)]
    expected = [("DEV", *dev[1]), ("HOLDOUT", *holdout[1])]
    assert select_multi_instrument_targets(frozen_manifest(), dev, holdout) == expected
    assert select_multi_instrument_targets(frozen_manifest(), dev[::-1], holdout[::-1]) == expected


def test_missing_split_or_nonfinite_geometry_fails_closed() -> None:
    frozen = frozen_manifest()
    frozen["entries"].pop()
    with pytest.raises(ValueError, match="both DEV and HOLDOUT"):
        select_multi_instrument_targets(frozen, [], [])

    frozen = frozen_manifest()
    frozen["entries"][1]["fov_deg"] = float("nan")
    with pytest.raises(ValueError, match="Invalid reference footprint"):
        select_multi_instrument_targets(frozen, [], [])


def test_small_disjoint_fields_keep_the_frozen_centre_margin() -> None:
    frozen = frozen_manifest()
    frozen["entries"][1].update(ra=0.0, fov_deg=0.001)
    dev = [
        ("119 arcseconds", 119.0 / 3600, 0.0, 0.001),
        ("121 arcseconds", 121.0 / 3600, 0.0, 0.001),
    ]
    assert select_multi_instrument_targets(frozen, dev, []) == [("DEV", *dev[1])]
