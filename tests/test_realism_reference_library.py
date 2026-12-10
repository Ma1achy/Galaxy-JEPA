"""Automated integrity and anti-leakage tests for the Phase 2 calibrated reference library."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.build_reference_library import (  # noqa: E402
    BENCH_DIR,
    MANIFEST_PATH,
    MIN_DEV_HOLDOUT_SEP_ARCSEC,
    SUMMARY_PATH,
    verify_manifest,
)

REQUIRED_CATEGORIES = {
    "spirals",
    "flocculent",
    "barred",
    "ringed",
    "edge_on",
    "ellipticals",
    "irregulars",
    "mergers",
    "shells_streams",
    "lenses",
    "bright_stars",
    "multiband_decals",
    "multiband_galex_uv",
    "mode_a_hst_jwst",
    "s5_interior_mw",
}


def test_reference_summary_exists_and_covers_all_categories() -> None:
    assert SUMMARY_PATH.is_file(), f"Missing tracked summary file: {SUMMARY_PATH}"
    summary = json.loads(SUMMARY_PATH.read_text())
    cats = set(summary["category_split_counts"].keys())
    assert REQUIRED_CATEGORIES.issubset(cats), f"Missing categories: {REQUIRED_CATEGORIES - cats}"
    assert summary["min_dev_holdout_sep_arcsec_measured"] > MIN_DEV_HOLDOUT_SEP_ARCSEC
    assert len(summary["holdout_sha256"]) == 64
    for cat in REQUIRED_CATEGORIES:
        info = summary["category_split_counts"][cat]
        assert info["DEV"] >= 15, f"{cat} DEV count too low: {info['DEV']}"
        assert info["HOLDOUT"] >= 50, f"{cat} HOLDOUT count < 50: {info['HOLDOUT']}"
        for sl_name, sl_count in info["holdout_slices"].items():
            assert sl_count >= 50, f"{cat} HOLDOUT slice {sl_name} has < 50 cutouts: {sl_count}"


@pytest.mark.skipif(not MANIFEST_PATH.is_file(), reason="Local gitignored reference cache not present on CI runner")
def test_local_manifest_and_holdout_sha256_lock() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    assert manifest["holdout_sha256"] == summary["holdout_sha256"]
    res = verify_manifest(manifest)
    assert res["verified"] is True
    assert res["min_dev_holdout_sep_arcsec"] > MIN_DEV_HOLDOUT_SEP_ARCSEC
    # Verify provenance fields on every entry and zero forbidden _debiased/_flag keys
    for e in manifest["entries"]:
        for req in ("uid", "category", "mode", "survey", "bands", "pixel_scale_arcsec", "ra", "dec", "source_catalogue", "licence", "split", "npy_path"):
            assert req in e and e[req] is not None, f"Missing {req} on {e.get('uid')}"
        assert (BENCH_DIR / e["npy_path"]).is_file()
        votes = e.get("gz2_raw_votes", {})
        for k in votes:
            assert "debiased" not in k and "flag" not in k
