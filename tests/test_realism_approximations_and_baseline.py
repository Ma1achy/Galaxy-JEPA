"""Verify the Realism Approximations Register and DEV-only quantitative baseline integrity."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.blind_judge_harness import verify_frozen_prompts_and_holdout

APPROX_PATH = REPO_ROOT / "docs" / "realism_approximations.md"
DEV_BASELINE_PATH = (
    REPO_ROOT / "datasets" / "splat_realism_bench" / "dev_quantitative_baseline.json"
)


def test_approximations_register_completeness() -> None:
    text = APPROX_PATH.read_text(encoding="utf-8")
    assert "_To be populated" not in text
    for idx in range(1, 13):
        tag = f"APPROX-{idx:02d}"
        assert tag in text, f"Missing {tag} in docs/realism_approximations.md"

    for field in (
        "**Module / Files:**",
        "**What Is Approximated & How:**",
        "**Why:**",
        "**Valid Regime & Where It Breaks:**",
        "**Measured Error:**",
        "**Status:**",
    ):
        assert text.count(field) >= 12, f"Field {field} missing on one or more entries"


def test_dev_baseline_json_and_holdout_lock() -> None:
    verify_frozen_prompts_and_holdout()
    if DEV_BASELINE_PATH.exists():
        data = json.loads(DEV_BASELINE_PATH.read_text(encoding="utf-8"))
        assert data["split_used"] == "DEV_ONLY"
        mcrt = data["mcrt_vs_webgpu_3dgrt"]
        assert set(mcrt["by_inclination_and_band"].keys()) == {"incl_18", "incl_60", "incl_88"}
        cats = data["dev_categories"]
        for req in ("spirals", "barred", "edge_on", "ellipticals", "bright_stars", "multiband_galex_uv"):
            assert req in cats
        assert cats["mode_a_native_conservation"]["all_conservation_passed"] is True
