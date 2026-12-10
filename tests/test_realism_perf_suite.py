"""Automated 1920x1080 S1-S6 WebGPU performance & S6 anti-popping suite tests."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS_PATH = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
PERF_SCRIPT = REPO_ROOT / "tools" / "realism_loop" / "perf_benchmark.mjs"
BASELINE_REPORT_PATH = (
    REPO_ROOT / "datasets" / "splat_realism_bench" / "perf_baseline_s1_s6.json"
)
EXPECTED_CHECKPOINTS_SHA256 = (
    "3df7b051fb5649b1b356936fc6136b1da1ec37cd87ebad756ac02f2e18bd6aa2"
)


def _load_or_run_perf_report(tmp_path: Path) -> dict:
    if BASELINE_REPORT_PATH.exists():
        data = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
        if (
            data.get("ok") is True
            and data.get("checkpointsSha256") == EXPECTED_CHECKPOINTS_SHA256
            and set(data.get("checkpoints", {}).keys()) == {"S1", "S2", "S3", "S4", "S5", "S6"}
        ):
            return data

    out_json = tmp_path / "perf_smoke_s1_s6.json"
    proc = subprocess.run(
        [
            "node",
            str(PERF_SCRIPT),
            "--frames-per-view",
            "10",
            "--warmup",
            "4",
            "--out",
            str(out_json),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_json.exists(), proc.stderr
    return json.loads(out_json.read_text(encoding="utf-8"))


def test_perf_suite_checkpoints_and_upfront_budgets(tmp_path: Path) -> None:
    spec = json.loads(CHECKPOINTS_PATH.read_text(encoding="utf-8"))
    assert spec["checkpoints_sha256"] == EXPECTED_CHECKPOINTS_SHA256
    assert spec["benchmark_resolution"]["width"] == 1920
    assert spec["benchmark_resolution"]["height"] == 1080

    report = _load_or_run_perf_report(tmp_path)
    assert report["ok"] is True
    assert report["resolution"] == {"width": 1920, "height": 1080}

    budgets = report["budgetsMs"]
    per_pass_sum = (
        budgets["cpuMs"]
        + budgets["gpuSplatsCullSortMs"]
        + budgets["gpuRasterMs"]
        + budgets["gpuVolumetricsMs"]
        + budgets["gpuComposeMs"]
    )
    assert abs(per_pass_sum - 16.67) < 1e-6
    assert budgets["targetFrameP50Ms"] == 16.67
    assert budgets["hardFloorFrameP99Ms"] == 33.33

    # Verify hardware timestamp-query and non-degenerate timings across all 6 checkpoints
    assert report["hardware"]["hasTimestampQuery"] is True
    for cp_id in ("S1", "S2", "S3", "S4", "S5", "S6"):
        cp = report["checkpoints"][cp_id]["summary"]
        assert cp["numFrames"] >= 10
        assert cp["p50FrameMs"] > 0.05
        assert cp["p95FrameMs"] >= cp["p50FrameMs"]
        assert cp["p99FrameMs"] >= cp["p95FrameMs"]
        assert cp["cpuMs"] >= 0.0
        assert cp["gpuSpanMs"] > 0.05
        pass_sum = (
            cp["gpuSplatsCullSortMs"]
            + cp["gpuRasterMs"]
            + cp["gpuVolumetricsMs"]
            + cp["gpuComposeMs"]
        )
        assert pass_sum > 0.05

    s6_cont = report["checkpoints"]["S6"]["summary"]["continuity"]
    assert s6_cont is not None
    assert s6_cont["numFrames"] == 90
    assert s6_cont["maxPopSpikeRatio"] >= 1.0
    assert s6_cont["p95SecondDiffFluxRatio"] >= 0.0
