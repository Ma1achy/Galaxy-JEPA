"""Immutability and geometry tests for the frozen S1-S6 scale checkpoint camera paths."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from realism_loop.checkpoints import CHECKPOINTS_PATH, verify_checkpoints_file  # noqa: E402


def test_frozen_s1_s6_checkpoints_exist_and_sha256_matches() -> None:
    assert CHECKPOINTS_PATH.is_file(), f"Missing frozen checkpoints file: {CHECKPOINTS_PATH}"
    res = verify_checkpoints_file(CHECKPOINTS_PATH)
    assert res["verified"] is True
    assert res["checkpoint_keys"] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert res["s6_frame_count"] == 90


def test_s5_interior_and_s6_flythrough_quaternions_are_unit_and_smooth() -> None:
    data = json.loads(CHECKPOINTS_PATH.read_text(encoding="utf-8"))
    s5_views = data["checkpoints"]["S5"]["views"]
    assert len(s5_views) >= 3
    ids = {v["id"] for v in s5_views}
    assert "s5_towards_galactic_centre" in ids
    assert "s5_along_spiral_arm_plane" in ids
    assert "s5_out_of_galactic_plane_pole" in ids

    for v in s5_views:
        q = np.asarray(v["camera"]["flyQuat"], dtype=np.float64)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5
        assert v["camera"]["width"] == 1920 and v["camera"]["height"] == 1080

    frames = data["checkpoints"]["S6"]["frames"]
    assert frames[0]["distance_hr"] > 25.0
    assert frames[44]["distance_hr"] < 2.2
    assert frames[-1]["distance_hr"] > 25.0

    # Verify adjacent S6 frames have smooth bounded position and orientation steps (no jumps)
    for i in range(1, len(frames)):
        if i == 45:
            continue  # turnaround point (identical pose)
        p0 = np.asarray(frames[i - 1]["camera"]["flyPos"], dtype=np.float64)
        p1 = np.asarray(frames[i]["camera"]["flyPos"], dtype=np.float64)
        rel_step = float(np.linalg.norm(p1 - p0)) / max(float(np.linalg.norm(p0)), 1.0)
        assert rel_step < 0.16, f"Discontinuous S6 position jump at frame {i}: rel_step={rel_step}"
        q0 = np.asarray(frames[i - 1]["camera"]["flyQuat"], dtype=np.float64)
        q1 = np.asarray(frames[i]["camera"]["flyQuat"], dtype=np.float64)
        dot = abs(float(np.dot(q0, q1)))
        assert dot > math.cos(math.radians(8.0)), f"Discontinuous S6 rotation jump at frame {i}: dot={dot}"
