#!/usr/bin/env python3
"""Generate and verify frozen S1-S6 scale checkpoint camera paths (docs/realism_goal.md).

Once ``configs/realism_checkpoints_s1_s6.json`` is written and committed, its ``checkpoints_sha256``
is frozen and enforced by ``tests/test_realism_checkpoints.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS_PATH = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"


def mat3_to_quat_xyzw(m: np.ndarray) -> list[float]:
    """Convert proper SO(3) row-major 3x3 R_cam matrix to unit quaternion [x, y, z, w]
    matching TypeScript ``mat3ToQuat`` in ``web/src/rosse-core/camera.ts``."""
    m00, m01, m02 = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    m10, m11, m12 = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    m20, m21, m22 = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return [round(qx / n, 7), round(qy / n, 7), round(qz / n, 7), round(qw / n, 7)]


def fly_look_at_quat(eye: tuple[float, float, float], target: tuple[float, float, float]) -> list[float]:
    """Compute horizon-stabilised Fly Mode quaternion [x, y, z, w] looking from ``eye`` to ``target``."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    fn = float(np.linalg.norm(fwd))
    if fn < 1e-9:
        fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        fwd /= fn
    b = -fwd  # Camera back vector (+z_view points toward viewer)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(b, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    # Screen +x is right = normalize(cross(world_up, -b)) = normalize(cross(fwd, world_up)) -> wait:
    # Check main.ts:1081: rx = by, ry = -bx, rz = 0 which is cross([0,0,1]?, no: [0,0,-1] x b = [by, -bx, 0] = fwd x [0,0,1])!
    r = np.cross(fwd, world_up)
    r /= float(np.linalg.norm(r))
    # Screen +y is downward: d = cross(b, r) so det([r; d; b]) = +1
    d = np.cross(b, r)
    d /= float(np.linalg.norm(d))
    rcam = np.stack([r, d, b], axis=0)
    return mat3_to_quat_xyzw(rcam)


def orbit_cam(
    incl_deg: float,
    az_deg: float,
    pa_deg: float,
    zoom: float,
    pan_gal: tuple[float, float, float] = (0.0, 0.0, 0.0),
    persp: float = 0.0,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, Any]:
    base_scale = round(36.0 * (min(width, height) / 512.0), 6)
    return {
        "mode": "orbit",
        "inclDeg": round(incl_deg, 4),
        "azDeg": round(az_deg, 4),
        "paDeg": round(pa_deg, 4),
        "winding": 1,
        "zoom": round(zoom, 5),
        "width": width,
        "height": height,
        "baseScale256": base_scale,
        "persp": round(persp, 5),
        "panGal": [round(pan_gal[0], 5), round(pan_gal[1], 5), round(pan_gal[2], 5)],
        "autoPersp": True,
    }


def fly_cam(
    eye: tuple[float, float, float],
    look_at: tuple[float, float, float],
    fov_y_deg: float = 60.0,
    near_clip: float = 0.012,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, Any]:
    base_scale = round(36.0 * (min(width, height) / 512.0), 6)
    return {
        "mode": "fly",
        "inclDeg": 45.0,
        "azDeg": 20.0,
        "paDeg": 0.0,
        "winding": 1,
        "zoom": 1.0,
        "width": width,
        "height": height,
        "baseScale256": base_scale,
        "persp": 0.0,
        "panGal": [0.0, 0.0, 0.0],
        "flyPos": [round(eye[0], 6), round(eye[1], 6), round(eye[2], 6)],
        "flyQuat": fly_look_at_quat(eye, look_at),
        "lookAtTarget": [round(look_at[0], 6), round(look_at[1], 6), round(look_at[2], 6)],
        "fovYDeg": round(fov_y_deg, 3),
        "flySpeed": 1.8,
        "nearClip": round(near_clip, 5),
        "flyBankRad": 0.0,
        "freeZeroGFly": False,
    }


def build_s6_flythrough_frames(n_half: int = 45, width: int = 1920, height: int = 1080) -> list[dict[str, Any]]:
    """Build deterministic continuous 2*n_half frame path S1 (r=26 h_R) -> S5 (disc interior) -> S1."""
    frames: list[dict[str, Any]] = []
    # Smooth C^2 quintic parameter u(t) = 6 s^5 - 15 s^4 + 10 s^3 on outbound [0..n_half-1] and inbound [n_half..2*n_half-1]
    total = 2 * n_half
    for idx in range(total):
        if idx < n_half:
            s_raw = idx / float(n_half - 1)
            phase = "inbound_S1_to_S5"
        else:
            s_raw = 1.0 - (idx - n_half) / float(n_half - 1)
            phase = "outbound_S5_to_S1"
        u = s_raw * s_raw * s_raw * (10.0 + s_raw * (-15.0 + 6.0 * s_raw))

        # Logarithmic radial approach from distant S1 (26 h_R) into Solar-like arm border (1.88 h_R)
        r_cyl = 26.0 * ((1.88 / 26.0) ** u)
        az = math.radians(-55.0 + 38.0 * u)
        z = 16.5 * ((0.018 / 16.5) ** u)
        ex = r_cyl * math.cos(az)
        ey = r_cyl * math.sin(az)

        # Look-at transitions smoothly from galaxy centre (0, 0, 0) at S1-S3 to oblique inner-arm/bulge chord at S5
        tx = 0.32 * u
        ty = 0.28 * u
        tz = 0.005 * u
        fov = 52.0 + 14.0 * u

        cam = fly_cam((ex, ey, z), (tx, ty, tz), fov_y_deg=fov, width=width, height=height)
        frames.append(
            {
                "frame_index": idx,
                "phase": phase,
                "progress_u": round(u, 6),
                "distance_hr": round(math.sqrt(ex * ex + ey * ey + z * z), 5),
                "camera": cam,
            }
        )
    return frames


def compute_checkpoints_sha256(payload_no_hash: dict[str, Any]) -> str:
    canonical = json.dumps(payload_no_hash, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_checkpoints_spec() -> dict[str, Any]:
    spec_core: dict[str, Any] = {
        "protocol_version": "realism_checkpoints_s1_s6_v1_frozen",
        "benchmark_resolution": {"width": 1920, "height": 1080, "target_fps": 60, "hard_floor_fps": 30},
        "default_reference_preset": "Grand-Design Sc (M51 / NGC 628)",
        "checkpoints": {
            "S1": {
                "label": "S1 Distant (whole galaxy small in frame)",
                "scale_regime": "extragalactic_distant",
                "views": [
                    {"id": "s1_distant_incl48", "camera": orbit_cam(48.0, 24.0, 12.0, zoom=0.24)},
                    {"id": "s1_distant_edge86", "camera": orbit_cam(86.0, -35.0, -18.0, zoom=0.22)},
                    {"id": "s1_distant_face18", "camera": orbit_cam(18.0, 60.0, 5.0, zoom=0.25)},
                ],
            },
            "S2": {
                "label": "S2 Galaxy-filling (survey-like framing)",
                "scale_regime": "survey_whole_galaxy",
                "views": [
                    {"id": "s2_faceon_incl22", "camera": orbit_cam(22.0, 18.0, 0.0, zoom=1.05)},
                    {"id": "s2_inclined_incl56", "camera": orbit_cam(56.0, 32.0, 14.0, zoom=1.05)},
                    {"id": "s2_grazing_incl78", "camera": orbit_cam(78.0, -22.0, -8.0, zoom=1.08)},
                    {"id": "s2_edgeon_incl88", "camera": orbit_cam(88.5, 15.0, 0.0, zoom=1.12)},
                ],
            },
            "S3": {
                "label": "S3 Arm-scale (arm segment, bar end, ring)",
                "scale_regime": "mesoscale_kpc",
                "views": [
                    {
                        "id": "s3_spiral_arm_segment",
                        "camera": orbit_cam(38.0, 25.0, 0.0, zoom=4.6, pan_gal=(1.15, 0.45, 0.0)),
                    },
                    {
                        "id": "s3_bar_end_ansa",
                        "camera": orbit_cam(42.0, -18.0, 0.0, zoom=5.2, pan_gal=(0.92, 0.22, 0.0)),
                    },
                    {
                        "id": "s3_inner_resonance_ring",
                        "camera": orbit_cam(34.0, 50.0, 0.0, zoom=4.4, pan_gal=(0.0, 1.05, 0.0)),
                    },
                ],
            },
            "S4": {
                "label": "S4 Complex-scale (star-forming complexes, dust filaments)",
                "scale_regime": "sub_kpc_complex",
                "views": [
                    {
                        "id": "s4_hii_starforming_complex",
                        "camera": orbit_cam(35.0, 24.0, 0.0, zoom=18.0, pan_gal=(1.12, 0.44, 0.01), persp=0.045),
                    },
                    {
                        "id": "s4_concave_dust_filament",
                        "camera": orbit_cam(52.0, 18.0, 0.0, zoom=24.0, pan_gal=(0.96, 0.36, -0.01), persp=0.055),
                    },
                    {
                        "id": "s4_nuclear_dust_spiral",
                        "camera": orbit_cam(44.0, -30.0, 0.0, zoom=22.0, pan_gal=(0.18, -0.14, 0.0), persp=0.050),
                    },
                ],
            },
            "S5": {
                "label": "S5 Interior (inside disc: towards centre, along plane, out of plane, inside nebula)",
                "scale_regime": "interior_milky_way",
                "views": [
                    {
                        "id": "s5_towards_galactic_centre",
                        "camera": fly_cam((1.88, -0.36, 0.018), (0.0, 0.0, 0.0), fov_y_deg=68.0),
                    },
                    {
                        "id": "s5_along_spiral_arm_plane",
                        "camera": fly_cam((1.88, -0.36, 0.018), (1.05, 1.45, 0.010), fov_y_deg=65.0),
                    },
                    {
                        "id": "s5_out_of_galactic_plane_pole",
                        "camera": fly_cam((1.88, -0.36, 0.018), (1.68, -0.26, 2.45), fov_y_deg=65.0),
                    },
                    {
                        "id": "s5_inside_arm_nebula_pillars",
                        "camera": fly_cam((1.16, 0.45, 0.012), (1.01, 0.38, -0.004), fov_y_deg=60.0),
                    },
                ],
            },
            "S6": {
                "label": "S6 Continuous Fly-Through (S1 <-> S5 90-frame smooth trajectory)",
                "scale_regime": "continuous_multiscale_flythrough",
                "frames": build_s6_flythrough_frames(n_half=45, width=1920, height=1080),
            },
        },
    }
    sha = compute_checkpoints_sha256(spec_core)
    return {"checkpoints_sha256": sha, **spec_core}


def verify_checkpoints_file(path: Path = CHECKPOINTS_PATH) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    recorded_sha = data["checkpoints_sha256"]
    core = {k: v for k, v in data.items() if k != "checkpoints_sha256"}
    actual_sha = compute_checkpoints_sha256(core)
    if actual_sha != recorded_sha:
        raise RuntimeError(f"Frozen S1-S6 checkpoint hash mismatch: expected {recorded_sha}, got {actual_sha}")
    return {
        "verified": True,
        "checkpoints_sha256": actual_sha,
        "checkpoint_keys": list(data["checkpoints"].keys()),
        "s6_frame_count": len(data["checkpoints"]["S6"]["frames"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Write or verify frozen S1-S6 scale checkpoints.")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        print(json.dumps(verify_checkpoints_file(), indent=2))
        return 0
    if CHECKPOINTS_PATH.is_file():
        print("Frozen checkpoints file already exists; verifying immutability...")
        print(json.dumps(verify_checkpoints_file(), indent=2))
        return 0
    spec = build_checkpoints_spec()
    CHECKPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_PATH.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(verify_checkpoints_file(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
