#!/usr/bin/env python3
"""Golden render harness (migration step J0): pinned scenes, rerun variance, and a tolerance diff.

    golden.py capture [--out DIR]          # raster, scene, optics and display for every scene
    golden.py variance [--runs 5]          # capture the same tree N times; write the tolerances
    golden.py diff A B [--out DIR]         # per scene and tap, A is the reference
    golden.py check                        # capture the current tree and diff it against the anchor
                                           # (flake rule: racy-scene FAILs retried, 2 of 3 count)

capture, variance and check take `--web-root DIR` to render another renderer package than this
repo's web/ (e.g. Rosse's photoreal/); the capture's renderer_source then names that root and its
repo, and its commit is that repo's. `--entry headless` drives the package's headless entry (a
RendererSession with no UI, Rosse photoreal/ from J1) instead of the app; metadata records it.

Scenes live in configs/golden_scenes.yaml and render headless through
tools/realism_loop/webgpu_batch_render.mjs, which builds the current tree. Each linear tap
gets a fresh browser session, with a screenshot of the display canvas in the 'raster' job.
The 'optics' tap follows global PSF convolution and precedes detector noise and display.
Use --allow-legacy-optics to capture a historical renderer that explicitly rejects optics.
The check command also allows this for scenes whose anchor predates the tap.
Linear taps are stored as (3, H, W) float32 .npy in the readback's units. Rosse's three linear
taps share a zoom-relative flux scale. The display tap is the 8-bit canvas PNG, read back as
[0, 1]. A scene can document expected
PSF flux loss outside the frame in its `optics_frame_edge_loss` field (a reason in prose).

Each job first renders `settle_frames` display frames: the LOD hierarchy and camera starfield
fill in over display frames under a wall-clock budget, and the default 3 left the resident set
timing-dependent. At 60 every scene that is not tile-racy is bit-identical across reruns and
byte-identical to a 120-frame settle.

Tolerances come from the measured rerun variance (configs/golden_tolerances.json): for each
scene, tap and metric, tol = max(factor x worst pairwise spread, a named floor), with spreads
pooled across bands, centroid axes and second moments, and across the linear taps of
a scene that races anywhere. Bit-identical reruns are recorded as exact, so the diff can say
IDENTICAL as well as PASS/FAIL and flags any change on a scene that never varied; the floors
exist because J2-J4 may legitimately reorder float operations.

Captures go to datasets/splat_realism_bench/golden/<capture id>/ (gitignored). The capture id is
the commit, plus the web/ input hash when web/ is dirty, so a dirty tree never lands on a clean
anchor. Every GPU run holds the shared mkdir lock datasets/splat_realism_bench/.gpu.lock.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
GOLDEN_DIR = BENCH_DIR / "golden"
GPU_LOCK_PATH = BENCH_DIR / ".gpu.lock"
SCENES_PATH = REPO_ROOT / "configs" / "golden_scenes.yaml"
TOLERANCES_PATH = REPO_ROOT / "configs" / "golden_tolerances.json"
CHECKPOINTS_PATH = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
BATCH_RENDERER = REPO_ROOT / "tools" / "realism_loop" / "webgpu_batch_render.mjs"

LINEAR_TAPS = ("raster", "scene", "optics")
TAPS = (*LINEAR_TAPS, "display")
LOCK_STALE_SEC = 30 * 60
PSF_FLUX_RTOL = 1e-3
PSF_NEGATIVE_RTOL = 1e-6

# --------------------------------------------------------------------------- scene spec


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SceneSpec(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    preset: str
    seed: int = Field(ge=0)
    # A frozen checkpoint reference ("S2/<view id>", "S6/frame/<n>") or an explicit camera patch.
    camera: str | dict[str, Any]
    bands: tuple[str, str, str]
    survey: str | None = None
    params: dict[str, Any] = {}
    obs: dict[str, Any] = {}
    optics_frame_edge_loss: str | None = None

    @field_validator("optics_frame_edge_loss")
    @classmethod
    def _edge_loss_reason(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("Document the reason for frame-edge flux loss")
        return v.strip() if v is not None else None

    @field_validator("params")
    @classmethod
    def _seed_once(cls, v: dict[str, Any]) -> dict[str, Any]:
        if "seed" in v:
            raise ValueError("Pin the seed with `seed:`, not inside params")
        return v


class GoldenConfig(_Strict):
    anchor: str | None
    resolution: int = Field(ge=64, le=2048)
    # Display frames before the readback; the LOD hierarchy's resident set depends on them.
    settle_frames: int = Field(default=3, ge=1, le=600)
    obs_defaults: dict[str, Any]
    scenes: list[SceneSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _valid(self) -> GoldenConfig:
        ids = [s.id for s in self.scenes]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"Duplicate scene ids: {dupes}")
        # Auto exposure meters the previous frame, so its output depends on session history.
        for s in self.scenes:
            obs = {**self.obs_defaults, **s.obs}
            if obs.get("autoExposure") is not False or "exposureScale" not in obs:
                raise ValueError(f"Scene {s.id!r} must pin autoExposure: false and exposureScale")
        return self


def load_config(path: Path = SCENES_PATH) -> GoldenConfig:
    return GoldenConfig.model_validate(yaml.safe_load(path.read_text()))


def load_checkpoints(path: Path = CHECKPOINTS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text())["checkpoints"]


def resolve_camera(ref: str | dict[str, Any], checkpoints: dict[str, Any]) -> dict[str, Any]:
    """Resolve a checkpoint reference, dropping its frozen 1920x1080 size (the tap size rules)."""
    if isinstance(ref, dict):
        camera = dict(ref)
    else:
        parts = ref.split("/")
        group = checkpoints.get(parts[0])
        if group is None:
            raise KeyError(f"Unknown checkpoint group in camera {ref!r}")
        if len(parts) == 3 and parts[1] == "frame":
            frames = {f["frame_index"]: f for f in group.get("frames", [])}
            entry = frames.get(int(parts[2]))
        elif len(parts) == 2:
            entry = next((v for v in group.get("views", []) if v["id"] == parts[1]), None)
        else:
            raise ValueError(f"Camera reference {ref!r} is not GROUP/view or GROUP/frame/N")
        if entry is None:
            raise KeyError(f"Camera reference {ref!r} not found in the frozen checkpoints")
        camera = dict(entry["camera"])
    camera.pop("width", None)
    camera.pop("height", None)
    return camera


def resolve_scene(
    scene: SceneSpec, cfg: GoldenConfig, checkpoints: dict[str, Any]
) -> dict[str, Any]:
    """The full renderer input for one scene; its canonical hash is the scene hash."""
    return {
        "preset": scene.preset,
        "surveyPreset": scene.survey,
        "params": {**scene.params, "seed": scene.seed},
        "obs": {**cfg.obs_defaults, **scene.obs},
        "camera": resolve_camera(scene.camera, checkpoints),
        "bandIds": list(scene.bands),
        "resolution": cfg.resolution,
        "settleFrames": cfg.settle_frames,
    }


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def build_jobs(cfg: GoldenConfig, checkpoints: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    jobs = []
    for scene in cfg.scenes:
        r = resolve_scene(scene, cfg, checkpoints)
        base = {
            "preset": r["preset"],
            "params": r["params"],
            "obs": r["obs"],
            "camera": r["camera"],
            "linearWidth": cfg.resolution,
            "linearHeight": cfg.resolution,
            "bandIds": r["bandIds"],
            "geometryPolicy": "literal",
            "echoState": True,
            "settleFrames": cfg.settle_frames,
        }
        if r["surveyPreset"]:
            base["surveyPreset"] = r["surveyPreset"]
        if r["camera"].get("mode"):
            base["cameraMode"] = r["camera"]["mode"]
        for tap in LINEAR_TAPS:
            job = {
                **base,
                "id": f"{scene.id}:{tap}",
                "linearStage": tap,
                "linearOutPath": str(out / scene.id / f"{tap}.f32"),
            }
            if tap == "raster":
                job["pngOutPath"] = str(out / scene.id / "display.png")
            if tap == "optics":
                job["reportUnsupportedStage"] = True
            jobs.append(job)
    return jobs


# --------------------------------------------------------------------------- GPU lock


@contextmanager
def gpu_lock(
    path: Path = GPU_LOCK_PATH,
    *,
    owner: str = "golden",
    stale_sec: float = LOCK_STALE_SEC,
    timeout_sec: float = 3 * 3600,
    backoff_max_sec: float = 30.0,
) -> Iterator[Path]:
    """Exclusive GPU access shared with the other loop agents: mkdir is atomic, a lock older than
    `stale_sec` (directory mtime) is presumed dead and broken. Only a lock we own is removed."""
    token = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"
    deadline = time.monotonic() + timeout_sec
    delay = 0.5
    while True:
        try:
            path.mkdir(parents=False)
            break
        except FileExistsError:
            age = time.time() - path.stat().st_mtime if path.exists() else 0.0
            if age > stale_sec:
                print(f"Breaking stale GPU lock {path} ({age / 60:.0f} min old)", file=sys.stderr)
                shutil.rmtree(path, ignore_errors=True)
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"GPU lock {path} still held after {timeout_sec:.0f} s"
                ) from None
            time.sleep(delay)
            delay = min(delay * 2, backoff_max_sec)
    (path / "owner.json").write_text(
        json.dumps(
            {
                "token": token,
                "owner": owner,
                "pid": os.getpid(),
                "acquired_utc": datetime.now(UTC).isoformat(),
            }
        )
    )
    prev_term = signal.getsignal(signal.SIGTERM)

    def _term(signum: int, frame: Any) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _term)
    try:
        yield path
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        try:
            held = json.loads((path / "owner.json").read_text()).get("token")
        except (OSError, ValueError):
            held = None
        if held == token:
            shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- image I/O


def read_png(path: Path) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def write_png(path: Path, chw: np.ndarray) -> None:
    from PIL import Image

    u8 = np.clip(np.round(chw.transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, "RGB").save(path)


def asinh_preview(linear: np.ndarray, soft: float | None = None) -> np.ndarray:
    """Bands are stored blue to red, so the preview's RGB is the planes reversed."""
    x = np.nan_to_num(linear.astype(np.float64))
    if soft is None:
        soft = max(float(np.percentile(np.abs(x), 99.5)) * 0.05, 1e-12)
    top = max(float(np.max(np.arcsinh(x / soft))), 1e-12)
    return np.clip(np.arcsinh(x / soft) / top, 0.0, 1.0)[::-1]


def load_tap(capture: Path, scene_id: str, tap: str) -> np.ndarray:
    if tap == "display":
        return read_png(capture / scene_id / "display.png")
    return np.load(capture / scene_id / f"{tap}.npy")


def has_optics(capture: Path, meta: dict[str, Any], scene_id: str) -> bool:
    """A declared tap is expected even if its file is missing."""
    return "optics" in meta.get("taps", ()) or (capture / scene_id / "optics.npy").is_file()


def optics_physics(
    scene: np.ndarray, optics: np.ndarray, edge_loss: str | None = None
) -> dict[str, Any]:
    """Check the PSF on the captured grid; a zero scene sum has no defined ratio."""
    if scene.shape != optics.shape or scene.ndim != 3 or scene.shape[0] != 3:
        return {"failed": [f"invalid scene/optics shapes {scene.shape} and {optics.shape}"]}
    failed = []
    ratios: list[float | None] = []
    for band, (before, after) in enumerate(zip(scene, optics, strict=True)):
        if not np.isfinite(before).all() or not np.isfinite(after).all():
            failed.append(f"band {band} has non-finite scene or optics pixels")
            ratios.append(None)
            continue
        scene_sum = float(before.sum(dtype=np.float64))
        optics_sum = float(after.sum(dtype=np.float64))
        ratios.append(optics_sum / scene_sum if scene_sum else None)
        if not edge_loss and abs(optics_sum - scene_sum) > PSF_FLUX_RTOL * abs(scene_sum):
            failed.append(f"band {band} flux differs by more than {PSF_FLUX_RTOL:g} relative")
        minimum = float(after.min())
        limit = -PSF_NEGATIVE_RTOL * max(float(after.max()), 0.0)
        if minimum < limit:
            failed.append(f"band {band} negative optics pixel {minimum:.6g} below {limit:.6g}")
    return {"flux_ratio": ratios, "frame_edge_loss": edge_loss, "failed": failed}


def print_optics_physics(label: str, detail: dict[str, Any]) -> None:
    status = "FAIL" if detail["failed"] else "PASS"
    print(f"{label} PSF {status}", end="")
    if "flux_ratio" in detail:
        ratios = ", ".join("undefined" if r is None else f"{r:.9g}" for r in detail["flux_ratio"])
        print(f" | optics/scene band sums [{ratios}]", end="")
    if reason := detail.get("frame_edge_loss"):
        print(f" | flux check skipped for frame-edge loss ({reason})", end="")
    for failure in detail["failed"]:
        print(f" | {failure}", end="")
    print()


# --------------------------------------------------------------------------- metrics

# How each scalar metric's change is measured: relative to the reference, absolute, or (second
# moments) relative to the reference's trace so a near-zero cross moment stays well posed.
MetricKind = Literal["rel", "abs", "trace"]
SCALAR_METRICS: dict[str, MetricKind] = {
    "flux_0": "rel",
    "flux_1": "rel",
    "flux_2": "rel",
    "colour_01": "abs",
    "cx": "abs",
    "cy": "abs",
    "mxx": "trace",
    "myy": "trace",
    "mxy": "trace",
    "r50": "abs",
}
PAIR_METRICS = ("max_abs_diff_rel", "psnr", "ssim")


def image_metrics(img: np.ndarray) -> dict[str, float | None]:
    """Photometry and shape of a (3, H, W) image. Shape metrics use the band sum clipped at zero;
    they are None (undefined, never a silent 0) when the image carries no positive flux."""
    x = np.nan_to_num(np.asarray(img, dtype=np.float64))
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError(f"Expected (3, H, W), got {x.shape}")
    flux = x.sum(axis=(1, 2))
    out: dict[str, float | None] = {f"flux_{i}": float(flux[i]) for i in range(3)}
    out["colour_01"] = (
        float(-2.5 * np.log10(flux[0] / flux[1])) if flux[0] > 0 and flux[1] > 0 else None
    )
    w = np.clip(x.sum(axis=0), 0.0, None)
    total = float(w.sum())
    if total <= 0.0:
        return out | dict.fromkeys(("cx", "cy", "mxx", "myy", "mxy", "r50"))
    yy, xx = np.indices(w.shape, dtype=np.float64)
    cx = float((w * xx).sum() / total)
    cy = float((w * yy).sum() / total)
    dx, dy = xx - cx, yy - cy
    out |= {
        "cx": cx,
        "cy": cy,
        "mxx": float((w * dx * dx).sum() / total),
        "myy": float((w * dy * dy).sum() / total),
        "mxy": float((w * dx * dy).sum() / total),
        "r50": half_light_radius(w, cx, cy),
    }
    return out


def half_light_radius(w: np.ndarray, cx: float, cy: float) -> float:
    """Circular growth-curve radius enclosing half the (non-negative) light, interpolated."""
    yy, xx = np.indices(w.shape, dtype=np.float64)
    r = np.hypot(xx - cx, yy - cy).ravel()
    order = np.argsort(r, kind="stable")
    r, cum = r[order], np.cumsum(w.ravel()[order])
    half = 0.5 * cum[-1]
    i = int(np.searchsorted(cum, half))
    if i == 0:
        return float(r[0])
    c0, c1 = cum[i - 1], cum[i]
    t = (half - c0) / (c1 - c0) if c1 > c0 else 0.0
    return float(r[i - 1] + t * (r[i] - r[i - 1]))


def metric_change(name: str, a: dict[str, float | None], b: dict[str, float | None]) -> float:
    """Change of metric `name` from reference `a` to `b`; 0 when both are undefined, inf when
    only one is."""
    va, vb = a[name], b[name]
    if va is None or vb is None:
        return 0.0 if va is None and vb is None else math.inf
    d = abs(vb - va)
    if d == 0.0:
        return 0.0
    kind = SCALAR_METRICS[name]
    if kind == "rel":
        return d / abs(va) if va != 0 else math.inf
    if kind == "trace":
        tr = (a["mxx"] or 0.0) + (a["myy"] or 0.0)
        return d / tr if tr > 0 else math.inf
    return d


def _box_mean(x: np.ndarray, k: int) -> np.ndarray:
    c = np.pad(np.cumsum(np.cumsum(x, axis=-2), axis=-1), ((0, 0), (1, 0), (1, 0)))
    s = c[:, k:, k:] - c[:, :-k, k:] - c[:, k:, :-k] + c[:, :-k, :-k]
    return s / (k * k)


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0, k: int = 7) -> float:
    """Mean SSIM (Wang et al. 2004) over planes with a k x k box window; inputs are (3, H, W)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ma, mb = _box_mean(a, k), _box_mean(b, k)
    va = _box_mean(a * a, k) - ma * ma
    vb = _box_mean(b * b, k) - mb * mb
    cov = _box_mean(a * b, k) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(s.mean())


def compare_images(a: np.ndarray, b: np.ndarray, tap: str) -> dict[str, float]:
    """Pixel agreement of `b` against reference `a`. Linear taps compare in a shared asinh
    stretch set by `a` (raw HDR SSIM is all star cores); PSNR uses the reference's peak."""
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch {a.shape} vs {b.shape}")
    a64 = np.nan_to_num(a.astype(np.float64))
    b64 = np.nan_to_num(b.astype(np.float64))
    diff = np.abs(b64 - a64)
    peak = 1.0 if tap == "display" else max(float(np.abs(a64).max()), 1e-30)
    mse = float((diff * diff).mean())
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(peak * peak / mse)
    if tap == "display":
        sa, sb = a64, b64
    else:
        soft = np.maximum(np.percentile(np.abs(a64), 99.5, axis=(1, 2)) * 0.05, 1e-12)[
            :, None, None
        ]
        top = np.maximum(np.arcsinh(np.abs(a64) / soft).max(axis=(1, 2)), 1e-12)[:, None, None]
        sa, sb = np.arcsinh(a64 / soft) / top, np.arcsinh(b64 / soft) / top
    return {
        "max_abs_diff": float(diff.max()),
        "max_abs_diff_rel": float(diff.max() / peak),
        "psnr": psnr,
        "ssim": 1.0 if mse == 0.0 else ssim(sa, sb),
    }


# --------------------------------------------------------------------------- tolerances

# Floors keep a bit-identical scene from demanding bit-identity forever: J2-J4 may reorder float
# sums. Linear floors sit a few f32 ulps of a full-frame sum above zero; display floors allow
# one 8-bit code of rounding (1.5 codes, so float error at exactly one code never fails).
# `psnr`/`ssim` floors are minimums, the rest maximums.
DEFAULT_FLOORS: dict[str, dict[str, float]] = {
    "linear": {
        "flux_0": 1e-5,
        "flux_1": 1e-5,
        "flux_2": 1e-5,
        "colour_01": 1e-5,
        "cx": 1e-3,
        "cy": 1e-3,
        "mxx": 1e-5,
        "myy": 1e-5,
        "mxy": 1e-5,
        "r50": 1e-3,
        "max_abs_diff_rel": 1e-5,
        "psnr": 90.0,
        "ssim": 0.99999,
    },
    "display": {
        "flux_0": 1e-4,
        "flux_1": 1e-4,
        "flux_2": 1e-4,
        "colour_01": 1e-4,
        "cx": 1e-2,
        "cy": 1e-2,
        "mxx": 1e-4,
        "myy": 1e-4,
        "mxy": 1e-4,
        "r50": 1e-2,
        "max_abs_diff_rel": 1.5 / 255.0,
        "psnr": 60.0,
        "ssim": 0.9999,
    },
}
DEFAULT_FACTOR = 3.0


def floor_group(tap: str) -> str:
    return "display" if tap == "display" else "linear"


@dataclass(frozen=True)
class Spread:
    """Worst rerun disagreement of one scene/tap across all pairs of runs."""

    scalars: dict[str, float]
    max_abs_diff_rel: float
    psnr: float
    ssim: float
    bit_identical: bool


def measure_spread(images: Sequence[np.ndarray], tap: str) -> Spread:
    if len(images) < 2:
        raise ValueError("Rerun variance needs at least two captures")
    metrics = [image_metrics(im) for im in images]
    scalars = dict.fromkeys(SCALAR_METRICS, 0.0)
    worst = {"max_abs_diff_rel": 0.0, "psnr": math.inf, "ssim": 1.0}
    for i, j in itertools.permutations(range(len(images)), 2):
        for m in SCALAR_METRICS:
            scalars[m] = max(scalars[m], metric_change(m, metrics[i], metrics[j]))
        c = compare_images(images[i], images[j], tap)
        worst["max_abs_diff_rel"] = max(worst["max_abs_diff_rel"], c["max_abs_diff_rel"])
        worst["psnr"] = min(worst["psnr"], c["psnr"])
        worst["ssim"] = min(worst["ssim"], c["ssim"])
    identical = all(np.array_equal(images[0], im, equal_nan=True) for im in images[1:])
    return Spread(scalars, worst["max_abs_diff_rel"], worst["psnr"], worst["ssim"], identical)


# A tile race moves every band, both centroid axes and all second moments together, so their
# spreads are pooled: n reruns sample each of them, not just the one that happened to move most.
METRIC_GROUPS = (("flux_0", "flux_1", "flux_2"), ("cx", "cy"), ("mxx", "myy", "mxy"))


def pool_spreads(spreads: Sequence[Spread]) -> Spread:
    """Worst case over several spreads (e.g. the raster and scene taps, which share the raster)."""
    return Spread(
        {m: max(s.scalars[m] for s in spreads) for m in SCALAR_METRICS},
        max(s.max_abs_diff_rel for s in spreads),
        min(s.psnr for s in spreads),
        min(s.ssim for s in spreads),
        all(s.bit_identical for s in spreads),
    )


def tolerance_from_spread(
    spread: Spread,
    floors: dict[str, float],
    factor: float = DEFAULT_FACTOR,
    basis: Spread | None = None,
) -> dict[str, Any]:
    """tol = max(factor x spread, floor) for change metrics; for PSNR and SSIM the threshold is
    the lower of the floor and the worst rerun value widened by the same factor. Tolerances come
    from `basis` (default: `spread`) with METRIC_GROUPS pooled; `spread` is what is reported."""
    b = basis or spread
    pooled = dict(b.scalars)
    for group in METRIC_GROUPS:
        worst = max(b.scalars[m] for m in group)
        pooled.update(dict.fromkeys(group, worst))
    tol: dict[str, Any] = {"bit_identical": spread.bit_identical, "metrics": {}}
    for m, s in spread.scalars.items():
        tol["metrics"][m] = {
            "spread": _json_num(s),
            "tol": _json_num(max(factor * pooled[m], floors[m])),
        }
    tol["metrics"]["max_abs_diff_rel"] = {
        "spread": spread.max_abs_diff_rel,
        "tol": max(factor * b.max_abs_diff_rel, floors["max_abs_diff_rel"]),
    }
    psnr_min = (
        floors["psnr"]
        if math.isinf(b.psnr)
        else min(floors["psnr"], b.psnr - 20.0 * math.log10(factor))
    )
    tol["metrics"]["psnr"] = {"worst": _json_num(spread.psnr), "min": psnr_min}
    tol["metrics"]["ssim"] = {
        "worst": spread.ssim,
        "min": min(floors["ssim"], 1.0 - factor * (1.0 - b.ssim)),
    }
    return tol


def _json_num(x: float) -> float | str:
    return "inf" if math.isinf(x) else x


def _num(x: float | str) -> float:
    return math.inf if x == "inf" else float(x)


def default_tolerance(tap: str) -> dict[str, Any]:
    """Floor-only tolerance for a scene with no measured variance yet."""
    zero = Spread(dict.fromkeys(SCALAR_METRICS, 0.0), 0.0, math.inf, 1.0, True)
    t = tolerance_from_spread(zero, DEFAULT_FLOORS[floor_group(tap)])
    t["measured"] = False
    return t


Status = Literal["IDENTICAL", "PASS", "FAIL"]


def judge(
    ref: np.ndarray, new: np.ndarray, tap: str, tol: dict[str, Any]
) -> tuple[Status, dict[str, Any]]:
    """Compare one tap against its reference under `tol`; returns the status and every number."""
    if ref.shape != new.shape:
        return "FAIL", {"error": f"shape {ref.shape} vs {new.shape}"}
    ma, mb = image_metrics(ref), image_metrics(new)
    pair = compare_images(ref, new, tap)
    changes = {m: metric_change(m, ma, mb) for m in SCALAR_METRICS}
    failed = [m for m, d in changes.items() if d > _num(tol["metrics"][m]["tol"])]
    if pair["max_abs_diff_rel"] > tol["metrics"]["max_abs_diff_rel"]["tol"]:
        failed.append("max_abs_diff_rel")
    if pair["psnr"] < tol["metrics"]["psnr"]["min"]:
        failed.append("psnr")
    if pair["ssim"] < tol["metrics"]["ssim"]["min"]:
        failed.append("ssim")
    identical = bool(np.array_equal(ref, new, equal_nan=True))
    status: Status = "IDENTICAL" if identical else ("FAIL" if failed else "PASS")
    detail = {
        "ref": ma,
        "new": mb,
        "changes": {m: _json_num(d) for m, d in changes.items()},
        **{k: _json_num(v) for k, v in pair.items()},
        "failed": failed,
    }
    return status, detail


# --------------------------------------------------------------------------- capture


def capture_id(source: dict[str, Any]) -> str:
    cid = str(source["commit"])[:12]
    if source.get("webDirty"):
        cid += f"-dirty-{str(source['webInputSha256'])[:8]}"
    # Another repo's commit must never pass for one of ours (an anchor is a bare commit id).
    if source.get("webRoot"):
        cid = f"{Path(str(source['webRoot'])).name}-{cid}"
    return cid


Entry = Literal["app", "headless"]


def _render(
    jobs: list[dict[str, Any]],
    cfg: GoldenConfig,
    work: Path,
    web_root: Path | None = None,
    entry: Entry = "app",
) -> dict[str, Any]:
    spec_path = work / "batch_spec.json"
    report_path = work / "batch_report.json"
    spec: dict[str, Any] = {
        "stateMode": "independent",
        "viewportWidth": cfg.resolution,
        "viewportHeight": cfg.resolution,
        "jobs": jobs,
    }
    if entry != "app":
        spec["entry"] = entry
    spec_path.write_text(json.dumps(spec, indent=1))
    root = ["--web-root", str(web_root.resolve())] if web_root is not None else []
    subprocess.run(
        ["node", str(BATCH_RENDERER), *root, str(spec_path), str(report_path)],
        cwd=REPO_ROOT,
        check=True,
    )
    return json.loads(report_path.read_text())


def capture(
    out: Path | None = None,
    *,
    cfg: GoldenConfig | None = None,
    root: Path = GOLDEN_DIR,
    lock_path: Path = GPU_LOCK_PATH,
    web_root: Path | None = None,
    entry: Entry = "app",
    allow_legacy_optics: bool = False,
    enforce_physics: bool = True,
) -> Path:
    """Render every scene once and return the capture directory. An existing capture is never
    overwritten. Keep completed captures that fail the PSF checks for inspection.
    The check command defers the physics verdict to diff."""
    cfg = cfg or load_config()
    checkpoints = load_checkpoints()
    if out is not None and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Capture directory {out} is not empty")
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="_staging-", dir=root))
    try:
        jobs = build_jobs(cfg, checkpoints, staging)
        t0 = time.monotonic()
        with gpu_lock(lock_path, owner="golden capture"):
            report = _render(jobs, cfg, staging, web_root, entry)
        elapsed = time.monotonic() - t0
        if not report.get("ok"):
            raise RuntimeError("Batch renderer reported failure")
        results = {r["id"]: r for r in report["results"]}
        missing_optics = [
            s.id
            for s in cfg.scenes
            if results[f"{s.id}:optics"].get("unsupportedStage") == "optics"
        ]
        linear_taps = LINEAR_TAPS
        if missing_optics:
            if not allow_legacy_optics or len(missing_optics) != len(cfg.scenes):
                raise RuntimeError(
                    "Renderer rejected the required optics stage for " + ", ".join(missing_optics)
                )
            print("WARNING: Legacy renderer rejected optics; it was omitted from the capture")
            linear_taps = ("raster", "scene")
        scenes_meta = {}
        physics_failures = []
        for scene in cfg.scenes:
            resolved = resolve_scene(scene, cfg, checkpoints)
            states = []
            linear = {}
            for tap in linear_taps:
                raw = staging / scene.id / f"{tap}.f32"
                res = cfg.resolution
                arr = np.fromfile(raw, dtype="<f4").reshape(3, res, res)
                linear[tap] = arr
                np.save(staging / scene.id / f"{tap}.npy", arr)
                write_png(staging / scene.id / f"{tap}_preview.png", asinh_preview(arr))
                raw.unlink()
                states.append(results[f"{scene.id}:{tap}"]["state"])
            seed = states[0]["params"]["seed"]
            if seed != scene.seed:
                raise RuntimeError(
                    f"Scene {scene.id}: renderer resolved seed {seed}, spec {scene.seed}"
                )
            obs = states[0]["obs"]
            if obs.get("autoExposure") is not False or obs.get("exposureScale") != resolved[
                "obs"
            ].get("exposureScale"):
                raise RuntimeError(f"Scene {scene.id}: exposure not pinned in the renderer state")
            r = results[f"{scene.id}:raster"]
            state_hash = canonical_hash(states[0])
            scenes_meta[scene.id] = {
                "scene_hash": canonical_hash(resolved),
                "resolved_state_hash": state_hash,
                "state_consistent_across_taps": all(
                    canonical_hash(state) == state_hash for state in states[1:]
                ),
                "spec": resolved,
                "resolved_state": states[0],
                "optics_frame_edge_loss": scene.optics_frame_edge_loss,
                "elapsed_ms": {t: results[f"{scene.id}:{t}"]["elapsedMs"] for t in linear_taps},
                "active_splats": (r.get("telemetry") or {}).get("activeSplatCount"),
            }
            if "optics" in linear:
                physics = optics_physics(
                    linear["scene"], linear["optics"], scene.optics_frame_edge_loss
                )
                scenes_meta[scene.id]["optics_physics"] = physics
                if enforce_physics:
                    print_optics_physics(f"{scene.id}/optics", physics)
                if physics["failed"]:
                    physics_failures.append(scene.id)
        source = report["rendererSource"]
        first = results[f"{cfg.scenes[0].id}:raster"]
        meta = {
            "capture_id": capture_id(source),
            "captured_utc": datetime.now(UTC).isoformat(),
            "renderer_source": source,
            **({"entry": entry} if entry != "app" else {}),
            "browser_version": report.get("browserVersion"),
            "gpu_adapter": first.get("adapter"),
            "host": {"platform": sys.platform, "machine": os.uname().machine},
            "resolution": cfg.resolution,
            "taps": [*linear_taps, "display"],
            "scenes_config_hash": canonical_hash(cfg.model_dump()),
            "elapsed_sec": round(elapsed, 1),
            "gpu_warnings": report.get("gpuWarnings", []),
            "scenes": scenes_meta,
        }
        (staging / "metadata.json").write_text(json.dumps(meta, indent=1))
        (staging / "batch_spec.json").unlink()
        dest = out or root / meta["capture_id"]
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"Capture {dest} exists; pass --out to capture elsewhere")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.rmdir()
        shutil.move(staging, dest)
        print(f"Captured {len(cfg.scenes)} scenes in {elapsed:.0f} s -> {dest}")
        if enforce_physics and physics_failures:
            raise RuntimeError("Optics physics checks failed for " + ", ".join(physics_failures))
        return dest
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


# --------------------------------------------------------------------------- variance


def variance(
    runs: Sequence[Path], *, factor: float = DEFAULT_FACTOR, tolerances_out: Path | None = None
) -> dict[str, Any]:
    """Per scene and tap rerun spread across `runs` (captures of the same tree), and the
    tolerances derived from it."""
    metas = [json.loads((r / "metadata.json").read_text()) for r in runs]
    # Same renderer inputs, not same commit: other agents commit non-web files between captures.
    trees = {m["renderer_source"].get("webInputSha256", m["capture_id"]) for m in metas}
    if len(trees) != 1:
        raise ValueError(f"Variance runs must capture one tree, got {sorted(trees)}")
    scenes = list(metas[0]["scenes"])
    table: dict[str, Any] = {}
    for sid in scenes:
        if len({m["scenes"][sid]["scene_hash"] for m in metas}) != 1:
            raise ValueError(f"Scene {sid!r} spec differs between variance runs")
        hashes = {m["scenes"][sid]["resolved_state_hash"] for m in metas}
        table[sid] = {
            "scene_hash": metas[0]["scenes"][sid]["scene_hash"],
            "resolved_state_stable": len(hashes) == 1,
        }
        optics_present = {has_optics(r, m, sid) for r, m in zip(runs, metas, strict=True)}
        if len(optics_present) != 1:
            raise ValueError(f"Scene {sid!r} has inconsistent optics availability across runs")
        taps = TAPS if True in optics_present else ("raster", "scene", "display")
        spreads = {tap: measure_spread([load_tap(r, sid, tap) for r in runs], tap) for tap in taps}
        # A scene that races anywhere races in its raster pass, which all linear taps contain:
        # a tap that happened to repeat across n runs is not evidence it always will.
        racy = not all(sp.bit_identical for sp in spreads.values())
        linear_basis = pool_spreads([spreads[t] for t in LINEAR_TAPS if t in spreads])
        table[sid]["racy"] = racy
        for tap in taps:
            basis = linear_basis if racy and tap in LINEAR_TAPS else spreads[tap]
            table[sid][tap] = tolerance_from_spread(
                spreads[tap], DEFAULT_FLOORS[floor_group(tap)], factor, basis
            )
            table[sid][tap]["measured"] = True
    doc = {
        "schema": 1,
        "derived_from": {
            "capture_id": metas[0]["capture_id"],
            "runs": [
                str(r.relative_to(REPO_ROOT)) if r.is_relative_to(REPO_ROOT) else str(r)
                for r in runs
            ],
            "n_runs": len(runs),
            "browser_version": metas[0]["browser_version"],
            "gpu_adapter": metas[0]["gpu_adapter"],
            "measured_utc": datetime.now(UTC).isoformat(),
        },
        "factor": factor,
        "floors": DEFAULT_FLOORS,
        "rule": "tol = max(factor * worst pairwise rerun spread, floor), spreads pooled within "
        "metric groups (bands, centroid axes, second moments) and, for racy scenes, across the "
        "linear taps; psnr/ssim minimums are min(floor, worst value widened by factor)",
        "scenes": table,
    }
    if tolerances_out is not None:
        tolerances_out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def print_variance(doc: dict[str, Any]) -> None:
    print(
        f"\nRerun variance over {doc['derived_from']['n_runs']} captures of "
        f"{doc['derived_from']['capture_id']}"
    )
    print(
        f"{'scene':26} {'tap':8} {'bits':5} {'flux_1':>9} {'r50':>9} {'col01':>9} "
        f"{'cx':>9} {'maxabs':>9} {'psnr':>7} {'ssim':>9}"
    )
    for sid, row in doc["scenes"].items():
        for tap in TAPS:
            if tap not in row:
                continue
            t = row[tap]
            m = t["metrics"]
            print(
                f"{sid:26} {tap:8} {'same' if t['bit_identical'] else 'DIFF':5} "
                f"{_fmt(m['flux_1']['spread'])} {_fmt(m['r50']['spread'])} "
                f"{_fmt(m['colour_01']['spread'])} {_fmt(m['cx']['spread'])} "
                f"{_fmt(m['max_abs_diff_rel']['spread'])} {_fmt_db(m['psnr']['worst'])} "
                f"{m['ssim']['worst']:9.6f}"
            )
        if not row["resolved_state_stable"]:
            print(f"{'':26} resolved renderer state differs between runs")


def _fmt(x: float | str) -> str:
    v = _num(x)
    return f"{v:9.2e}" if v else f"{0:9d}"


def _fmt_db(x: float | str) -> str:
    v = _num(x)
    return f"{'inf':>7}" if math.isinf(v) else f"{v:7.1f}"


# --------------------------------------------------------------------------- diff


def load_tolerances(path: Path = TOLERANCES_PATH) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.exists() else None


def diff(
    a: Path,
    b: Path,
    *,
    tolerances: dict[str, Any] | None = None,
    out: Path | None = None,
    scenes: Sequence[str] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Compare capture `b` against reference `a`. Returns (all passed, report). `scenes` limits
    the comparison to those scenes (a flake-rule recapture renders only the suspects)."""
    ma = json.loads((a / "metadata.json").read_text())
    mb = json.loads((b / "metadata.json").read_text())
    if scenes is not None:
        keep = set(scenes)
        ma = {**ma, "scenes": {k: v for k, v in ma["scenes"].items() if k in keep}}
        mb = {**mb, "scenes": {k: v for k, v in mb["scenes"].items() if k in keep}}
    warnings = []
    for key in ("browser_version", "gpu_adapter", "resolution"):
        if ma.get(key) != mb.get(key):
            warnings.append(f"{key} differs: {ma.get(key)} vs {mb.get(key)}")
    if tolerances is None:
        warnings.append("No configs/golden_tolerances.json; using floors only")
    rows = []
    physics_rows = []
    for sid in sorted(set(ma["scenes"]) | set(mb["scenes"]), key=_scene_order(ma, mb)):
        if sid not in ma["scenes"] or sid not in mb["scenes"]:
            rows.append(
                {
                    "scene": sid,
                    "tap": "-",
                    "status": "FAIL",
                    "detail": {"error": f"missing from {'A' if sid not in ma['scenes'] else 'B'}"},
                }
            )
            continue
        sa, sb = ma["scenes"][sid], mb["scenes"][sid]
        spec_note = None
        if sa["scene_hash"] != sb["scene_hash"]:
            spec_note = "scene spec changed"
        elif sa["resolved_state_hash"] != sb["resolved_state_hash"]:
            spec_note = "resolved renderer state changed"
        optics = {}
        for side, path, scene_meta in (("A", a, sa), ("B", b, sb)):
            if (path / sid / "optics.npy").is_file():
                optics[side] = load_tap(path, sid, "optics")
                physics_rows.append(
                    {
                        "scene": sid,
                        "capture": side,
                        "detail": optics_physics(
                            load_tap(path, sid, "scene"),
                            optics[side],
                            scene_meta.get("optics_frame_edge_loss"),
                        ),
                    }
                )
        missing = [
            side
            for side, path, meta in (("A", a, ma), ("B", b, mb))
            if has_optics(path, meta, sid) and side not in optics
        ]
        scene_tol = (tolerances or {}).get("scenes", {}).get(sid, {})
        if scene_tol and scene_tol.get("scene_hash") != sb["scene_hash"]:
            warnings.append(f"{sid}: tolerances were measured on another scene spec; floors only")
            scene_tol = {}
        for tap in TAPS:
            if tap == "optics" and len(optics) != 2:
                status = "FAIL"
                if missing:
                    detail = {"error": f"optics.npy missing from {', '.join(missing)}"}
                elif "A" in optics:
                    detail = {"error": "candidate has no optics tap required by the anchor"}
                else:
                    status = "NO-ANCHOR"
                    detail = {"reason": "anchor predates the optics tap"}
                rows.append({"scene": sid, "tap": tap, "status": status, "detail": detail})
                continue
            tol = scene_tol.get(tap) or default_tolerance(tap)
            ref, new = (
                (optics["A"], optics["B"])
                if tap == "optics"
                else (load_tap(a, sid, tap), load_tap(b, sid, tap))
            )
            status, detail = judge(ref, new, tap, tol)
            if spec_note:
                detail["input_drift"] = spec_note
                if status != "IDENTICAL":
                    status = "FAIL"
            detail["tolerance_measured"] = tol.get("measured", True)
            # Known to vary between reruns of one tree, so the flake rule may retry its FAILs.
            detail["racy"] = bool(scene_tol.get("racy", False))
            # Reruns were bit-identical here, so any change at all is the renderer's doing even
            # when it sits inside the floors; J1/J2 ("goldens unchanged") should see none.
            detail["was_bit_identical"] = (
                bool(tol.get("bit_identical"))
                and tol.get("measured", True)
                and not scene_tol.get("racy", False)
            )
            rows.append({"scene": sid, "tap": tap, "status": status, "detail": detail})
    physics_failed = any(r["detail"]["failed"] for r in physics_rows)
    ok = not physics_failed and all(r["status"] != "FAIL" for r in rows)
    report = {
        "a": str(a),
        "b": str(b),
        "a_source": ma["renderer_source"],
        "b_source": mb["renderer_source"],
        "warnings": list(dict.fromkeys(warnings)),
        "passed": ok,
        "rows": rows,
        "optics_physics": physics_rows,
    }
    out = out or b / f"diff_vs_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "diff.json").write_text(json.dumps(report, indent=1))
    contact_sheet(a, b, rows, out / "contact_sheet.png")
    print_diff(report)
    print(f"Diff report and contact sheet: {out}")
    return ok, report


def _scene_order(ma: dict[str, Any], mb: dict[str, Any]) -> Any:
    order = {s: i for i, s in enumerate([*ma["scenes"], *mb["scenes"]])}
    return lambda s: order[s]


def print_diff(report: dict[str, Any]) -> None:
    for w in report["warnings"]:
        print(f"WARNING: {w}")
    print(
        f"{'scene':26} {'tap':8} {'status':9} {'dflux_1':>9} {'dr50':>9} {'dcol01':>9} "
        f"{'dcx':>9} {'maxabs':>9} {'psnr':>7} {'ssim':>9}  failed"
    )
    for r in report["rows"]:
        d = r["detail"]
        if "changes" not in d:
            note = d.get("error", d.get("reason", ""))
            print(f"{r['scene']:26} {r['tap']:8} {r['status']:9} {note}")
            continue
        c = d["changes"]
        note = ",".join(d["failed"]) + (f" [{d['input_drift']}]" if d.get("input_drift") else "")
        if r["status"] != "IDENTICAL" and d.get("was_bit_identical"):
            note += " [reruns were bit-identical]"
        print(
            f"{r['scene']:26} {r['tap']:8} {r['status']:9} {_fmt(c['flux_1'])} {_fmt(c['r50'])} "
            f"{_fmt(c['colour_01'])} {_fmt(c['cx'])} {_fmt(d['max_abs_diff_rel'])} "
            f"{_fmt_db(d['psnr'])} {d['ssim']:9.6f}  {note}"
        )
    for r in report["optics_physics"]:
        print_optics_physics(f"{r['scene']}/optics ({r['capture']})", r["detail"])
    counts = {
        s: sum(r["status"] == s for r in report["rows"])
        for s in ("IDENTICAL", "PASS", "FAIL", "NO-ANCHOR")
    }
    counts["PSF FAIL"] = sum(bool(r["detail"]["failed"]) for r in report["optics_physics"])
    print(f"{'PASSED' if report['passed'] else 'FAILED'}: {counts}")


# --------------------------------------------------------------------------- flake rule

# A racy scene (one whose reruns of a single tree differed when the tolerances were measured) can
# race past its tolerance on one capture, so its tolerance FAIL counts only when it reproduces in
# FLAKE_NEEDED of FLAKE_CAPTURES captures. Everything else fails at once: a FAIL on a scene that
# never varied, input drift or a broken capture on any scene, and any change at all on a scene
# whose reruns were bit-identical. Tolerances are untouched; only the retry is new.
FLAKE_CAPTURES = 3
FLAKE_NEEDED = 2


def _retryable(row: dict[str, Any]) -> bool:
    d = row["detail"]
    return bool(d.get("racy")) and "changes" in d and not d.get("input_drift")


def immediate_failures(report: dict[str, Any]) -> list[str]:
    """Rows that fail the check whatever a recapture shows."""
    out = [
        f"{r['scene']}/optics ({r['capture']}): PSF FAIL"
        for r in report.get("optics_physics", ())
        if r["detail"]["failed"]
    ]
    for r in report["rows"]:
        label = f"{r['scene']}/{r['tap']}"
        if r["status"] == "FAIL" and not _retryable(r):
            out.append(f"{label}: FAIL")
        elif r["status"] != "IDENTICAL" and r["detail"].get("was_bit_identical"):
            out.append(f"{label}: changed on a scene whose reruns were bit-identical")
    return out


def flaky_scenes(report: dict[str, Any]) -> list[str]:
    """Racy scenes with a tolerance FAIL in this report."""
    return list(
        dict.fromkeys(r["scene"] for r in report["rows"] if r["status"] == "FAIL" and _retryable(r))
    )


@dataclass(frozen=True)
class FlakeVerdict:
    passed: bool
    immediate: list[str]
    fails: dict[str, int]  # suspect scene -> captures in which it FAILed
    counted: list[str]  # suspects that FAILed in FLAKE_NEEDED captures
    pending: list[str]  # suspects a further capture could still decide
    captures: int


def flake_verdict(reports: Sequence[dict[str, Any]]) -> FlakeVerdict:
    """Apply the flake rule to the check's diff report and any recapture reports after it (the
    recaptures cover only the suspects the first report raised)."""
    immediate = [f for rep in reports for f in immediate_failures(rep)]
    flaky = [set(flaky_scenes(rep)) for rep in reports]
    fails = {sid: sum(sid in f for f in flaky) for sid in flaky_scenes(reports[0])}
    left = FLAKE_CAPTURES - len(reports)
    counted = [sid for sid, n in fails.items() if n >= FLAKE_NEEDED]
    pending = [sid for sid, n in fails.items() if n < FLAKE_NEEDED <= n + left]
    passed = not immediate and not counted and not pending
    return FlakeVerdict(passed, immediate, fails, counted, pending, len(reports))


def apply_flake_rule(
    first: dict[str, Any],
    recapture: Callable[[list[str]], tuple[bool, dict[str, Any]]],
) -> FlakeVerdict:
    """Re-capture only while a racy scene's FAIL is undecided and nothing has failed outright.
    `recapture(scenes)` renders and diffs just those scenes against the anchor."""
    reports = [first]
    while True:
        v = flake_verdict(reports)
        if v.immediate or not v.pending:
            return v
        reports.append(recapture(v.pending)[1])


def print_flake_verdict(v: FlakeVerdict) -> None:
    for f in v.immediate:
        print(f"IMMEDIATE FAIL: {f}")
    for sid, n in v.fails.items():
        state = "counted" if sid in v.counted else "undecided" if sid in v.pending else "flake"
        print(f"racy {sid}: FAIL in {n} of {v.captures} captures ({state})")
    print(
        f"CHECK {'PASSED' if v.passed else 'FAILED'} under the flake rule ({v.captures} captures)"
    )


def contact_sheet(
    a: Path, b: Path, rows: list[dict[str, Any]], path: Path, thumb: int = 128
) -> None:
    """One row per scene; per tap: A, B, and |B - A| scaled to its own maximum (label gives it)."""
    from PIL import Image, ImageDraw

    status = {(r["scene"], r["tap"]): r for r in rows}
    scenes = list(dict.fromkeys(r["scene"] for r in rows if r["tap"] != "-"))
    label_w, head_h = 170, 18
    sheet = Image.new(
        "RGB", (label_w + 3 * len(TAPS) * thumb, head_h + thumb * len(scenes)), "black"
    )
    draw = ImageDraw.Draw(sheet)
    for k, tap in enumerate(TAPS):
        for j, name in enumerate(("A", "B", "|B-A|")):
            draw.text((label_w + (3 * k + j) * thumb + 4, 3), f"{tap} {name}", fill="white")
    for i, sid in enumerate(scenes):
        y = head_h + i * thumb
        draw.text((4, y + 4), sid, fill="white")
        for k, tap in enumerate(TAPS):
            row = status.get((sid, tap))
            if row is None or "changes" not in row["detail"]:
                continue
            ia, ib = load_tap(a, sid, tap), load_tap(b, sid, tap)
            if tap == "display":
                pa, pb = ia, ib
            else:
                soft = max(float(np.percentile(np.abs(ia), 99.5)) * 0.05, 1e-12)
                pa, pb = asinh_preview(ia, soft), asinh_preview(ib, soft)
            d = np.abs(ib.astype(np.float64) - ia.astype(np.float64)).max(axis=0)
            dmax = float(d.max())
            pd = np.repeat((d / dmax if dmax > 0 else d)[None], 3, axis=0)
            for j, img in enumerate((pa, pb, pd)):
                u8 = np.clip(np.round(img.transpose(1, 2, 0) * 255), 0, 255).astype(np.uint8)
                tile = Image.fromarray(u8, "RGB").resize((thumb, thumb), Image.Resampling.BILINEAR)
                x = label_w + (3 * k + j) * thumb
                sheet.paste(tile, (x, y))
            colour = {"IDENTICAL": "lime", "PASS": "yellow", "FAIL": "red"}[row["status"]]
            x0 = label_w + 3 * k * thumb
            draw.rectangle((x0, y, x0 + 3 * thumb - 1, y + thumb - 1), outline=colour)
            draw.text((x0 + 2 * thumb + 4, y + thumb - 14), f"max {dmax:.2g}", fill=colour)
        draw.text(
            (4, y + 20),
            " ".join(status[(sid, t)]["status"][:4] for t in TAPS if (sid, t) in status),
            fill="gray",
        )
    sheet.save(path)


# --------------------------------------------------------------------------- CLI


def _anchor_dir(cfg: GoldenConfig) -> Path:
    if not cfg.anchor:
        raise SystemExit("No anchor in configs/golden_scenes.yaml; capture a baseline and set it")
    path = GOLDEN_DIR / cfg.anchor
    if not (path / "metadata.json").exists():
        raise SystemExit(f"Anchor capture {path} is missing; recapture it at commit {cfg.anchor}")
    return path


def _web_root_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--web-root",
        type=Path,
        help="renderer package to build instead of this repo's web/ (e.g. Rosse photoreal/)",
    )
    p.add_argument(
        "--entry",
        choices=("app", "headless"),
        default="app",
        help="drive the app page (default) or the package's headless entry",
    )


def _legacy_optics_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--allow-legacy-optics",
        action="store_true",
        help="allow a historical renderer to explicitly reject the optics stage",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture", help="render every scene at every tap")
    p.add_argument("--out", type=Path)
    _web_root_arg(p)
    _legacy_optics_arg(p)
    p = sub.add_parser("variance", help="capture N times, measure spread, write tolerances")
    _web_root_arg(p)
    _legacy_optics_arg(p)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--factor", type=float, default=DEFAULT_FACTOR)
    p.add_argument("--reuse", type=Path, nargs="+", help="existing captures instead of rendering")
    p.add_argument("--no-write", action="store_true", help="do not update golden_tolerances.json")
    p = sub.add_parser("diff", help="compare capture B against reference A")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--out", type=Path)
    p = sub.add_parser("check", help="capture the current tree and diff against the anchor")
    _web_root_arg(p)
    args = parser.parse_args(argv)

    if args.command == "capture":
        capture(
            args.out,
            web_root=args.web_root,
            entry=args.entry,
            allow_legacy_optics=args.allow_legacy_optics,
        )
    elif args.command == "variance":
        if args.reuse:
            runs = list(args.reuse)
        else:
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            runs = [
                capture(
                    GOLDEN_DIR / "_variance" / stamp / f"run{i + 1}",
                    web_root=args.web_root,
                    entry=args.entry,
                    allow_legacy_optics=args.allow_legacy_optics,
                )
                for i in range(args.runs)
            ]
        doc = variance(
            runs, factor=args.factor, tolerances_out=None if args.no_write else TOLERANCES_PATH
        )
        print_variance(doc)
    elif args.command == "diff":
        ok, _ = diff(args.a, args.b, tolerances=load_tolerances(), out=args.out)
        sys.exit(0 if ok else 1)
    else:
        cfg = load_config()
        anchor = _anchor_dir(cfg)
        anchor_meta = json.loads((anchor / "metadata.json").read_text())
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        tolerances = load_tolerances()

        def capture_for_check(name: str, subset: GoldenConfig) -> Path:
            return capture(
                GOLDEN_DIR / "_checks" / name,
                cfg=subset,
                web_root=args.web_root,
                entry=args.entry,
                allow_legacy_optics=all(
                    s.id in anchor_meta["scenes"] and not has_optics(anchor, anchor_meta, s.id)
                    for s in subset.scenes
                ),
                enforce_physics=False,
            )

        new = capture_for_check(stamp, cfg)
        _, first = diff(anchor, new, tolerances=tolerances)
        retries = itertools.count(2)

        def recapture(scenes: list[str]) -> tuple[bool, dict[str, Any]]:
            print(f"Re-capturing racy scenes that FAILed: {', '.join(scenes)}")
            sub_cfg = cfg.model_copy(update={"scenes": [s for s in cfg.scenes if s.id in scenes]})
            b = capture_for_check(f"{stamp}-capture{next(retries)}", sub_cfg)
            return diff(anchor, b, tolerances=tolerances, scenes=scenes)

        verdict = apply_flake_rule(first, recapture)
        print_flake_verdict(verdict)
        sys.exit(0 if verdict.passed else 1)


if __name__ == "__main__":
    main()
