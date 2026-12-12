#!/usr/bin/env python3
"""The fast optimisation loop: render a survey-matched batch, score it, keep or drop, log.

    loop.py render --cell S2-spiral-isolated-sdss --n 12 --seed 0 --out BATCH [--overrides o.json]
    loop.py score BATCH [--visual haiku|sonnet|opus|none --max-cost 1]
    loop.py compare BASELINE/score.json CANDIDATE/score.json [--primary c4.sliced_wasserstein]
    loop.py log --hypothesis "wider discs" --compare CANDIDATE/compare.json
    loop.py contact-sheet BATCH

A cell is a `configs/visual_judge.yaml` cell; its reference block picks the DEV reals and its
scale picks the checkpoint camera. Targets are drawn by seed from the cell's DEV reals after the
reference QA (frame-edge padding, single-band glitches, probe-train gate), and each render is
conditioned on its target's catalogue row: z gives the distance, expAB_r the inclination,
petroRad_r the framing, modelMag_r the flux and psfWidth_r the seeing.

Field content (foreground stars and background galaxies) is on by default, because the reals
have it and the judges see the whole stamp. The readback is calibrated by one scalar so the r
flux inside 2 petroRad_r equals the catalogue modelMag_r (render_pilot.py's aperture rule; a
whole-frame sum would let every field star dim the galaxy). The field is scaled by the same
scalar, which is a known limitation: the renderer's galaxy flux is off by 0.6-9x, so field star
brightness inherits that error. Each batch is forward-modelled once, to 256² SDSS nMgy at
0.396″/px, and those same frames feed C4, the morphology metrics, the contact sheet and the
visual judge.

The GPU is shared with other agents: rendering (and C4 on MPS) holds an mkdir lock at
datasets/splat_realism_bench/.gpu.lock.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import paired  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402
from tools.realism_loop.forward_model import (  # noqa: E402
    apply_mode_b_forward_model,
    estimate_corner_sky,
    load_band_specs,
)
from tools.realism_loop.reference_qa import drop_glitched  # noqa: E402

BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
LOCK_DIR = BENCH_DIR / ".gpu.lock"
DEV_CATALOGUE = BENCH_DIR / "dev_catalogue.json"
GZ2_VOTES = BENCH_DIR / "gz2_votes_raw_probe_v2.json"
METADATA_CSV = Path("/Volumes/X10 Pro/galaxy-jepa/raw/probe_v2/metadata.csv")
CHECKPOINTS = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
BATCH_RENDER = REPO_ROOT / "tools" / "realism_loop" / "webgpu_batch_render.mjs"
LOG_PATH = REPO_ROOT / "docs" / "loop_log.md"
SPIRAL_BANK = "c4_bank_n5000_seed0_t04_spiral_a08_spiral_fraction_ge0.8.npz"

SDSS_PX = 0.396
STAMP = 256
RENDER_PX = 1024
# LOD hierarchy and camera starfield fill in over frames; J0 found 3 reads an unsettled scene and
# 60 a fixed point (byte-identical at 120).
SETTLE_FRAMES = 60
#: The readback spans the SDSS stamp's field, so its scale is fixed by declaration.
RENDER_PX_ARCSEC = SDSS_PX * STAMP / RENDER_PX
BANDS = ["sdss.g", "sdss.r", "sdss.i"]
CATALOGUE_COLUMNS = ("specz", "modelMag_r", "petroRad_r", "psfWidth_r", "expAB_r", "deVAB_r")
#: Intrinsic disc thickness for the axis-ratio inclination (sample.py's value).
DISC_Q0 = 0.18
#: Aperture for the flux calibration, in petroRad_r (render_pilot.py).
APERTURE_PETRO = 2.0

#: Field content as the viewer defaults it (web/src/main.ts makeDefaultObs). nFgStars stays 0:
#: those are galaxy-scale test stars for the PSF unit tests, not a survey field.
# Milky Way stars are off: the owner ruled them out of the scene (the camera is a spaceship).
# Earth-observer foreground stars return as survey context in O5.
FIELD_ON = {"enableDeepField": True, "deepFieldDensity": 0.35, "enableMilkyWayStars": False}
#: Morphology recipes. A cell whose morphology is missing here fails loudly; add one when needed.
#: The other S2 cells map onto existing renderer presets as they stand, with no new renderer
#: parameters: their params carry only nFgStars, so the preset's bar, arms and flocculence survive.
#: build_job's inclination is the disc formula on expAB_r for every recipe, ellipticals included.
RECIPES = {
    "spiral": {"preset": "spiral", "params": {"arms": 2, "bar": 0.0, "nFgStars": 0}},
    "barred_spiral": {"preset": "barred", "params": {"nFgStars": 0}},
    "flocculent": {"preset": "flocculent", "params": {"nFgStars": 0}},
    "elliptical": {"preset": "elliptical", "params": {"nFgStars": 0}},
    "edge_on": {"preset": "edge_on", "params": {"nFgStars": 0}},
    "irregular": {"preset": "dwarf_irr", "params": {"nFgStars": 0}},
}
SPIRAL_MORPHOLOGIES = {"spiral", "barred_spiral", "flocculent", "ringed"}
OVERRIDE_KEYS = {"preset", "params", "obs", "camera", "base_scale_factor"}
VISUAL_MODELS = {
    "haiku": "claude-haiku-5-5",
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
}
MORPH_METRICS = ("r50_arcsec", "g_r", "sersic_n", "concentration")
#: Reported but kept out of keep/drop: n here is a monotone function of concentration, so it
#: would give one measurement two votes.
REPORT_ONLY = {"sersic_n"}


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- GPU lock


class GpuLock:
    """Exclusive GPU access between agents: whoever creates the directory holds the GPU.

    The protocol is golden.py's `gpu_lock`: the holder writes owner.json (token, owner, pid,
    time) inside, staleness is the directory's mtime, and release removes the lock only if the
    token is still ours, so a lock broken and retaken by someone else survives. A holder here also
    touches the mtime as a heartbeat; a lock untouched for `stale_after` seconds belongs to a dead
    process and is broken, after re-checking its age.

    Holders that release and retake between jobs leave gaps of a second or two, so waiters poll
    at most every `max_backoff` seconds; a long backoff starves them.
    """

    def __init__(
        self,
        path: Path = LOCK_DIR,
        *,
        owner: str = "loop",
        stale_after: float = 1800.0,
        timeout: float | None = 4 * 3600.0,
        heartbeat: float = 60.0,
        max_backoff: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self.path, self.stale_after, self.timeout = Path(path), stale_after, timeout
        self.heartbeat, self.max_backoff = heartbeat, max_backoff
        self.sleep, self.clock = sleep, clock
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.waited = 0.0
        self.owner = owner
        self.token = f"{socket.gethostname()}:{os.getpid()}:{time.time_ns()}"

    def _age(self) -> float | None:
        try:
            return self.clock() - self.path.stat().st_mtime
        except FileNotFoundError:
            return None

    def _holder(self) -> str:
        # Informative only: a lock without owner.json is still a lock.
        try:
            return f"held by {json.loads((self.path / 'owner.json').read_text())['owner']}"
        except (OSError, ValueError, KeyError, TypeError):
            return "held"

    def acquire(self) -> None:
        start, backoff, announced = self.clock(), 1.0, False
        while True:
            try:
                self.path.mkdir()
                break
            except FileExistsError:
                pass
            age = self._age()
            if age is not None and age > self.stale_after:
                # Re-check just before breaking it, so a lock retaken a moment ago survives.
                if (age := self._age()) is not None and age > self.stale_after:
                    log(f"Breaking stale GPU lock {self.path} (untouched {age / 60:.0f} min)")
                    shutil.rmtree(self.path, ignore_errors=True)
                    continue
            if self.timeout is not None and self.clock() - start > self.timeout:
                raise TimeoutError(
                    f"GPU lock {self.path} still held after {self.timeout:.0f}s "
                    f"({self._holder()}, last touched {age or 0:.0f}s ago)"
                )
            if not announced:
                log(
                    f"Waiting for GPU lock {self.path} "
                    f"({self._holder()}, touched {age or 0:.0f}s ago)"
                )
                announced = True
            self.sleep(backoff * (1.0 + 0.25 * random.random()))
            backoff = min(backoff * 2.0, self.max_backoff)
        self.waited = self.clock() - start
        (self.path / "owner.json").write_text(
            json.dumps(
                {
                    "token": self.token,
                    "owner": self.owner,
                    "pid": os.getpid(),
                    "acquired_utc": datetime.now(UTC).isoformat(),
                }
            )
        )
        self._stop.clear()
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            try:
                os.utime(self.path)
            except FileNotFoundError:
                return

    def release(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        try:
            held = json.loads((self.path / "owner.json").read_text()).get("token")
        except (OSError, ValueError, AttributeError):
            held = None
        if held == self.token:
            shutil.rmtree(self.path, ignore_errors=True)
        else:
            log(f"GPU lock {self.path} is no longer ours ({self._holder()}); leaving it")

    def __enter__(self) -> GpuLock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


# --------------------------------------------------------------------------- cells and reals


def load_cell(cell_id: str, config_path: Path = vj.CONFIG_PATH) -> tuple[vj.Cell, str]:
    cfg = vj.load_config(config_path)
    cells = {c.cell_id: c for c in cfg.cells}
    if cell_id not in cells:
        raise KeyError(f"Cell {cell_id} is not in {config_path.name}; known {sorted(cells)}")
    cell = cells[cell_id]
    if cell.reference is None or not cell.reference.bench_categories:
        raise ValueError(f"Cell {cell_id} has no bench reference; the loop needs DEV reals")
    return cell, cfg.instruments[cell.instrument].survey_id


def cell_reals(cell: vj.Cell, survey_id: str) -> tuple[dict[str, np.ndarray], dict]:
    """The cell's DEV reals after every reference check, and what each check removed."""
    from realism_loop import judge as c4

    reals = vj.load_bench_references(cell.reference, survey_id)
    reals, padded = vj.drop_padded(reals)
    reals, glitched = drop_glitched(reals)
    # C4's matched-reals control refuses non-probe-train ids, so they leave here for every judge.
    ids = {uid: int(uid.rsplit("_", 1)[1]) for uid in reals}
    train = c4.probe_split(ids.values()).train
    not_train = sorted(uid for uid, oid in ids.items() if oid not in train)
    reals = {uid: chw for uid, chw in reals.items() if uid not in not_train}
    c4.assert_clean([ids[uid] for uid in reals], c4.holdout_ids())
    return reals, {"padded": padded, "glitched": glitched, "not_probe_train": not_train}


def build_dev_catalogue(ids: set[str], source: Path = METADATA_CSV) -> dict[str, dict]:
    """Catalogue rows for DEV ids only, streamed from the probe corpus metadata (read-only).

    The CSV also lists HOLDOUT objects; rows are filtered by id as they stream past and only the
    requested DEV ids are ever kept.
    """
    rows: dict[str, dict] = {}
    with source.open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["object_id"] in ids:
                rows[row["object_id"]] = {
                    k: (float(row[k]) if row[k] not in ("", None) else None)
                    for k in CATALOGUE_COLUMNS
                }
    if missing := sorted(ids - set(rows)):
        raise KeyError(f"{len(missing)} DEV ids have no row in {source} (first {missing[:3]})")
    return rows


def dev_catalogue(ids: Sequence[str]) -> dict[str, dict]:
    """Cached catalogue rows for every bench DEV SDSS id; rebuilt if an id is missing."""
    cached = json.loads(DEV_CATALOGUE.read_text()) if DEV_CATALOGUE.is_file() else {"rows": {}}
    if set(ids) - set(cached["rows"]):
        manifest = json.loads(vj.MANIFEST_PATH.read_text())
        dev = {
            e["object_id"]
            for e in manifest["entries"]
            if e["split"] == "DEV" and e["survey"] == "sdss_dr17"
        }
        vj.assert_no_holdout(sorted(dev), vj.holdout_ids(manifest), "DEV catalogue")
        log(f"Building {DEV_CATALOGUE.name} for {len(dev)} DEV ids from {METADATA_CSV}")
        cached = {
            "source": str(METADATA_CSV),
            "columns": list(CATALOGUE_COLUMNS),
            "rows": build_dev_catalogue(dev | set(ids)),
        }
        DEV_CATALOGUE.write_text(json.dumps(cached, indent=1) + "\n")
    return {i: cached["rows"][i] for i in ids}


def select_targets(reals: dict[str, np.ndarray], n: int, seed: int, cell_id: str) -> list[str]:
    if n > len(reals):
        raise ValueError(f"{cell_id} has {len(reals)} usable DEV reals, fewer than --n {n}")
    order = np.random.default_rng(vj._stable_seed(seed, "targets", cell_id)).permutation(
        sorted(reals)
    )
    return sorted(order[:n].tolist())


# --------------------------------------------------------------------------- job specs


def inclination_deg(axis_ratio: float, q0: float = DISC_Q0) -> float:
    """Hubble (1926) oblate-disc inclination from an observed b/a."""
    q = min(max(axis_ratio, q0), 1.0)
    return math.degrees(math.acos(math.sqrt((q * q - q0 * q0) / (1.0 - q0 * q0))))


def _merge(base: dict, patch: dict) -> dict:
    out = deepcopy(base)
    for key, value in patch.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and key in out else value
    return out


def check_overrides(overrides: dict) -> dict:
    if unknown := set(overrides) - OVERRIDE_KEYS:
        raise KeyError(f"Unknown override keys {sorted(unknown)}; allowed {sorted(OVERRIDE_KEYS)}")
    return overrides


def build_job(
    object_id: str,
    row: dict,
    camera_ref: dict,
    recipe: dict,
    out_path: Path,
    overrides: dict | None = None,
) -> dict:
    """One webgpu_batch_render job conditioned on a catalogue row (render_pilot.py's mapping)."""
    from astropy.cosmology import Planck18

    overrides = check_overrides(overrides or {})
    for key in ("specz", "modelMag_r", "petroRad_r", "expAB_r"):
        if row.get(key) is None or not math.isfinite(row[key]):
            raise ValueError(f"Target {object_id} lacks catalogue {key}")
    camera = dict(
        camera_ref,
        width=RENDER_PX,
        height=RENDER_PX,
        zoom=1.0,
        baseScale256=row["petroRad_r"] / SDSS_PX / 3.5 * overrides.get("base_scale_factor", 1.0),
        inclDeg=inclination_deg(row["expAB_r"]),
        azDeg=vj._stable_seed("orientation", object_id) % 360,
    )
    job = {
        "id": object_id,
        "preset": overrides.get("preset", recipe["preset"]),
        "camera": _merge(camera, overrides.get("camera", {})),
        "params": _merge(
            {"seed": vj._stable_seed("galaxy", object_id), **recipe["params"]},
            overrides.get("params", {}),
        ),
        "obs": _merge(
            {
                **FIELD_ON,
                "cirrusStrength": 0.0,
                "distanceMpc": float(Planck18.luminosity_distance(row["specz"]).value),
                "redshiftZ": row["specz"],
            },
            overrides.get("obs", {}),
        ),
        "bandIds": BANDS,
        "linearWidth": RENDER_PX,
        "linearHeight": RENDER_PX,
        "linearOutPath": str(out_path),
        "settleFrames": SETTLE_FRAMES,
    }
    return job


# --------------------------------------------------------------------------- calibration


def per_target_registry(psf_fwhm_r: float) -> dict:
    """Band registry with the target frame's seeing, scaled per band by lambda^-0.2."""
    registry = deepcopy(load_band_specs())
    lam_r = registry["sdss.r"]["effective_wavelength_um"]
    for band in BANDS:
        ratio = registry[band]["effective_wavelength_um"] / lam_r
        registry[band]["typical_psf_fwhm_arcsec"] = psf_fwhm_r * ratio**-0.2
    return registry


def calibrate(frame: np.ndarray, row: dict) -> tuple[np.ndarray, dict]:
    """Scale a readback so the r flux inside 2 petroRad_r equals the catalogue modelMag_r."""
    h, w = frame.shape[1:]
    yy, xx = np.mgrid[:h, :w]
    rr = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    aperture = rr < APERTURE_PETRO * row["petroRad_r"] / RENDER_PX_ARCSEC
    galaxy_r = float(frame[1][aperture].sum(dtype=np.float64))
    if not galaxy_r > 0:
        raise ValueError("Readback has no r light inside the calibration aperture")
    target_r = 10 ** ((22.5 - row["modelMag_r"]) / 2.5)
    amplitude = target_r / galaxy_r
    outside_r = float(frame[1][~aperture].sum(dtype=np.float64))
    return (frame * amplitude).astype(np.float32), {
        "amplitude": amplitude,
        "native_r_in_aperture": galaxy_r,
        "native_r_outside_aperture": outside_r,
        "target_r_nmgy": target_r,
    }


def readback_record(object_id: str, row: dict, readback: Path, mode_b: Path, cal: dict) -> dict:
    """The per-readback contract: every image the batch holds carries its scale and flux unit."""
    return {
        "id": object_id,
        "readback": str(readback),
        "readback_shape": [3, RENDER_PX, RENDER_PX],
        "readback_pixel_scale_arcsec": RENDER_PX_ARCSEC,
        "readback_flux_unit": "nMgy/px",
        "readback_flux_rule": (
            f"renderer linear readback x amplitude, so r inside {APERTURE_PETRO:g} petroRad_r "
            "equals catalogue modelMag_r; field content scaled by the same amplitude"
        ),
        "mode_b": str(mode_b),
        "mode_b_shape": [3, STAMP, STAMP],
        "mode_b_pixel_scale_arcsec": SDSS_PX,
        "mode_b_flux_unit": "nMgy/px",
        "mode_b_forward": (
            "apply_mode_b_forward_model sdss_dr17, PSF psfWidth_r*(lambda/lambda_r)^-0.2"
        ),
        "bands": BANDS,
        "catalogue": row,
        **cal,
    }


# --------------------------------------------------------------------------- render


def git_sha() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def render(args: argparse.Namespace) -> Path:
    started = time.perf_counter()
    out: Path = args.out.resolve()
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a batch; choose a new --out")
    cell, survey_id = load_cell(args.cell)
    morphology = cell.morphology
    if morphology not in RECIPES:
        raise NotImplementedError(f"No render recipe for morphology {morphology!r} in loop.py")
    overrides = check_overrides(json.loads(args.overrides.read_text())) if args.overrides else {}
    reals, excluded = cell_reals(cell, survey_id)
    uids = select_targets(reals, args.n, args.seed, cell.cell_id)
    oids = {uid: uid.rsplit("_", 1)[1] for uid in uids}
    rows = dev_catalogue(list(oids.values()))
    camera_ref = json.loads(CHECKPOINTS.read_text())["checkpoints"][cell.scale]["views"][0][
        "camera"
    ]
    (out / "render").mkdir(parents=True, exist_ok=True)
    (out / "readbacks").mkdir(exist_ok=True)
    (out / "mode_b").mkdir(exist_ok=True)
    jobs = [
        build_job(
            oid,
            rows[oid],
            camera_ref,
            RECIPES[morphology],
            out / "readbacks" / f"{oid}.f32",
            overrides,
        )
        for oid in oids.values()
    ]
    spec = {"viewportWidth": RENDER_PX, "viewportHeight": RENDER_PX, "jobs": jobs}
    spec_path, report_path = out / "render" / "jobs.json", out / "render" / "report.json"
    spec_path.write_text(json.dumps(spec, indent=1) + "\n")
    prep_s = time.perf_counter() - started

    lock = GpuLock(owner=f"loop render {out.name}")
    with lock:
        t0 = time.perf_counter()
        subprocess.run(
            ["node", str(BATCH_RENDER), str(spec_path), str(report_path)], cwd=REPO_ROOT, check=True
        )
        gpu_s = time.perf_counter() - t0
    report = json.loads(report_path.read_text())
    if not report.get("ok") or report.get("count") != len(jobs):
        raise RuntimeError(f"Batch render report is not ok: {report_path}")

    t0 = time.perf_counter()
    records = []
    for uid, oid in oids.items():
        readback = out / "readbacks" / f"{oid}.f32"
        frame = np.fromfile(readback, dtype="<f4")
        if frame.size != 3 * RENDER_PX * RENDER_PX or not np.isfinite(frame).all():
            raise ValueError(f"{readback} is not a finite (3, {RENDER_PX}, {RENDER_PX}) readback")
        frame, cal = calibrate(frame.reshape(3, RENDER_PX, RENDER_PX), rows[oid])
        frame.astype("<f4").tofile(readback)
        mode_b = apply_mode_b_forward_model(
            frame,
            RENDER_PX_ARCSEC,
            survey_id,
            rng=vj._stable_seed(args.seed, "detector", oid),
            registry_bands=per_target_registry(rows[oid]["psfWidth_r"]),
        )
        mode_b_path = out / "mode_b" / f"{oid}.npy"
        np.save(mode_b_path, mode_b.astype(np.float32))
        records.append({"uid": uid, **readback_record(oid, rows[oid], readback, mode_b_path, cal)})
    forward_s = time.perf_counter() - t0

    # The calibrated readbacks as a webgpu-style spec, so `judge.py score BATCH --pixel-scale
    # 0.099 --flux nmgy` and a visual_judge.yaml render source can read the batch directly.
    batch_spec = {
        "jobs": [
            {k: j[k] for k in ("id", "bandIds", "linearWidth", "linearHeight", "linearOutPath")}
            for j in jobs
        ]
    }
    (out / "batch.json").write_text(json.dumps(batch_spec, indent=1) + "\n")
    (out / "targets.json").write_text(
        json.dumps(
            {"entries": [{"object_id": oid, **rows[oid]} for oid in oids.values()]}, indent=1
        )
        + "\n"
    )
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "renderer_source": report.get("rendererSource"),
        "cell": cell.cell_id,
        "survey_id": survey_id,
        "n": args.n,
        "seed": args.seed,
        "hypothesis": args.hypothesis,
        "overrides": overrides,
        "field_content": {k: jobs[0]["obs"].get(k) for k in FIELD_ON},
        "reference_exclusions": excluded,
        "targets": uids,
        "readbacks": records,
        "timings_s": {
            "prepare": round(prep_s, 1),
            "gpu_lock_wait": round(lock.waited, 1),
            "build_and_render": round(gpu_s, 1),
            "per_job_ms": [r["elapsedMs"] for r in report["results"]],
            "calibrate_and_forward": round(forward_s, 1),
            "total": round(time.perf_counter() - started, 1),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    t = manifest["timings_s"]
    log(
        f"Rendered {len(jobs)} {cell.cell_id} targets into {out} in {t['total']}s "
        f"(GPU {t['build_and_render']}s, lock wait {t['gpu_lock_wait']}s, "
        f"forward {t['calibrate_and_forward']}s)"
    )
    return out


# --------------------------------------------------------------------------- score


def load_batch(batch: Path) -> tuple[dict, dict[str, np.ndarray]]:
    manifest = json.loads((batch / "manifest.json").read_text())
    renders = {}
    for rec in manifest["readbacks"]:
        if (
            rec.get("mode_b_flux_unit") != "nMgy/px"
            or rec.get("mode_b_pixel_scale_arcsec") != SDSS_PX
        ):
            raise ValueError(f"Readback {rec['id']} lacks its pixel scale or flux unit")
        renders[rec["id"]] = np.load(rec["mode_b"])
    return manifest, renders


def isolate_central(chw: np.ndarray, *, nsigma: float = 1.5, smooth_px: float = 1.5):
    """Sky-subtracted stamp and the footprint of the source at its centre.

    Field stars and neighbours are the reason a whole-stamp growth curve fails, and summing
    clipped-positive sky over a 115 px radius swamps a faint galaxy, so every measurement is made
    on this one connected footprint (smoothed r above `nsigma`, grown by 3 px).
    """
    from scipy import ndimage

    sub = np.asarray(chw, np.float64) - estimate_corner_sky(np.asarray(chw))[:, None, None]
    r = ndimage.gaussian_filter(sub[1], smooth_px)
    k = 20
    corners = np.concatenate([r[:k, :k], r[:k, -k:], r[-k:, :k], r[-k:, -k:]]).ravel()
    sigma = 1.4826 * np.median(np.abs(corners - np.median(corners)))
    labels, _ = ndimage.label(r > nsigma * max(sigma, 1e-12))
    h, w = r.shape
    centre = labels[h // 2 - 3 : h // 2 + 4, w // 2 - 3 : w // 2 + 4]
    if not (centre > 0).any():
        return sub, None
    keep = np.bincount(centre[centre > 0]).argmax()
    others = (labels > 0) & (labels != keep)
    footprint = ndimage.binary_dilation(labels == keep, iterations=3) & ~others
    return sub, footprint


def _sersic_concentration(n: np.ndarray) -> np.ndarray:
    """C = 5 log10(r80/r20) of a PSF-free Sersic profile (Graham & Driver 2005, eq. 3)."""
    from scipy.special import gammaincinv

    return 5 * np.log10((gammaincinv(2 * n, 0.8) / gammaincinv(2 * n, 0.2)) ** n)


_N_GRID = np.linspace(0.3, 8.0, 400)
_C_GRID = _sersic_concentration(_N_GRID)


def morphology_row(chw: np.ndarray) -> dict[str, float]:
    """r50, g-r, concentration and concentration-equivalent Sersic n of the central source.

    Measured identically on reals and renders, both at their own seeing, so n here is "the n whose
    PSF-free profile has this C", not a PSF-deconvolved fit. quantitative_metrics'
    compute_statmorph_metrics is not used: its growth curve sums positive-clipped sky to the stamp
    edge and its Sersic fit falls back to 1.5 or the 0.4/8 bounds on most SDSS stamps.
    """
    nan = {m: float("nan") for m in MORPH_METRICS}
    sub, footprint = isolate_central(chw)
    if footprint is None or footprint.sum() < 20:
        return nan
    g, r = sub[0][footprint], sub[1][footprint]
    if r.sum() <= 0 or g.sum() <= 0:
        return nan
    yy, xx = np.nonzero(footprint)
    weight = np.maximum(r, 0)
    cy, cx = (yy * weight).sum() / weight.sum(), (xx * weight).sum() / weight.sum()
    radius = np.hypot(yy - cy, xx - cx)
    order = np.argsort(radius)
    growth = np.maximum.accumulate(np.cumsum(r[order])) / r.sum()
    r20, r50, r80 = (float(np.interp(f, growth, radius[order])) for f in (0.2, 0.5, 0.8))
    conc = 5 * math.log10(max(r80, 0.5) / max(r20, 0.5))
    return {
        "r50_arcsec": r50 * SDSS_PX,
        "g_r": float(-2.5 * math.log10(g.sum() / r.sum())),
        "sersic_n": float(np.interp(conc, _C_GRID, _N_GRID)),
        "concentration": conc,
    }


def morphology_deltas(
    render_vals: np.ndarray, real_vals: np.ndarray, *, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Median render minus median real, its bootstrap CI, and a real-vs-real floor.

    The floor splits the reals into disjoint subsets, the render batch's size against the rest
    (halves when the reals are too few for that), so |delta| beyond its 95th percentile is more
    than sample noise. With halves the floor is at a smaller n than the batch: conservative.
    """
    rng = np.random.default_rng(seed)
    g, r = np.asarray(render_vals, float), np.asarray(real_vals, float)
    n_failed = {"renders": int((~np.isfinite(g)).sum()), "reals": int((~np.isfinite(r)).sum())}
    g, r = g[np.isfinite(g)], r[np.isfinite(r)]
    if g.size < 3 or r.size < 4:
        raise ValueError(f"Too few measurable stamps for a delta: {g.size} renders, {r.size} reals")
    delta = float(np.median(g) - np.median(r))
    boots = np.median(rng.choice(g, (n_boot, g.size)), 1) - np.median(
        rng.choice(r, (n_boot, r.size)), 1
    )
    n_a = g.size if g.size <= r.size - g.size else r.size // 2
    splits = []
    for _ in range(n_boot):
        perm = rng.permutation(r.size)
        splits.append(np.median(r[perm[:n_a]]) - np.median(r[perm[n_a:]]))
    splits = np.abs(np.asarray(splits))
    return {
        "render_median": float(np.median(g)),
        "real_median": float(np.median(r)),
        "delta": delta,
        "delta_ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
        "floor_abs_median": float(np.median(splits)),
        "floor_abs95": float(np.percentile(splits, 95)),
        "floor_split": [int(n_a), int(r.size - n_a)],
        "beyond_floor": bool(abs(delta) > np.percentile(splits, 95)),
        "unmeasurable": n_failed,
    }


def bank_for(cell: vj.Cell) -> Path:
    from realism_loop import judge as c4

    return (
        c4.BANK_DIR / SPIRAL_BANK if cell.morphology in SPIRAL_MORPHOLOGIES else c4.default_bank()
    )


def embed_pass(
    nmgy: dict[str, list[np.ndarray]], baked: dict[str, np.ndarray], device: str
) -> tuple[dict[str, np.ndarray], dict]:
    """Every stamp a score needs through C4 in one encoder load and one GPU-lock hold.

    `nmgy` groups go through the cache's preprocessing; `baked` groups are already cache fp16.
    """
    from realism_loop import judge as c4

    pipeline = c4.c4_pipeline()
    inputs = [c4.baked(im, pipeline) for images in nmgy.values() for im in images]
    inputs += [np.asarray(im, np.float32) for stack in baked.values() for im in stack]
    sizes = [len(v) for v in nmgy.values()] + [len(v) for v in baked.values()]
    lock = GpuLock(owner="loop C4 encode") if device == "mps" else None
    if lock:
        lock.acquire()
    t0 = time.perf_counter()
    try:
        emb = c4.encode(c4.load_c4(device), device, c4.chunks(np.stack(inputs), 64))
    finally:
        embed_s = time.perf_counter() - t0
        if lock:
            lock.release()
    parts = np.split(emb, np.cumsum(sizes)[:-1])
    timing = {
        "n_images": len(inputs),
        "embed_seconds": round(embed_s, 1),
        "gpu_lock_wait_seconds": round(lock.waited if lock else 0.0, 1),
    }
    return dict(zip([*nmgy, *baked], parts, strict=True)), timing


def c4_scores(
    cell: vj.Cell, emb_render: np.ndarray, emb_real: np.ndarray, real_uids, render_ids, device
) -> dict:
    from realism_loop import judge as c4

    bank_path = bank_for(cell)
    bank, bank_ids, _ = c4.load_bank(bank_path, c4.MANIFEST)
    real_oids = [int(uid.rsplit("_", 1)[1]) for uid in real_uids]
    keep = ~np.isin(bank_ids, real_oids + [int(o) for o in render_ids])
    bank = bank[keep]
    settings = {"draws": 100, "ref_size": 2000, "k": 5, "seed": 0}
    return {
        "bank": bank_path.name,
        "bank_n": int(len(bank)),
        "device": device,
        "settings": settings,
        "render": c4.judge(bank, emb_render, **settings),
        "matched_reals": c4.judge(bank, emb_real, **settings),
        "n_matched_reals": len(real_oids),
    }


# --------------------------------------------------------------------------- paired scores


def paired_inputs(manifest: dict, reals: dict[str, np.ndarray]) -> dict[str, list[np.ndarray]]:
    """Noise copies (PSF-smoothed + one draw, and observed + a second draw) and re-orientations
    of each target real, in manifest order, K_COPIES per target."""
    groups: dict[str, list[np.ndarray]] = {"copies_denoised": [], "copies_raw": [], "orient": []}
    for rec in manifest["readbacks"]:
        real = reals[rec["uid"]]
        smooth = paired.psf_sigma_px(rec["catalogue"]["psfWidth_r"])
        for key, px in (("copies_denoised", smooth), ("copies_raw", None)):
            rng = np.random.default_rng(vj._stable_seed(manifest["seed"], key, rec["id"]))
            groups[key].extend(paired.noise_copies(real, paired.K_COPIES, rng, smooth_px=px))
        groups["orient"].extend(paired.orientations(real))
    return groups


def cache_stamps(oids: Sequence[str]) -> tuple[list[str], np.ndarray]:
    """The targets' own training-cache stamps, for the bench-vs-cache domain check."""
    from galaxy_jepa.data.cache import TensorCache
    from realism_loop import judge as c4

    cache = TensorCache(c4.CACHE_DIR)
    present = [o for o in oids if int(o) in cache]
    stack = cache.stack([int(o) for o in present]) if present else np.zeros((0, 3, STAMP, STAMP))
    return present, stack


def _boot_ci(values: np.ndarray, stat: Callable, *, n_boot: int = 2000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), (n_boot, len(values)))
    return np.percentile([stat(values[i]) for i in idx], [2.5, 97.5]).tolist()


def vote_scores(
    recs: list[dict], real_uids: list[str], emb_render: np.ndarray, emb_real: np.ndarray
) -> dict:
    """Frozen linear probes C4 -> raw GZ2 vote fractions, read on renders and reals.

    Fitted on the uncut bank's probe-train stamps that have votes, minus every cell real, so no
    target is fitted on and nothing outside probe-train is touched. The real-on-real rows (the
    same probes on the targets' bench-stamp embeddings) are the floor a render is read against.
    The bench stamps bake to the cache's pixels exactly (domain_check), so that floor is probe
    error alone.
    """
    from realism_loop import judge as c4

    bank, bank_ids, _ = c4.load_bank(c4.default_bank(), c4.MANIFEST)
    cell_oids = {uid.rsplit("_", 1)[1] for uid in real_uids}
    fit = [i for i, o in enumerate(bank_ids.tolist()) if str(o) not in cell_oids]
    fit_ids = [str(bank_ids[i]) for i in fit]
    clean = fit_ids + sorted(cell_oids)
    c4.assert_clean([int(o) for o in clean], c4.holdout_ids())
    votes = paired.gz2_votes(clean, GZ2_VOTES, METADATA_CSV)
    fit_rows = [(i, votes[o]) for i, o in zip(fit, fit_ids, strict=True) if votes[o]]
    x_fit = bank[[i for i, _ in fit_rows]]
    target_oids = [rec["id"] for rec in recs]
    target_rows = [real_uids.index(rec["uid"]) for rec in recs]
    real_oids = [uid.rsplit("_", 1)[1] for uid in real_uids]

    def column(oids, q, k):
        return np.array(
            [votes[o][q][k] if votes[o] and votes[o][q][k] is not None else np.nan for o in oids],
            float,
        )

    questions, err, weight = {}, [], []
    for q in paired.VOTE_QUESTIONS:
        probe = paired.fit_vote_probe(
            x_fit,
            np.array([v[q][0] if v[q][0] is not None else np.nan for _, v in fit_rows]),
            np.array([v[q][1] for _, v in fit_rows]),
        )
        frac, n = column(target_oids, q, 0), np.nan_to_num(column(target_oids, q, 1))
        p_render = paired.ridge_predict(probe["params"], emb_render)
        p_all_reals = paired.ridge_predict(probe["params"], emb_real)
        p_target = p_all_reals[target_rows]
        both = np.isfinite(frac) & (n > 0)
        questions[q] = {
            "probe": {k: v for k, v in probe.items() if k != "params"},
            "render": paired.vote_agreement(p_render, frac, n),
            "real_control": paired.vote_agreement(p_target, frac, n),
            "render_vs_real_probe_weighted_mad": float(
                np.average(np.abs(p_render - p_target)[both], weights=n[both])
            )
            if both.any()
            else None,
            "population": {
                "render_predicted": paired.distribution(p_render),
                "real_predicted": paired.distribution(p_all_reals),
                "real_gz2": paired.distribution(column(real_oids, q, 0)),
                "ks_render_vs_real_predicted": paired.ks(p_render, p_all_reals),
            },
            "per_render": {
                o: {
                    "predicted": round(float(p), 4),
                    "gz2": None if np.isnan(f) else float(f),
                    "votes": float(v),
                }
                for o, p, f, v in zip(target_oids, p_render, frac, n, strict=True)
            },
        }
        err.append(np.where(both, np.abs(p_render - frac), 0.0))
        weight.append(np.where(both, n, 0.0))
    err, weight = np.array(err).T, np.array(weight).T  # (renders, questions)

    def mae(rows: np.ndarray) -> float:
        w = weight[rows].sum(0)
        return float(
            np.mean(
                [
                    (err[rows][:, j] * weight[rows][:, j]).sum() / w[j]
                    for j in range(len(w))
                    if w[j] > 0
                ]
            )
        )

    rows = np.arange(len(recs))
    return {
        "source": f"{METADATA_CSV} *_fraction (raw; debiased is forbidden here); "
        "N = the task's summed answer counts",
        "fit_bank": c4.default_bank().name,
        "n_fit_with_votes": len(fit_rows),
        "n_fit_candidates": len(fit),
        "questions": questions,
        "render_mean_weighted_mae": mae(rows),
        "render_mean_weighted_mae_ci95": _boot_ci(rows, mae),
    }


def paired_scores(
    cell: vj.Cell,
    manifest: dict,
    renders: dict[str, np.ndarray],
    reals: dict[str, np.ndarray],
    inputs: dict[str, list[np.ndarray]],
    emb: dict[str, np.ndarray],
    cache_ids: list[str],
) -> dict:
    """Each render against its own target: re-identification, noise-floor ratio, pixels, votes."""
    from realism_loop import judge as c4

    recs, k = manifest["readbacks"], paired.K_COPIES
    real_uids = list(reals)
    real_oids = [int(uid.rsplit("_", 1)[1]) for uid in real_uids]
    target_rows = [real_uids.index(rec["uid"]) for rec in recs]
    e_render, e_real = emb["render"], emb["real"]
    e_target = e_real[target_rows]

    # The gallery holds each cell real once, from the same bench stamps as its target.
    bank_path = bank_for(cell)
    bank, bank_ids, _ = c4.load_bank(bank_path, c4.MANIFEST)
    keep = ~np.isin(bank_ids, real_oids)
    gallery = np.concatenate([bank[keep], e_real])
    gallery_ids = [*bank_ids[keep].tolist(), *real_oids]
    c4.assert_clean(gallery_ids, c4.holdout_ids())
    if len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError("A gallery id appears twice; the original must be present exactly once")
    g_rows = [int(keep.sum()) + r for r in target_rows]
    reid = paired.rank_summary(paired.reid_ranks(e_render, gallery, g_rows), len(gallery))
    reid_dev = paired.rank_summary(paired.reid_ranks(e_render, e_real, target_rows), len(e_real))
    orient = {
        name: paired.rank_summary(
            paired.reid_ranks(emb["orient"][j :: len(paired.ORIENTATIONS)], gallery, g_rows),
            len(gallery),
        )
        for j, name in enumerate(paired.ORIENTATIONS)
    }

    per, ratios, az_r = {}, [], []
    for i, rec in enumerate(recs):
        floors = {
            key: paired.floor_distances(e_target[i], emb[key][i * k : (i + 1) * k])
            for key in ("copies_denoised", "copies_raw")
        }
        floor = floors["copies_raw"]["real_to_copy_median"]
        d = float(np.linalg.norm(e_render[i] - e_target[i]))
        others = np.delete(e_real, target_rows[i], axis=0)
        d_pop = float(np.median(np.linalg.norm(others - e_target[i], axis=1)))
        d_orient = [
            float(np.linalg.norm(emb["orient"][i * len(paired.ORIENTATIONS) + j] - e_target[i]))
            for j in range(len(paired.ORIENTATIONS))
        ]
        real = reals[rec["uid"]]
        radius = min(3 * rec["catalogue"]["petroRad_r"] / SDSS_PX, STAMP / 2 - 1)
        az = paired.azimuthal_residual(renders[rec["id"]], real, radius)
        copy = inputs["copies_denoised"][i * k]
        per[rec["id"]] = {
            "c4_distance": d,
            "floor": floors,
            "ratio": d / floor,
            "ratio_denoised": d / floors["copies_denoised"]["real_to_copy_median"],
            "ratio_copy_to_copy": d / floors["copies_denoised"]["copy_to_copy_median"],
            "population_ratio": d_pop / floor,
            "orientation_ratio": [x / floor for x in d_orient],
            "reduced_chi2_gri": paired.reduced_chi2(renders[rec["id"]], real),
            "azimuthal": az,
            # The noise model on itself: chi^2 of a denoised copy against the observed real reads
            # ~1; its azimuthal rms reads 2-4.5, the PSF-scale smoothing showing in the core.
            "noise_check_chi2_gri": paired.reduced_chi2(copy, real),
            "noise_check_azimuthal_rms_gri": paired.azimuthal_residual(copy, real, radius)[
                "rms_sigma"
            ],
        }
        ratios.append(d / floor)
        az_r.append(az["rms_sigma"][1])
    ratios, az_r = np.array(ratios), np.array(az_r)

    def med(key: str, sub=None) -> float:
        vals = [v[key] if sub is None else v[key][sub] for v in per.values()]
        return float(np.median(vals))

    domain = {}
    if cache_ids:
        rows = [next(i for i, r in enumerate(recs) if r["id"] == o) for o in cache_ids]
        d_cache = np.linalg.norm(emb["cache"] - e_target[rows], axis=1)
        cache_ratios = {
            o: float(d / per[o]["floor"]["copies_raw"]["real_to_copy_median"])
            for o, d in zip(cache_ids, d_cache, strict=True)
        }
        domain = {
            "n_in_cache": len(cache_ids),
            "median_bench_vs_cache_ratio": float(np.median(list(cache_ratios.values()))),
            "per_target_ratio": cache_ratios,
        }
    return {
        "gallery_bank": bank_path.name,
        "gallery_n": len(gallery),
        "reid": reid,
        "reid_dev_only": reid_dev,
        "reid_orientation_control": orient,
        "distance_ratio": {
            "median": float(np.median(ratios)),
            "ci95": _boot_ci(ratios, np.median),
            "median_denoised": med("ratio_denoised"),
            "median_copy_to_copy": med("ratio_copy_to_copy"),
            "median_population": med("population_ratio"),
            "floor_variant": "two-draw",
        },
        "pixels": {
            "reduced_chi2_r_median": float(
                np.median([v["reduced_chi2_gri"][1] for v in per.values()])
            ),
            "azimuthal_rms_r_median": float(np.median(az_r)),
            "azimuthal_rms_r_ci95": _boot_ci(az_r, np.median),
            "noise_check_chi2_r_median": float(
                np.median([v["noise_check_chi2_gri"][1] for v in per.values()])
            ),
            "noise_check_azimuthal_rms_r_median": float(
                np.median([v["noise_check_azimuthal_rms_gri"][1] for v in per.values()])
            ),
            "position_angle": "unconditioned: no PA column in probe metadata, bench manifest "
            "Hart+16 or Simard+11 table 1; azDeg is a hash of the id",
        },
        "domain_check": domain,
        "votes": vote_scores(recs, real_uids, e_render, e_real),
        "per_render": per,
        "settings": {"k_copies": k, "orientations": list(paired.ORIENTATIONS), "gain": paired.GAIN},
    }


def visual_scores(
    cell: vj.Cell, survey_id: str, renders: dict, reals: dict, tier: str, args: argparse.Namespace
) -> dict:
    cfg = vj.load_config()
    model = VISUAL_MODELS[tier]
    pool = vj.CellPool(
        cell, survey_id, reals, renders, cfg.instruments[cell.instrument].gz2_stretch
    )
    trials = vj.plan_trials(
        pool, n_trials=args.trials, k=cfg.k, control_fraction=cfg.control_fraction, seed=cfg.seed
    )
    images, _ = vj.build_images([pool])
    client = vj.make_client()
    estimates = vj.estimate_cost(client, trials, images, cfg, [model], cfg.max_tokens, batch=False)
    vj.cost_gate(estimates, cfg.cost_gate_usd, args.yes, args.max_cost, batch=False)
    budget = vj.Budget(cap=args.max_cost)
    records = vj.run_sync(
        client, trials, images, cfg, model, cfg.max_tokens, budget, cfg.concurrency
    )
    summary = vj.score(records, cfg.k)
    return {"model": model, "spent_usd": budget.spent, "summary": summary, "records": records}


def score(args: argparse.Namespace) -> dict:
    started = time.perf_counter()
    batch: Path = args.batch.resolve()
    manifest, renders = load_batch(batch)
    cell, survey_id = load_cell(manifest["cell"])
    reals, excluded = cell_reals(cell, survey_id)
    if missing := set(manifest["targets"]) - set(reals):
        raise ValueError(f"Targets {sorted(missing)[:3]} are no longer clean cell reals")
    out: dict = {
        "batch": str(batch),
        "cell": cell.cell_id,
        "seed": manifest["seed"],
        "n": len(renders),
        "targets": manifest["targets"],
        "git_sha": manifest["git_sha"],
        "hypothesis": manifest.get("hypothesis"),
        "overrides": manifest.get("overrides"),
        "n_reals": len(reals),
        "reference_exclusions": excluded,
    }
    if not args.no_c4:
        from realism_loop import judge as c4

        device = c4.resolve_device(args.device)
        t0 = time.perf_counter()
        nmgy = {"render": list(renders.values()), "real": list(reals.values())}
        inputs, baked, cache_ids = {}, {}, []
        if not args.no_paired:
            inputs = paired_inputs(manifest, reals)
            cache_ids, baked["cache"] = cache_stamps([rec["id"] for rec in manifest["readbacks"]])
        emb, timing = embed_pass({**nmgy, **inputs}, baked, device)
        out["c4"] = c4_scores(cell, emb["render"], emb["real"], reals, renders, device)
        out["c4"].update(timing, prepare_seconds=round(time.perf_counter() - t0, 1))
        if not args.no_paired:
            t0 = time.perf_counter()
            out["paired"] = paired_scores(cell, manifest, renders, reals, inputs, emb, cache_ids)
            out["paired"]["seconds"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    rows_g = [morphology_row(f) for f in renders.values()]
    rows_r = [morphology_row(f) for f in reals.values()]
    out["morphology"] = {
        m: morphology_deltas(
            np.array([row[m] for row in rows_g]), np.array([row[m] for row in rows_r])
        )
        for m in MORPH_METRICS
    }
    out["morphology_per_render"] = dict(zip(renders, rows_g, strict=True))
    out["morphology_seconds"] = round(time.perf_counter() - t0, 1)
    if args.visual != "none":
        out["visual"] = visual_scores(cell, survey_id, renders, reals, args.visual, args)
    out["score_seconds"] = round(time.perf_counter() - started, 1)
    (batch / "score.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    text = summary_text(out)
    (batch / "summary.txt").write_text(text + "\n")
    print(text)
    return out


def summary_text(s: dict) -> str:
    lines = [
        f"{s['cell']}  n={s['n']} renders vs {s['n_reals']} DEV reals  seed {s['seed']}  "
        f"sha {s['git_sha']}",
        f"reference QA dropped: padded {len(s['reference_exclusions']['padded'])}, "
        f"glitched {sorted(s['reference_exclusions']['glitched'])}, "
        f"not probe-train {len(s['reference_exclusions']['not_probe_train'])}",
    ]
    if c4 := s.get("c4"):
        lines.append(f"C4 ({c4['bank']}, {c4['bank_n']} reals; coarse morphology only)")
        for name in ("sliced_wasserstein", "energy_distance", "coverage"):
            g, r = c4["render"][name], c4["matched_reals"][name]
            lines.append(
                f"  {name:<19} renders {g['score']:8.3f}  matched reals {r['score']:8.3f}  "
                f"floor {g['floor']:8.3f} [{g['floor_ci95'][0]:.3f}, {g['floor_ci95'][1]:.3f}]"
            )
    if p := s.get("paired"):
        r, dr, px = p["reid"], p["distance_ratio"], p["pixels"]
        lines.append(
            f"Paired (each render vs its own target; gallery {p['gallery_bank']}, "
            f"{p['gallery_n']} reals)"
        )
        lines.append(
            f"  re-id rank        median {r['median_rank']:.0f} {r['median_rank_ci95']}  "
            f"mean log10 {r['mean_log10_rank']:.2f} [{r['mean_log10_rank_ci95'][0]:.2f}, "
            f"{r['mean_log10_rank_ci95'][1]:.2f}]  top1/10/100 {r['top1']:.2f}/{r['top10']:.2f}/"
            f"{r['top100']:.2f}  chance median {r['chance']['median_rank']:.0f} log10 "
            f"{r['chance']['mean_log10_rank']:.2f}"
        )
        d = p["reid_dev_only"]
        lines.append(
            f"  re-id, DEV only  median {d['median_rank']:.0f} of {d['n_gallery']}  "
            f"top1 {d['top1']:.2f} (chance {d['chance']['top1']:.2f})"
        )
        o = p["reid_orientation_control"]
        lines.append(
            "  orientation ctl  "
            + "  ".join(
                f"{k} median rank {v['median_rank']:.0f} top1 {v['top1']:.2f}" for k, v in o.items()
            )
        )
        lines.append(
            f"  distance/floor   {dr['median']:.2f} [{dr['ci95'][0]:.2f}, {dr['ci95'][1]:.2f}]  "
            f"{dr['floor_variant']} (denoised {dr['median_denoised']:.2f}, copy-to-copy "
            f"{dr['median_copy_to_copy']:.2f}; another cell real {dr['median_population']:.2f})"
        )
        lines.append(
            f"  pixels r         chi2 {px['reduced_chi2_r_median']:.1f}  azimuthal rms "
            f"{px['azimuthal_rms_r_median']:.1f} sigma  (noise-model check: chi2 "
            f"{px['noise_check_chi2_r_median']:.2f}, "
            f"az rms {px['noise_check_azimuthal_rms_r_median']:.2f})"
        )
        if dc := p["domain_check"]:
            lines.append(
                f"  bench vs cache   same galaxy {dc['median_bench_vs_cache_ratio']:.2f} "
                f"floors apart (n={dc['n_in_cache']})"
            )
        v = p["votes"]
        lines.append(
            f"  GZ2 votes        probes on {v['n_fit_with_votes']} probe-train bank "
            f"stamps; render weighted MAE {v['render_mean_weighted_mae']:.3f}"
        )
        for q, row in v["questions"].items():
            g, c = row["render"], row["real_control"]
            if not g.get("n"):
                continue
            pop = row["population"]
            lines.append(
                f"    {q:<14} MAE render {g['weighted_mae']:.3f} real {c['weighted_mae']:.3f}  "
                f"in Beta95 {g['within_beta95']:.2f}/{c['within_beta95']:.2f}  "
                f"pred median render {pop['render_predicted']['median']:.2f} real "
                f"{pop['real_predicted']['median']:.2f} "
                f"gz2 {pop['real_gz2'].get('median', float('nan')):.2f}"
                f"  cv r2 {row['probe']['cv_r2']:.2f}"
            )
    lines.append("Morphology (median render - median real, bootstrap 95%; real-vs-real |d| p95)")
    for name, m in s["morphology"].items():
        flag = "BEYOND FLOOR" if m["beyond_floor"] else "within floor"
        if name in REPORT_ONLY:
            flag += " (from C; no vote)"
        lines.append(
            f"  {name:<14} render {m['render_median']:7.3f}  real {m['real_median']:7.3f}  "
            f"d {m['delta']:+7.3f} [{m['delta_ci95'][0]:+.3f}, {m['delta_ci95'][1]:+.3f}]  "
            f"floor {m['floor_abs95']:.3f}  {flag}"
        )
    if v := s.get("visual"):
        for row in v["summary"].values():
            lines.append("Visual " + vj.summary_line(row))
    lines.append(f"scored in {s['score_seconds']}s")
    return "\n".join(lines)


# --------------------------------------------------------------------------- compare


def metric_table(s: dict) -> dict[str, dict]:
    """Every comparable metric as a distance to the reals (lower is better) and its noise unit."""
    rows = {}
    if c4 := s.get("c4"):
        for name in ("sliced_wasserstein", "energy_distance"):
            # Excess over each sample's own-n floor: SW and energy distance are biased by n,
            # and the renders and their matched reals differ in n.
            g, r = c4["render"][name], c4["matched_reals"][name]
            lo, hi = g["floor_ci95"]
            rows[f"c4.{name}"] = {
                "value": g["score"],
                "distance": abs((g["score"] - g["floor"]) - (r["score"] - r["floor"])),
                "noise": (hi - lo) / 2,
            }
    if p := s.get("paired"):
        r = p["reid"]
        lo, hi = r["mean_log10_rank_ci95"]
        rows["paired.reid_log_rank"] = {
            "value": r["mean_log10_rank"],
            "distance": r["mean_log10_rank"],
            "noise": (hi - lo) / 2,
        }
        lo, hi = p["distance_ratio"]["ci95"]
        rows["paired.distance_ratio"] = {
            "value": p["distance_ratio"]["median"],
            "distance": p["distance_ratio"]["median"],
            "noise": (hi - lo) / 2,
        }
        lo, hi = p["pixels"]["azimuthal_rms_r_ci95"]
        rows["paired.azimuthal_rms_r"] = {
            "value": p["pixels"]["azimuthal_rms_r_median"],
            "distance": p["pixels"]["azimuthal_rms_r_median"],
            "noise": (hi - lo) / 2,
        }
        lo, hi = p["votes"]["render_mean_weighted_mae_ci95"]
        rows["paired.vote_mae"] = {
            "value": p["votes"]["render_mean_weighted_mae"],
            "distance": p["votes"]["render_mean_weighted_mae"],
            "noise": (hi - lo) / 2,
        }
    for name, m in s.get("morphology", {}).items():
        if name in REPORT_ONLY:
            continue
        rows[f"morph.{name}"] = {
            "value": m["render_median"],
            "distance": abs(m["delta"]),
            "noise": m["floor_abs95"],
        }
    for row in (s.get("visual") or {}).get("summary", {}).values():
        if row["detection_rate"] is not None:
            lo, hi = row["detection_wilson95"]
            rows["visual.detection"] = {
                "value": row["detection_rate"],
                "distance": max(row["detection_rate"] - row["chance"], 0.0),
                "noise": (hi - lo) / 2,
            }
    return rows


# Energy distance is primary beside SW: on the S2 smoke a x1.45 framing fix moved it +1.5 sigma
# while SW moved +0.6, so SW alone missed a change that was plainly toward the reals.
# The paired metrics are primary only when both scores carry a paired section; an older or
# --no-paired score is compared on the rest, with a note. Re-id is read as the mean log10 rank:
# the median rank of 12 renders often bootstraps to a zero-width interval.
PAIRED_PRIMARY = ("paired.reid_log_rank", "paired.distance_ratio")
PRIMARY_DEFAULT = (
    "c4.sliced_wasserstein",
    "c4.energy_distance",
    *(f"morph.{m}" for m in MORPH_METRICS if m not in REPORT_ONLY),
    *PAIRED_PRIMARY,
)


def compare_scores(
    baseline: dict,
    candidate: dict,
    *,
    primary: Sequence[str] = PRIMARY_DEFAULT,
    tolerance: float = 1.0,
) -> dict:
    """KEEP only if some primary metric moves toward the reals by more than its real-vs-real
    noise and no metric moves away by more than `tolerance` noise units."""
    for key in ("cell", "seed", "targets"):
        if baseline.get(key) != candidate.get(key):
            raise ValueError(
                f"Batches differ in {key}; render the baseline with the same cell/seed/n"
            )
    if (baseline.get("c4") or {}).get("bank") != (candidate.get("c4") or {}).get("bank"):
        raise ValueError("Batches were scored against different C4 banks")
    notes = []
    if "paired" in baseline and "paired" in candidate:
        if baseline["paired"]["gallery_bank"] != candidate["paired"]["gallery_bank"]:
            raise ValueError("Batches were paired against different re-id galleries")
        base_floor = baseline["paired"]["distance_ratio"].get("floor_variant")
        cand_floor = candidate["paired"]["distance_ratio"].get("floor_variant")
        if not base_floor or not cand_floor or base_floor != cand_floor:
            raise ValueError(
                "Cannot compare paired.distance_ratio without matching noise floor variants "
                f"(baseline: {base_floor or 'unlabelled'}, "
                f"candidate: {cand_floor or 'unlabelled'}). "
                "Re-score both batches with the same floor."
            )
    elif skipped := [p for p in primary if p.startswith("paired.")]:
        primary = [p for p in primary if not p.startswith("paired.")]
        lacking = [
            n for n, s in (("baseline", baseline), ("candidate", candidate)) if "paired" not in s
        ]
        notes.append(
            f"paired metrics skipped, no paired section in {', '.join(lacking)}: "
            f"{', '.join(skipped)}"
        )
    base, cand = metric_table(baseline), metric_table(candidate)
    if missing := [p for p in primary if p not in base or p not in cand]:
        raise KeyError(f"Primary metrics {missing} are not in both scores")
    rows, improved, regressed, uninformative = {}, [], [], []
    for name in sorted(set(base) & set(cand)):
        b, c = base[name], cand[name]
        noise = max(b["noise"], c["noise"])
        if not noise > 0:
            # A zero real-vs-real spread means the metric is stuck (a fit at its fallback), and
            # any change would count as signal.
            uninformative.append(name)
            continue
        gain = b["distance"] - c["distance"]  # positive: candidate is closer to the reals
        state = "same"
        if gain > noise:
            state = "improved"
            if name in primary:
                improved.append(name)
        elif -gain > tolerance * noise:
            state = "regressed"
            regressed.append(name)
        rows[name] = {
            "baseline": b["value"],
            "candidate": c["value"],
            "distance_baseline": b["distance"],
            "distance_candidate": c["distance"],
            "noise": noise,
            "gain_in_noise_units": gain / noise
            if noise > 0
            else math.copysign(math.inf, gain)
            if gain
            else 0.0,
            "state": state,
            "primary": name in primary,
        }
    reasons = []
    if regressed:
        reasons.append(f"regressed beyond {tolerance:g} noise: {', '.join(regressed)}")
    if not improved:
        reasons.append("no primary metric improved beyond real-vs-real noise")
    if uninformative:
        reasons.append(f"excluded, zero real-vs-real noise: {', '.join(uninformative)}")
    verdict = "KEEP" if improved and not regressed else "DROP"
    if verdict == "KEEP":
        reasons.append(f"improved beyond noise: {', '.join(improved)}; nothing regressed")
    reasons += notes
    return {"verdict": verdict, "reasons": reasons, "metrics": rows, "primary": list(primary)}


def compare(args: argparse.Namespace) -> dict:
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    result = compare_scores(
        baseline, candidate, primary=args.primary or PRIMARY_DEFAULT, tolerance=args.tolerance
    )
    result.update(
        cell=candidate["cell"],
        baseline=str(args.baseline),
        candidate=str(args.candidate),
        hypothesis=candidate.get("hypothesis"),
        candidate_sha=candidate.get("git_sha"),
    )
    out = args.out or args.candidate.parent / "compare.json"
    out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(f"{result['verdict']}: {'; '.join(result['reasons'])}")
    for name, r in result["metrics"].items():
        print(
            f"  {'*' if r['primary'] else ' '} {name:<26} "
            f"{r['baseline']:9.3f} -> {r['candidate']:9.3f}  "
            f"gain {r['gain_in_noise_units']:+6.2f} noise  {r['state']}"
        )
    return result


# --------------------------------------------------------------------------- log


def key_deltas(result: dict, limit: int = 4) -> str:
    moved = [kv for kv in result["metrics"].items() if abs(kv[1]["gain_in_noise_units"]) >= 0.05]
    rows = sorted(moved, key=lambda kv: -abs(kv[1]["gain_in_noise_units"]))[:limit]
    if not rows:
        return "no metric moved"
    return ", ".join(
        f"{name} {r['baseline']:.3g}->{r['candidate']:.3g} ({r['gain_in_noise_units']:+.1f}σ)"
        for name, r in rows
    )


def log_line(args: argparse.Namespace) -> str:
    result = json.loads(args.compare.read_text()) if args.compare else {}
    hypothesis = args.hypothesis or result.get("hypothesis")
    if not hypothesis:
        raise ValueError("A log line needs --hypothesis (or a compare.json that records one)")
    cell = args.cell or result.get("cell")
    verdict = args.verdict or result.get("verdict")
    if not cell or not verdict:
        raise ValueError("A log line needs a cell and a verdict: pass --compare or both flags")
    deltas = args.deltas or (key_deltas(result) if result else "")
    sha = result.get("candidate_sha") or git_sha()
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    return f"- {date} | {sha} | {cell} | {hypothesis} | {deltas} | {verdict}"


def append_log(args: argparse.Namespace, path: Path = LOG_PATH) -> str:
    line = log_line(args)
    if not path.exists():
        path.write_text(
            "# Loop log\n\nOne line per trial: date | sha | cell | hypothesis | key deltas "
            "(gain in real-vs-real noise units) | verdict. Kept trials also have a commit.\n\n"
        )
    with path.open("a") as fh:
        fh.write(line.replace("\n", " ") + "\n")
    print(line)
    return line


# --------------------------------------------------------------------------- contact sheet


def contact_sheet(args: argparse.Namespace) -> Path:
    """Each render beside its own target real, both through the visual judge's `present`."""
    import io

    from PIL import Image, ImageDraw

    batch: Path = args.batch.resolve()
    manifest, renders = load_batch(batch)
    cell, survey_id = load_cell(manifest["cell"])
    gz2 = vj.load_config().instruments[cell.instrument].gz2_stretch
    by_uid = {rec["uid"]: rec for rec in manifest["readbacks"]}
    reals = vj.load_bench_references(cell.reference, survey_id)
    label_h, gap, cols = 14, 6, args.cols
    tiles = []
    for uid, rec in by_uid.items():
        pair = [
            Image.open(io.BytesIO(vj.present(img, survey_id, gz2))).convert("RGB")
            for img in (renders[rec["id"]], reals[uid])
        ]
        w, h = pair[0].size
        tile = Image.new("RGB", (2 * w + 2, h + label_h), (40, 40, 40))
        tile.paste(pair[0], (0, label_h))
        tile.paste(pair[1], (w + 2, label_h))
        cat = rec["catalogue"]
        ImageDraw.Draw(tile).text(
            (2, 1),
            f'render | real {rec["id"]}  r={cat["modelMag_r"]:.1f} R={cat["petroRad_r"]:.1f}"',
            fill=(230, 230, 230),
        )
        tiles.append(tile)
    tw, th = tiles[0].size
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * (tw + gap) - gap, rows * (th + gap) - gap), (0, 0, 0))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * (tw + gap), (i // cols) * (th + gap)))
    out = args.out or batch / "contact_sheet.png"
    sheet.save(out)
    print(f"Wrote {out} ({len(tiles)} render | real pairs, {sheet.size[0]}x{sheet.size[1]})")
    return out


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "render", help="render a survey-matched batch for a cell (takes the GPU lock)"
    )
    p.add_argument("--cell", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overrides", type=Path, help=f"JSON with keys from {sorted(OVERRIDE_KEYS)}")
    p.add_argument("--hypothesis", help="recorded in the batch manifest and picked up by `log`")
    p.add_argument("--out", type=Path, required=True)

    p = sub.add_parser(
        "score", help="C4 + morphology (+ visual judge) against the cell's DEV reals"
    )
    p.add_argument("batch", type=Path)
    p.add_argument("--visual", choices=("none", *VISUAL_MODELS), default="none")
    p.add_argument("--max-cost", type=float, help="hard USD cap for the visual judge")
    p.add_argument("--trials", type=int, default=20, help="visual judge trials, controls included")
    p.add_argument("--yes", action="store_true", help="accept a visual estimate above the gate")
    p.add_argument("--device", default="auto", choices=("auto", "mps", "cpu"))
    p.add_argument("--no-c4", action="store_true", help="skip C4 (morphology only)")
    p.add_argument(
        "--no-paired", action="store_true", help="skip the per-target paired scores (C4 needed)"
    )

    p = sub.add_parser("compare", help="keep/drop a candidate score against a baseline score")
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument(
        "--primary",
        nargs="+",
        help=f"metrics that may carry a KEEP (default {list(PRIMARY_DEFAULT)})",
    )
    p.add_argument("--tolerance", type=float, default=1.0, help="regression limit in noise units")
    p.add_argument("--out", type=Path)

    p = sub.add_parser("log", help="append one line to docs/loop_log.md")
    p.add_argument("--hypothesis")
    p.add_argument("--compare", type=Path, help="compare.json supplying cell, deltas and verdict")
    p.add_argument("--cell")
    p.add_argument("--verdict", choices=("KEEP", "DROP", "INCONCLUSIVE"))
    p.add_argument("--deltas", help="free-text key deltas when there is no compare.json")

    p = sub.add_parser("contact-sheet", help="PNG of renders beside their target reals")
    p.add_argument("batch", type=Path)
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--out", type=Path)

    args = parser.parse_args(argv)
    {
        "render": render,
        "score": score,
        "compare": compare,
        "log": append_log,
        "contact-sheet": contact_sheet,
    }[args.command](args)


if __name__ == "__main__":
    main()
