#!/usr/bin/env python3
"""Blind "spot the render" visual judge: Claude picks the synthetic galaxy from a grid.

    visual_judge.py cells                                   # what the matrix can run today
    visual_judge.py run --trials 40                         # every runnable cell, sync mode
    visual_judge.py run --mode batch --model claude-opus-5-5 claude-sonnet-5-5 --yes
    visual_judge.py run --cells S2-spiral-isolated-sdss --trials 5 --control-fraction 0.2 \
        --model claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5 --max-tokens 4000 --max-cost 1

A trial is an odd-one-out grid of k images: k-1 real DEV galaxies and one render at a seeded
random position, each image preceded by its "Image n" label. Control trials show k reals and ask
the same question; their pick distribution measures position bias and false confidence, which
is the real-vs-real floor every judge needs before its numbers are trusted (AGENTS.md).

Presentation parity is the whole game. Renders are forward-modelled to the cell's instrument
(pixel scale, size, PSF, noise) by tools/realism_loop/forward_model.py, then reals and renders go
through ONE function, `present`, which applies the shared Lupton asinh stretch and writes a
metadata-free PNG. The model never sees a filename, id or path.

Outputs go to datasets/splat_realism_bench/visual_judge_runs/<timestamp>/ (gitignored):
plan.json (the answer key), trials.jsonl, summary.json and images/ for human review.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import itertools
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.forward_model import (  # noqa: E402
    SURVEY_PROFILES,
    apply_mode_b_forward_model,
    encode_clean_rgb_png_bytes,
    estimate_corner_sky,
    inspect_png_chunks,
    load_band_specs,
    survey_cutout_to_clean_png_bytes,
)
from tools.realism_loop.reference_qa import drop_glitched  # noqa: E402

BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
CONFIG_PATH = REPO_ROOT / "configs" / "visual_judge.yaml"
CHECKPOINTS_PATH = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
RUNS_DIR = BENCH_DIR / "visual_judge_runs"
REFERENCES_DIR = BENCH_DIR / "references"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
CACHE_WRITE_MULTIPLIER = 1.25  # 5-minute TTL

# --------------------------------------------------------------------------- config

Range = tuple[float | None, float | None]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelSpec(_Strict):
    effort: Literal["low", "medium", "high", "xhigh", "max"]
    server_fallback: bool
    usd_per_mtok_in: float = Field(gt=0)
    usd_per_mtok_out: float = Field(gt=0)
    cache_read_multiplier: float = Field(gt=0, le=1)


class Gz2Stretch(_Strict):
    """Galaxy Zoo 2 colour recipe (Willett et al. 2013; docs/realism_research/16): gri composite,
    f(x) = asinh(alpha*Q*x)/Q, Lupton's hue-preserving R = r*f(I)/I.

    The input unit the recipe was defined on is unverified (it is not nanomaggies: alpha=0.06 on
    nMgy renders a near-black frame), so `input_scale` is required rather than defaulted.
    """

    q: float = Field(gt=0)
    alpha: float = Field(gt=0)
    band_scales_gri: tuple[float, float, float]
    input_scale: float = Field(gt=0)


class Instrument(_Strict):
    survey_id: str
    # null: the survey profile's Lupton stretch in forward_model.py. Either way one stretch per
    # cell, applied identically to reals and renders.
    gz2_stretch: Gz2Stretch | None = None

    @model_validator(mode="after")
    def _known(self) -> Instrument:
        if self.survey_id not in SURVEY_PROFILES:
            raise ValueError(
                f"Unknown survey_id {self.survey_id!r}; known {sorted(SURVEY_PROFILES)}"
            )
        return self


class RenderSource(_Strict):
    spec: str  # a webgpu_batch_render.mjs batch spec naming linearOutPath per job
    pixel_scale_arcsec: float = Field(gt=0)  # the readback carries no angular scale
    flux: Literal["catalogue-r", "nmgy"]  # nor flux units
    catalogue: str | None = None
    psf_fwhm_r_key: str | None = None
    where: dict[str, Range] = {}

    @model_validator(mode="after")
    def _catalogue_needed(self) -> RenderSource:
        if (self.flux == "catalogue-r" or self.psf_fwhm_r_key or self.where) and not self.catalogue:
            raise ValueError("catalogue-r flux, catalogue PSF and `where` all need `catalogue`")
        return self


class ReferenceSource(_Strict):
    bench_categories: list[str] = []
    folder: bool = False  # references/<cell_id>/
    where: dict[str, Range] = {}

    @model_validator(mode="after")
    def _one_source(self) -> ReferenceSource:
        if bool(self.bench_categories) == self.folder:
            raise ValueError("A reference names bench_categories or folder: true, not both/neither")
        return self


class Cell(_Strict):
    scale: str
    morphology: str
    scene: str
    instrument: str
    render: RenderSource | None = None
    reference: ReferenceSource | None = None

    @property
    def cell_id(self) -> str:
        return f"{self.scale}-{self.morphology}-{self.scene}-{self.instrument}"


class Axes(_Strict):
    scales: list[str]
    morphologies: list[str]
    scenes: list[str]
    instruments: list[str]


class CriticConfig(_Strict):
    """The high-resolution critic (tools/realism_loop/critic.py): issue lists, not picks.

    Effort is the critic's own per model, so the blind judge's tiering stays untouched."""

    models: list[str] = Field(min_length=1)  # the default critic tiers, cheapest first
    reference_model: str  # run in critic mode only as a point of comparison
    effort: dict[str, Literal["low", "medium", "high", "xhigh", "max"]]
    max_tokens: int = Field(ge=1024)
    calibration_cap_usd: float = Field(gt=0)
    matrix_cap_usd: float = Field(gt=0)
    whole_px: int = Field(ge=256, le=1568)
    crop_px: int = Field(ge=256, le=1568)
    reference_px: int = Field(ge=256, le=1568)
    n_references: int = Field(ge=0, le=4)
    rubrics: str  # repo-relative YAML of per-element checklists

    @model_validator(mode="after")
    def _efforts(self) -> CriticConfig:
        if missing := {*self.models, self.reference_model} - set(self.effort):
            raise ValueError(f"Critic models {sorted(missing)} have no effort")
        return self


class JudgeConfig(_Strict):
    seed: int
    k: int = Field(ge=2)
    control_fraction: float = Field(ge=0, lt=1)
    trials_per_cell: int = Field(ge=1)
    max_tokens: int = Field(ge=256)
    concurrency: int = Field(ge=1)
    cost_gate_usd: float = Field(gt=0)
    est_output_tokens_per_trial: int = Field(ge=1)
    default_model: str
    models: dict[str, ModelSpec]
    instruments: dict[str, Instrument]
    axes: Axes
    cells: list[Cell]
    critic: CriticConfig | None = None

    @model_validator(mode="after")
    def _consistent(self) -> JudgeConfig:
        if self.default_model not in self.models:
            raise ValueError(f"default_model {self.default_model} has no models entry")
        if self.critic and (
            unpriced := {*self.critic.models, self.critic.reference_model} - set(self.models)
        ):
            raise ValueError(f"Critic models {sorted(unpriced)} have no models entry (prices)")
        known_scales = set(json.loads(CHECKPOINTS_PATH.read_text())["checkpoints"])
        if unknown := set(self.axes.scales) - known_scales:
            raise ValueError(
                f"Scales {sorted(unknown)} are not checkpoints in {CHECKPOINTS_PATH.name}"
            )
        if unknown := set(self.axes.instruments) - set(self.instruments):
            raise ValueError(f"Instruments {sorted(unknown)} have no survey mapping")
        seen = set()
        for cell in self.cells:
            for value, allowed in (
                (cell.scale, self.axes.scales),
                (cell.morphology, self.axes.morphologies),
                (cell.scene, self.axes.scenes),
                (cell.instrument, self.axes.instruments),
            ):
                if value not in allowed:
                    raise ValueError(f"Cell {cell.cell_id}: {value!r} is not on its axis {allowed}")
            if cell.cell_id in seen:
                raise ValueError(f"Cell {cell.cell_id} is declared twice")
            seen.add(cell.cell_id)
        return self


def load_config(path: Path = CONFIG_PATH) -> JudgeConfig:
    return JudgeConfig.model_validate(yaml.safe_load(path.read_text()))


# --------------------------------------------------------------------------- references


def holdout_ids(manifest: dict) -> frozenset[str]:
    """Every id a HOLDOUT entry names. Read from manifest metadata; no HOLDOUT file is opened."""
    ids = {
        str(value)
        for entry in manifest["entries"]
        if entry["split"] == "HOLDOUT"
        for value in (entry.get("object_id"), entry.get("uid"), entry.get("dr7objid"))
        if value is not None
    }
    if not ids:
        raise ValueError("The manifest names no HOLDOUT ids; the exclusion would be empty")
    return frozenset(ids)


def assert_no_holdout(ids: Sequence[str], holdout: frozenset[str], what: str) -> None:
    if leaked := sorted(set(map(str, ids)) & holdout):
        raise ValueError(f"{what} contains {len(leaked)} HOLDOUT ids (first {leaked[:3]})")


def _within(row: dict, where: dict[str, Range]) -> bool:
    for key, (lo, hi) in where.items():
        if row.get(key) is None:
            raise KeyError(
                f"Row {row.get('object_id') or row.get('uid')} lacks `{key}` for `where`"
            )
        value = float(row[key])
        if (lo is not None and value < lo) or (hi is not None and value >= hi):
            return False
    return True


def load_bench_references(
    ref: ReferenceSource, survey_id: str, manifest_path: Path | None = None
) -> dict[str, np.ndarray]:
    """DEV cutouts for the given categories, chosen through the manifest only.

    cutouts_f32/ holds more files than the manifest names and HOLDOUT files sit beside DEV ones,
    so the directory is never globbed: ids are fixed from DEV entries, checked against every
    HOLDOUT id, and only then turned into paths.
    """
    manifest_path = manifest_path or MANIFEST_PATH
    manifest = json.loads(manifest_path.read_text())
    holdout = holdout_ids(manifest)
    entries = [
        e
        for e in manifest["entries"]
        if e["split"] == "DEV"
        and e["category"] in ref.bench_categories
        and e["survey"] == survey_id
        and _within(e, ref.where)
    ]
    if any(e["split"] != "DEV" for e in entries):
        raise AssertionError("A non-DEV entry passed the DEV filter")
    assert_no_holdout([e["object_id"] for e in entries], holdout, "Reference set")
    assert_no_holdout([e["uid"] for e in entries], holdout, "Reference set")
    out = {}
    for e in entries:
        chw = np.load(manifest_path.parent / e["npy_path"]).astype(np.float32)
        if (
            chw.shape != (len(e["bands"]), e["cutout_px"], e["cutout_px"])
            or not np.isfinite(chw).all()
        ):
            raise ValueError(f"{e['npy_path']} has shape {chw.shape} or non-finite pixels")
        out[e["uid"]] = chw
    return out


def load_folder_references(folder: Path, n_bands: int, size: int) -> dict[str, np.ndarray]:
    """Linear CHW arrays from references/<cell_id>/; display images cannot take the stretch."""
    if stretched := [
        p.name for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]:
        raise ValueError(
            f"{folder} holds display images {stretched[:3]}; supply linear CHW .npy/.fits so "
            "reals and renders share one stretch"
        )
    out = {}
    for path in sorted(folder.iterdir()):
        if path.suffix == ".npy":
            chw = np.load(path)
        elif path.suffix in {".fits", ".fit"}:
            from astropy.io import fits

            chw = fits.getdata(path)
        else:
            continue
        chw = np.asarray(chw, dtype=np.float32)
        if chw.shape != (n_bands, size, size) or not np.isfinite(chw).all():
            raise ValueError(f"{path} must be finite ({n_bands}, {size}, {size}), got {chw.shape}")
        out[f"{folder.name}/{path.stem}"] = chw
    return out


def drop_padded(
    reals: dict[str, np.ndarray], max_zero_fraction: float = 1e-3
) -> tuple[dict, list[str]]:
    """Remove stamps cut at a survey frame edge. Their exactly-zero padding is a tell that marks
    them as real (no render has it), which would let the judge win by elimination."""
    kept, dropped = {}, []
    for image_id, chw in reals.items():
        if float((np.abs(chw).sum(axis=0) == 0).mean()) > max_zero_fraction:
            dropped.append(image_id)
        else:
            kept[image_id] = chw
    return kept, dropped


# --------------------------------------------------------------------------- renders


def _stable_seed(*parts: object) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "big")


def _catalogue_rows(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text())
    rows = raw["entries"] if isinstance(raw, dict) else raw
    return {str(row["object_id"]): row for row in rows}


def forward_renders(
    src: RenderSource, survey_id: str, holdout: frozenset[str], seed: int
) -> dict[str, np.ndarray]:
    """Forward-model each selected readback to the instrument's calibrated cutout.

    The readback contract (spec -> linear g,r,i frames) and the catalogue-r flux rule belong to
    the C4 survey judge, so both judges score the same pixels. The one addition here is optional
    per-target seeing: each reference real carries its own frame's PSF, so a render conditioned
    on a catalogue row gets that row's psfWidth_r rather than the canonical SDSS PSF.
    """
    from tools.realism_loop import judge as c4  # loads torch; only needed once a cell runs

    prof = SURVEY_PROFILES[survey_id]
    if prof.band_ids != ("sdss.g", "sdss.r", "sdss.i"):
        raise ValueError(f"The shared readback loader reads SDSS g,r,i only, not {survey_id}")
    renders = c4.read_renders(BENCH_DIR / src.spec)
    # Synthetic, but conditioned on catalogue rows: a HOLDOUT-conditioned render leaks the target.
    assert_no_holdout([rid for rid, _ in renders], holdout, f"Render batch {src.spec}")
    rows = _catalogue_rows(BENCH_DIR / src.catalogue) if src.catalogue else {}
    if rows and (missing := [rid for rid, _ in renders if rid not in rows]):
        raise KeyError(f"Renders {missing[:3]} have no row in {src.catalogue}")
    selected = [(rid, f) for rid, f in renders if not src.where or _within(rows[rid], src.where)]
    targets = {rid: float(row["modelMag_r"]) for rid, row in rows.items()} if rows else None
    if not src.psf_fwhm_r_key:
        frames = c4.forward_renders(
            selected,
            pixel_scale=src.pixel_scale_arcsec,
            flux=src.flux,
            targets=targets,
            seed=_stable_seed(seed, "detector"),
        )
        return {rid: frame for (rid, _), frame in zip(selected, frames, strict=True)}
    base_registry = load_band_specs()
    lam_r = base_registry["sdss.r"]["effective_wavelength_um"]
    out = {}
    for rid, frame in selected:
        # Seeing of the target's own frame, scaled per band by lambda^-0.2 (render_pilot.py).
        registry = deepcopy(base_registry)
        for band in prof.band_ids:
            ratio = registry[band]["effective_wavelength_um"] / lam_r
            registry[band]["typical_psf_fwhm_arcsec"] = (
                float(rows[rid][src.psf_fwhm_r_key]) * ratio**-0.2
            )
        if src.flux == "catalogue-r" and targets is not None:
            # Same rule as judge.forward_renders: one scalar so total r equals modelMag_r.
            frame = frame * (
                10 ** ((22.5 - targets[rid]) / 2.5) / float(frame[1].sum(dtype=np.float64))
            )
        out[rid] = apply_mode_b_forward_model(
            frame,
            src.pixel_scale_arcsec,
            survey_id,
            rng=_stable_seed(seed, "detector", rid),
            registry_bands=registry,
        )
    return out


# --------------------------------------------------------------------------- presentation


def gz2_rgb_u8(chw: np.ndarray, stretch: Gz2Stretch) -> np.ndarray:
    """GZ2 stretch on a calibrated g,r,i cutout after the same corner-sky subtraction the survey
    profile stretch uses. Over-range pixels are divided by their maximum channel (hue kept)."""
    arr = np.asarray(chw, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] != 3:
        raise ValueError(f"The GZ2 stretch needs a (3, H, W) g,r,i cutout, got {arr.shape}")
    sub = (arr - estimate_corner_sky(arr)[:, None, None]) * stretch.input_scale
    g, r, i = (sub[b] * stretch.band_scales_gri[b] for b in range(3))
    rgb = np.stack([i, r, g], axis=-1)
    inten = rgb.mean(axis=-1)
    safe = np.where(inten > 0, inten, 1.0)
    factor = np.where(
        inten > 0, np.arcsinh(stretch.alpha * stretch.q * safe) / stretch.q / safe, 0.0
    )
    rgb = np.clip(rgb * factor[..., None], 0.0, None)
    peak = rgb.max(axis=-1, keepdims=True)
    rgb = np.where(peak > 1.0, rgb / np.maximum(peak, 1e-12), rgb)
    return np.round(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def present(chw: np.ndarray, survey_id: str, gz2: Gz2Stretch | None = None) -> bytes:
    """The only route from calibrated pixels to what the judge sees, for reals and renders alike."""
    if gz2 is None:
        png = survey_cutout_to_clean_png_bytes(chw, survey_id)
    else:
        png = encode_clean_rgb_png_bytes(gz2_rgb_u8(chw, gz2))
    if inspect_png_chunks(png) != ["IHDR", "IDAT", "IEND"]:
        raise AssertionError("PNG carries chunks beyond IHDR/IDAT/IEND")
    return png


def _png_size(png: bytes) -> tuple[int, int]:
    return int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")


# --------------------------------------------------------------------------- trials


@dataclass(frozen=True)
class Trial:
    trial_id: str
    cell_id: str
    kind: Literal["render", "control"]
    image_ids: tuple[str, ...]  # in display order, position n is "Image n+1"
    render_position: int | None  # 1-based


@dataclass
class CellPool:
    cell: Cell
    survey_id: str
    reals: dict[str, np.ndarray]
    renders: dict[str, np.ndarray]
    gz2: Gz2Stretch | None = None


def plan_trials(
    pool: CellPool, *, n_trials: int, k: int, control_fraction: float, seed: int
) -> list[Trial]:
    """Seeded trial plan. No image repeats within a grid; across grids reals and renders cycle
    through shuffled decks so every image is used as evenly as the pool allows."""
    n_controls = round(n_trials * control_fraction)
    if control_fraction > 0 and n_controls == 0:
        raise ValueError(
            f"{n_trials} trials at control_fraction {control_fraction} give no controls"
        )
    need = k if n_controls else k - 1
    if len(pool.reals) < need:
        raise ValueError(
            f"{pool.cell.cell_id}: {len(pool.reals)} reals cannot fill a {k}-image grid"
        )
    if not pool.renders:
        raise ValueError(f"{pool.cell.cell_id}: no renders")
    rng = np.random.default_rng(_stable_seed(seed, "plan", pool.cell.cell_id))
    is_control = rng.permutation(n_trials) < n_controls
    kinds: list[Literal["render", "control"]] = ["control" if c else "render" for c in is_control]

    def deck(ids: list[str]):
        while True:
            for i in rng.permutation(len(ids)):
                yield ids[i]

    real_deck, render_deck = deck(sorted(pool.reals)), deck(sorted(pool.renders))
    trials = []
    for t, kind in enumerate(kinds):
        n_real = k if kind == "control" else k - 1
        chosen: list[str] = []
        while len(chosen) < n_real:
            rid = next(real_deck)
            if rid not in chosen:
                chosen.append(rid)
        position = None
        if kind == "render":
            position = int(rng.integers(1, k + 1))
            chosen.insert(position - 1, next(render_deck))
        trials.append(
            Trial(f"{pool.cell.cell_id}-{t:04d}", pool.cell.cell_id, kind, tuple(chosen), position)
        )
    return trials


SYSTEM_PROMPT = """\
You are a professional observational astronomer with years of experience inspecting survey \
imaging (SDSS, DECaLS, HSC, HST, JWST, Euclid) at the pixel level. You are taking part in a \
blind test of a galaxy image simulator.

You will be shown a small set of galaxy cutouts, each labelled "Image 1", "Image 2" and so on. \
All of them were taken through the same instrument, at the same pixel scale and size, and were \
converted to colour with exactly the same display stretch and file encoding. You are told that \
exactly one of them is synthetic: produced by a procedural renderer and passed through a \
simulated telescope and detector. The others are real observations.

Your task is to identify the synthetic image. Work as you would when vetting data for a paper. \
Look closely at, for example:
- the galaxy itself: light profile, bulge-to-disc structure, spiral-arm geometry and continuity, \
star-forming knots and HII regions, dust lanes, colour gradients and their consistency with the \
morphology;
- the optics: point-spread function, how sharp the brightest structure is compared with any \
stars, halos and diffraction features;
- the detector and sky: noise grain and its correlation, background level and flatness, \
saturation, bleed trails, cosmic rays, edge behaviour;
- the field: foreground stars, background galaxies and neighbours, and whether the scene looks \
like a real patch of sky.

Commit to one image even when the evidence is weak. Report the single most specific visual tell \
that drove your choice, naming where in the image it is and what the feature is (for example \
"Image 3, outer disc: arms are perfectly smooth logarithmic spirals with no knots"). Give your \
confidence from 0 to 1 that your pick is the synthetic image, calibrated so that 1/n (for n \
images) means you are guessing. Use notes for any secondary observations.

Respond only with JSON matching the required schema: pick (the image number), tell, confidence, \
notes."""

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "pick": {"type": "integer"},
        "tell": {"type": "string"},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["pick", "tell", "confidence", "notes"],
    "additionalProperties": False,
}


def user_content(trial: Trial, images: dict[str, bytes]) -> list[dict]:
    content: list[dict] = []
    for n, image_id in enumerate(trial.image_ids, start=1):
        content.append({"type": "text", "text": f"Image {n}"})
        content.append(
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": base64.standard_b64encode(images[image_id]).decode("ascii"),
                },
            }
        )
    k = len(trial.image_ids)
    content.append(
        {
            "type": "text",
            "text": f"Exactly one of these {k} images is synthetic. Which image is it (1 to {k})?",
        }
    )
    return content


def request_params(
    trial: Trial, images: dict[str, bytes], model: str, spec: ModelSpec, max_tokens: int
) -> dict:
    """Messages API params shared by sync, batch and count_tokens. No temperature, no prefill,
    no thinking budget: thinking is adaptive on every 5.5 model and effort is the control."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": user_content(trial, images)}],
        "output_config": {
            "effort": spec.effort,
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    }


# --------------------------------------------------------------------------- responses


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def usage_dict(usage: Any) -> dict[str, int]:
    return {
        key: int(_get(usage, key) or 0)
        for key in (
            "input_tokens",
            "output_tokens",
            "cache_creation_input_tokens",
            "cache_read_input_tokens",
        )
    }


def cost_usd(usage: dict[str, int], spec: ModelSpec, *, batch: bool) -> float:
    rate_in = spec.usd_per_mtok_in / 1e6
    total = (
        usage["input_tokens"] * rate_in
        + usage["cache_creation_input_tokens"] * rate_in * CACHE_WRITE_MULTIPLIER
        + usage["cache_read_input_tokens"] * rate_in * spec.cache_read_multiplier
        + usage["output_tokens"] * spec.usd_per_mtok_out / 1e6
    )
    return total * (0.5 if batch else 1.0)


def parse_response(message: Any, k: int) -> dict:
    """Outcome first, content second: a refusal or truncation has no verdict to read."""
    stop = _get(message, "stop_reason")
    record: dict[str, Any] = {"stop_reason": stop, "served_by": _get(message, "model")}
    iterations = _get(_get(message, "usage"), "iterations") or []
    record["fallback_ran"] = any(_get(it, "type") == "fallback_message" for it in iterations)
    if stop == "refusal":
        details = _get(message, "stop_details")
        record.update(
            outcome="refusal",
            refusal_category=_get(details, "category"),
            refusal_explanation=_get(details, "explanation"),
        )
        return record
    if stop == "max_tokens":
        record["outcome"] = "truncated"
        return record
    text = next(
        (_get(b, "text") for b in _get(message, "content") or [] if _get(b, "type") == "text"), None
    )
    try:
        verdict = json.loads(text or "")
        pick, confidence = verdict["pick"], float(verdict["confidence"])
        tell, notes = str(verdict["tell"]), str(verdict["notes"])
    except (ValueError, KeyError, TypeError):
        record.update(outcome="invalid", raw_text=text)
        return record
    if not (isinstance(pick, int) and 1 <= pick <= k and 0.0 <= confidence <= 1.0):
        record.update(outcome="invalid", raw_text=text)
        return record
    record.update(outcome="ok", pick=pick, tell=tell, confidence=confidence, notes=notes)
    return record


# --------------------------------------------------------------------------- scoring


def wilson_ci(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def position_chi_square(counts: Sequence[int]) -> dict:
    """Pearson chi-square of control picks against a uniform position distribution."""
    from scipy.stats import chi2

    n, k = sum(counts), len(counts)
    if n == 0:
        return {"n": 0, "chi2": None, "p": None, "low_n": True}
    expected = n / k
    stat = sum((c - expected) ** 2 / expected for c in counts)
    return {"n": n, "chi2": stat, "p": float(chi2.sf(stat, k - 1)), "low_n": expected < 5}


_STOPWORDS = frozenset(
    "a an the and or of in on at to is are was with no not its it this that than from for by as "
    "be has have very too image images more less into which only".split()
)


def top_tells(tells: Sequence[str], n: int = 5) -> dict:
    exact = Counter(re.sub(r"\s+", " ", t.strip().lower()) for t in tells if t.strip())
    words = Counter(
        w for t in tells for w in re.findall(r"[a-z][a-z\-]+", t.lower()) if w not in _STOPWORDS
    )
    return {"texts": exact.most_common(n), "terms": words.most_common(2 * n)}


def score(records: Sequence[dict], k: int) -> dict:
    """Per (model, cell): detection vs chance, fooled rate, control position bias, top tells."""
    from scipy.stats import binomtest

    out: dict[str, dict] = {}
    groups: dict[tuple[str, str], list[dict]] = {}
    for r in records:
        groups.setdefault((r["model"], r["cell_id"]), []).append(r)
    for (model, cell_id), rows in sorted(groups.items()):
        outcomes = Counter(r["outcome"] for r in rows)
        ok = [r for r in rows if r["outcome"] == "ok"]
        test = [r for r in ok if r["kind"] == "render"]
        hits = sum(r["pick"] == r["render_position"] for r in test)
        controls = [r for r in ok if r["kind"] == "control"]
        counts = [sum(r["pick"] == p for r in controls) for p in range(1, k + 1)]
        detection = hits / len(test) if test else None
        out[f"{model}|{cell_id}"] = {
            "model": model,
            "cell_id": cell_id,
            "outcomes": dict(outcomes),  # refused/invalid/truncated stay out of every rate
            "render_trials": len(test),
            "hits": hits,
            "chance": 1 / k,
            "detection_rate": detection,
            "detection_wilson95": wilson_ci(hits, len(test)),
            "fooled_rate": None if detection is None else 1 - detection,
            "p_above_chance": binomtest(hits, len(test), 1 / k, alternative="greater").pvalue
            if test
            else None,
            "mean_confidence_render": float(np.mean([r["confidence"] for r in test]))
            if test
            else None,
            "control_trials": len(controls),
            "control_pick_counts": counts,
            "control_position_chi2": position_chi_square(counts),
            "mean_confidence_control": float(np.mean([r["confidence"] for r in controls]))
            if controls
            else None,
            "top_tells_correct": top_tells(
                [r["tell"] for r in test if r["pick"] == r["render_position"]]
            ),
            "top_tells_all": top_tells([r["tell"] for r in ok]),
            "cost_usd": sum(r.get("cost_usd", 0.0) for r in rows),
        }
    return out


def summary_line(s: dict) -> str:
    lo, hi = s["detection_wilson95"]
    det = (
        "n/a" if s["detection_rate"] is None else f"{s['detection_rate']:.2f} [{lo:.2f}, {hi:.2f}]"
    )
    fooled = "n/a" if s["fooled_rate"] is None else f"{s['fooled_rate']:.2f}"
    chi = s["control_position_chi2"]
    chi_text = (
        "n/a"
        if chi["chi2"] is None
        else f"chi2 {chi['chi2']:.2f} p {chi['p']:.2f}" + (" LOW-N" if chi["low_n"] else "")
    )
    bad = {k: v for k, v in s["outcomes"].items() if k != "ok"}
    return (
        f"{s['model']:<18} {s['cell_id']:<26} detect {det} vs chance {s['chance']:.2f} "
        f"(n={s['render_trials']}) fooled {fooled} | controls {s['control_pick_counts']} {chi_text}"
        + (f" | excluded {bad}" if bad else "")
        + f" | ${s['cost_usd']:.3f}"
    )


# --------------------------------------------------------------------------- matrix


def resolve_cells(
    cfg: JudgeConfig, wanted: Sequence[str] | None, log: Callable[[str], None] = print
) -> list[CellPool]:
    """Load every runnable cell. A cell missing renders or references is skipped with a reason;
    a cell explicitly asked for by --cells must run or the run fails."""
    manifest = json.loads(MANIFEST_PATH.read_text())
    holdout = holdout_ids(manifest)
    declared = {c.cell_id: c for c in cfg.cells}
    if wanted and (unknown := set(wanted) - set(declared)):
        raise KeyError(f"Cells {sorted(unknown)} are not declared in the config")
    axes = cfg.axes
    undeclared = sum(
        "-".join(p) not in declared
        for p in itertools.product(axes.scales, axes.morphologies, axes.scenes, axes.instruments)
    )
    log(
        f"Matrix: {len(declared)} declared cells, {undeclared} undeclared (no render, no reference)"
    )
    pools = []
    for cell_id, cell in declared.items():
        if wanted and cell_id not in wanted:
            continue
        survey_id = cfg.instruments[cell.instrument].survey_id
        prof = SURVEY_PROFILES[survey_id]
        reasons = []
        if cell.render is None:
            reasons.append("no render source declared")
        elif not (BENCH_DIR / cell.render.spec).is_file():
            reasons.append(f"render spec {cell.render.spec} not on disk")
        if cell.reference is None:
            reasons.append("no reference source declared")
        elif cell.reference.folder and not (REFERENCES_DIR / cell_id).is_dir():
            reasons.append(
                f"no reference folder {REFERENCES_DIR.relative_to(REPO_ROOT)}/{cell_id}/"
            )
        reason = "; ".join(reasons)
        if reason or cell.render is None or cell.reference is None:
            if wanted:
                raise ValueError(f"Cell {cell_id} was requested but cannot run: {reason}")
            log(f"  skip {cell_id}: {reason}")
            continue
        if cell.reference.folder:
            reals = load_folder_references(
                REFERENCES_DIR / cell_id, len(prof.band_ids), prof.cutout_px
            )
        else:
            reals = load_bench_references(cell.reference, survey_id)
        reals, padded = drop_padded(reals)
        if padded:
            log(f"  {cell_id}: dropped {len(padded)} frame-edge reals with zero padding {padded}")
        reals, glitched = drop_glitched(reals)
        if glitched:
            log(f"  {cell_id}: dropped {len(glitched)} reals with single-band glitches {glitched}")
        renders = forward_renders(cell.render, survey_id, holdout, cfg.seed)
        log(f"  run  {cell_id}: {len(reals)} reals, {len(renders)} renders ({survey_id})")
        pools.append(
            CellPool(cell, survey_id, reals, renders, cfg.instruments[cell.instrument].gz2_stretch)
        )
    return pools


def build_images(pools: Sequence[CellPool]) -> tuple[dict[str, bytes], dict[str, str]]:
    """PNG bytes per image id, and the opaque review filename stem for each."""
    images, names = {}, {}
    for pool in pools:
        for image_id, chw in itertools.chain(pool.reals.items(), pool.renders.items()):
            png = present(chw, pool.survey_id, pool.gz2)
            images[image_id] = png
            names[image_id] = hashlib.sha256(png).hexdigest()[:16]
        sizes = {_png_size(images[i]) for i in itertools.chain(pool.reals, pool.renders)}
        if len(sizes) != 1:
            raise AssertionError(f"{pool.cell.cell_id}: reals and renders differ in size {sizes}")
    return images, names


# --------------------------------------------------------------------------- clients


def make_client() -> Any:
    import anthropic  # pyright: ignore[reportMissingImports]  # the `realism` extra; imported here so tests run without it

    return anthropic.Anthropic()


def estimate_cost(
    client: Any,
    trials: Sequence[Trial],
    images: dict[str, bytes],
    cfg: JudgeConfig,
    models: Sequence[str],
    max_tokens: int,
    *,
    batch: bool,
) -> dict[str, dict]:
    """count_tokens on one representative render trial, times the trial count, per model."""
    probe = next((t for t in trials if t.kind == "render"), trials[0])
    out = {}
    for model in models:
        spec = cfg.models[model]
        params = request_params(probe, images, model, spec, max_tokens)
        counted = client.messages.count_tokens(
            model=model,
            system=params["system"],
            messages=params["messages"],
            output_config=params["output_config"],
        )
        n_in = int(_get(counted, "input_tokens"))
        scale = 0.5 if batch else 1.0
        per_in = n_in * spec.usd_per_mtok_in / 1e6
        expected = (
            len(trials)
            * scale
            * (per_in + cfg.est_output_tokens_per_trial * spec.usd_per_mtok_out / 1e6)
        )
        worst = len(trials) * scale * (per_in + max_tokens * spec.usd_per_mtok_out / 1e6)
        out[model] = {
            "input_tokens_per_trial": n_in,
            "trials": len(trials),
            "expected_usd": expected,
            "worst_usd": worst,
        }
    return out


def cost_gate(
    estimates: dict[str, dict], gate_usd: float, yes: bool, max_cost: float | None, *, batch: bool
) -> None:
    expected = sum(e["expected_usd"] for e in estimates.values())
    worst = sum(e["worst_usd"] for e in estimates.values())
    for model, e in estimates.items():
        print(
            f"  {model}: {e['trials']} trials x {e['input_tokens_per_trial']} input tokens, "
            f"expected ${e['expected_usd']:.3f}, worst ${e['worst_usd']:.3f}"
        )
    print(
        f"Estimated cost {'(batch, halved) ' if batch else ''}${expected:.3f} "
        f"(worst case at max_tokens ${worst:.3f})"
    )
    if expected > gate_usd and not yes:
        raise SystemExit(
            f"Estimated ${expected:.2f} exceeds the ${gate_usd:.2f} gate; rerun with --yes"
        )
    if max_cost is not None and expected > max_cost:
        raise SystemExit(f"Estimated ${expected:.2f} exceeds --max-cost ${max_cost:.2f}")
    if batch and max_cost is not None and worst > max_cost:
        # A submitted batch cannot be stopped part-way on spend, so its worst case must fit.
        raise SystemExit(f"Batch worst case ${worst:.2f} exceeds --max-cost ${max_cost:.2f}")


@dataclass
class Budget:
    cap: float | None
    spent: float = 0.0
    in_flight: float = 0.0
    stopped: int = field(default=0)


def run_sync(
    client: Any,
    trials: Sequence[Trial],
    images: dict[str, bytes],
    cfg: JudgeConfig,
    model: str,
    max_tokens: int,
    budget: Budget,
    concurrency: int,
) -> list[dict]:
    """Bounded-concurrency calls. A trial is submitted only if spend so far plus every in-flight
    worst case plus its own worst case stays under the cap."""
    import threading

    spec = cfg.models[model]
    lock = threading.Lock()
    k = len(trials[0].image_ids)

    def one(trial: Trial) -> dict:
        params = request_params(trial, images, model, spec, max_tokens)
        worst = (
            cost_usd(
                {
                    "input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": max_tokens,
                },
                spec,
                batch=False,
            )
            + 0.01
        )
        with lock:
            if budget.cap is not None and budget.spent + budget.in_flight + worst > budget.cap:
                budget.stopped += 1
                return {"outcome": "not_sent_budget"}
            budget.in_flight += worst
        try:
            if spec.server_fallback:
                message = client.beta.messages.create(
                    betas=[FALLBACK_BETA], fallbacks="default", **params
                )
            else:
                message = client.messages.create(**params)
            record = parse_response(message, k)
            usage = usage_dict(_get(message, "usage"))
            spent = cost_usd(usage, spec, batch=False)
            record.update(usage=usage, cost_usd=spent)
        except Exception as exc:  # recorded per trial; the run summary counts them
            spent = 0.0
            record = {"outcome": "api_error", "error": f"{type(exc).__name__}: {exc}"[:500]}
        with lock:
            budget.in_flight -= worst
            budget.spent += spent
        return record

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, trials))
    return [_trial_record(t, model, r) for t, r in zip(trials, results, strict=True)]


def _custom_id(model: str, trial: Trial) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"{model.removeprefix('claude-')}-{trial.trial_id}")[:64]


def run_batch(
    client: Any,
    trials: Sequence[Trial],
    images: dict[str, bytes],
    cfg: JudgeConfig,
    model: str,
    max_tokens: int,
    poll_s: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Message Batches API at half price. Fallbacks are rejected there, so refusals are recorded."""
    spec = cfg.models[model]
    by_id = {_custom_id(model, t): t for t in trials}
    if len(by_id) != len(trials):
        raise ValueError("custom_id collision")
    batch = client.messages.batches.create(
        requests=[
            {"custom_id": cid, "params": request_params(t, images, model, spec, max_tokens)}
            for cid, t in by_id.items()
        ]
    )
    print(f"  batch {_get(batch, 'id')} submitted for {model} ({len(trials)} requests)")
    while _get(batch, "processing_status") != "ended":
        sleep(poll_s)
        batch = client.messages.batches.retrieve(_get(batch, "id"))
    k = len(trials[0].image_ids)
    results: dict[str, dict] = {}
    for item in client.messages.batches.results(_get(batch, "id")):
        result = _get(item, "result")
        kind = _get(result, "type")
        if kind == "succeeded":
            message = _get(result, "message")
            record = parse_response(message, k)
            record["usage"] = usage_dict(_get(message, "usage"))
            record["cost_usd"] = cost_usd(record["usage"], spec, batch=True)
        else:
            record = {"outcome": f"batch_{kind}", "error": str(_get(result, "error"))[:500]}
        results[_get(item, "custom_id")] = record
    return [
        _trial_record(t, model, results.get(cid, {"outcome": "batch_missing"}))
        for cid, t in by_id.items()
    ]


def _trial_record(trial: Trial, model: str, response: dict) -> dict:
    return {**asdict(trial), "image_ids": list(trial.image_ids), "model": model, **response}


# --------------------------------------------------------------------------- CLI


def run(args: argparse.Namespace, client_factory: Callable[[], Any] = make_client) -> Path:
    cfg = load_config(args.config)
    models = args.model or [cfg.default_model]
    if unknown := [m for m in models if m not in cfg.models]:
        raise SystemExit(f"Models {unknown} are not configured; choose from {sorted(cfg.models)}")
    if args.effort:
        cfg = cfg.model_copy(
            update={
                "models": {
                    m: s.model_copy(update={"effort": args.effort}) for m, s in cfg.models.items()
                }
            }
        )
    max_tokens = args.max_tokens or cfg.max_tokens
    n_trials = args.trials or cfg.trials_per_cell
    fraction = cfg.control_fraction if args.control_fraction is None else args.control_fraction
    pools = resolve_cells(cfg, args.cells)
    if not pools:
        raise SystemExit("No runnable cell: every declared cell lacks renders or references")
    trials = [
        t
        for pool in pools
        for t in plan_trials(
            pool, n_trials=n_trials, k=cfg.k, control_fraction=fraction, seed=cfg.seed
        )
    ]
    images, names = build_images(pools)
    batch = args.mode == "batch"
    client = client_factory()
    estimates = estimate_cost(client, trials, images, cfg, models, max_tokens, batch=batch)
    cost_gate(estimates, cfg.cost_gate_usd, args.yes, args.max_cost, batch=batch)

    run_dir = (args.out or RUNS_DIR) / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    (run_dir / "images").mkdir(parents=True)
    for image_id, png in images.items():
        (run_dir / "images" / f"{names[image_id]}.png").write_bytes(png)
    (run_dir / "plan.json").write_text(
        json.dumps(
            {
                "config": cfg.model_dump(),
                "models": models,
                "mode": args.mode,
                "max_tokens": max_tokens,
                "control_fraction": fraction,
                "estimates": estimates,
                "image_files": names,
                "trials": [asdict(t) for t in trials],
                "real_reuse": {
                    p.cell.cell_id: Counter(
                        i
                        for t in trials
                        if t.cell_id == p.cell.cell_id
                        for i in t.image_ids
                        if i in p.reals
                    ).most_common(1)
                    for p in pools
                },
            },
            indent=1,
            default=str,
        )
    )

    budget = Budget(cap=args.max_cost)
    records: list[dict] = []
    with (run_dir / "trials.jsonl").open("w") as fh:
        for model in models:
            if batch:
                got = run_batch(client, trials, images, cfg, model, max_tokens)
                budget.spent += sum(r.get("cost_usd", 0.0) for r in got)
            else:
                got = run_sync(
                    client,
                    trials,
                    images,
                    cfg,
                    model,
                    max_tokens,
                    budget,
                    args.concurrency or cfg.concurrency,
                )
            for r in got:
                fh.write(json.dumps(r, default=str) + "\n")
            records += got
    summary = score(records, cfg.k)
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "spent_usd": budget.spent,
                "not_sent_for_budget": budget.stopped,
                "cells": summary,
            },
            indent=1,
            default=str,
        )
    )
    print(
        f"\nRun {run_dir.relative_to(REPO_ROOT) if run_dir.is_relative_to(REPO_ROOT) else run_dir}"
    )
    for s in summary.values():
        print(summary_line(s))
    print(
        f"Spent ${budget.spent:.3f}"
        + (f"; {budget.stopped} trials not sent (budget)" if budget.stopped else "")
    )
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("cells", help="resolve the matrix and report which cells can run")
    p = sub.add_parser("run", help="run trials against the Claude API")
    p.add_argument("--mode", choices=("sync", "batch"), default="sync")
    p.add_argument(
        "--model", nargs="+", help="one or more configured models, run on identical trials"
    )
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"))
    p.add_argument("--cells", nargs="+")
    p.add_argument("--trials", type=int, help="trials per cell, controls included")
    p.add_argument("--control-fraction", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--concurrency", type=int)
    p.add_argument("--max-cost", type=float, help="hard spend cap in USD across all models")
    p.add_argument("--yes", action="store_true", help="accept an estimate above the cost gate")
    p.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "cells":
        resolve_cells(load_config(args.config), None)
    else:
        run(args)


if __name__ == "__main__":
    main()
