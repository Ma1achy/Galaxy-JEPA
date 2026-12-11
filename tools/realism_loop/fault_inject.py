#!/usr/bin/env python3
"""Planted-fault calibration set for the blind visual judge.

A visual judge is only interpretable once its sensitivity is known: which faults, at which
severity, does it catch? This module plants known, graded faults into survey-matched linear
cutouts (SDSS g, r, i in nanomaggies per pixel, 0.396"/px, 256^2: the format the judge and
``forward_model.survey_cutout_to_rgb_u8`` consume) and measures what each fault actually did.

Bases are DEV real galaxies from the bench manifest and existing Mode B renders. A fault planted
in a real galaxy gives a "render" whose only tell is the fault, which is the cleanest
sensitivity test; the unmodified base is the real-vs-real control.

Every fault routes through one decomposition of the base (``decompose``): per-band sky and
sigma, an all-sources mask, a feathered central-object weight, and an S/N-adaptive source model
``M`` (raw flux where the source is bright, a 1.5 px Gaussian smooth where it is faint). Faults
act on ``M``, never on the sky noise, so the noise realisation outside the sources is the
base's own. Where an operator replaces ``M`` (rather than adding a linear delta), the noise
that ``M`` carried in bright pixels is removed with it and refilled with seeded white noise at
the measured sigma, so no noiseless annulus is left behind.

Approximations, declared rather than hidden:

- ``psf_sharp`` cannot be a true deconvolution. It adds ``a (S(xs) - xs)``, where ``xs`` is the
  source model pre-smoothed by 1 px, faded in by S/N, and ``S`` a gain-capped Gaussian ratio
  filter towards 0.4"; ``a`` is bisected so a probe star hits the target FWHM. Past a = 1.5 every
  star rings, so a rung the probe cannot reach by then is not planted. In practice only the
  1.1" rung (and 0.8" on bases whose own PSF is already near 1") is reachable; bases with a
  saturated neighbour are skipped because the sharpened star rings at any amplitude.
- The base PSF is treated as Gaussian with the registry FWHM per band (rescaled to the
  field-star FWHM where stars are found). The real SDSS PSF has wings; only the core is changed.
- ``noise_clean`` and ``noise_texture`` act fully on sky-dominated pixels and fade out inside
  bright source pixels, whose noise is source-dominated and left alone.
- ``dust_removed`` fills colour-gated (locally redder) negative high-frequency residuals of the
  central model. It cannot tell a dust lane from a red inter-arm gap, its fill was not visible
  on DEV pilots, so it is tagged ``approximate``, only planted where the gate finds a lane-like
  signal, and left out of the default build (``--faults ... dust_removed`` opts in).
- Injected stars are noiseless Moffat (beta = 3) profiles; their shot noise is below the sky
  noise at the injected magnitude.

Determinism: each realisation draws from an RNG keyed on ``(seed, base id, fault)``, never on a
shared stream, so ``--n-bases`` does not change other bases' realisations, and severity changes
only the amplitude of one fixed realisation (which is what makes severity monotone).

    python -m tools.realism_loop.fault_inject build --n-bases 40 \\
        --out datasets/splat_realism_bench/calibration_faults/v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    label,
    map_coordinates,
)
from scipy.optimize import least_squares
from scipy.signal import fftconvolve

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from realism_loop.forward_model import load_band_specs  # noqa: E402

BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
DEFAULT_RENDER_DIR = (
    BENCH_DIR / "iteration16_takeover" / "gz2_grand_design_2arm" / "synthetic_mode_b_radius"
)
DEFAULT_OUT = BENCH_DIR / "calibration_faults" / "v1"

SET_VERSION = "fault_calibration_v1"
SURVEY_ID = "sdss_dr17"
BAND_IDS = ("sdss.g", "sdss.r", "sdss.i")
PIXEL_SCALE = 0.396
STAMP_PX = 256
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
SEVERITIES = ("mild", "moderate", "gross")
# Galaxy categories only: bright_stars bases have a star as the central object.
REAL_CATEGORIES = (
    "barred",
    "edge_on",
    "ellipticals",
    "flocculent",
    "irregulars",
    "lenses",
    "mergers",
    "ringed",
    "shells_streams",
    "spirals",
)


# Severity ladders. Physical units are named in the key so the manifest is self-describing.
def _ladder(key: str, values: tuple[float, float, float]) -> dict[str, dict[str, float]]:
    return {s: {key: v} for s, v in zip(SEVERITIES, values, strict=True)}


FAULT_LADDERS: dict[str, dict[str, dict[str, float]]] = {
    "colour_bluer": _ladder("delta_g_minus_r_mag", (-0.05, -0.15, -0.30)),
    "colour_redder": _ladder("delta_g_minus_r_mag", (0.05, 0.15, 0.30)),
    "compactness": _ladder("r50_ratio", (0.85, 0.70, 0.50)),
    "psf_sharp": _ladder("target_fwhm_arcsec", (1.1, 0.8, 0.5)),
    "psf_soft": _ladder("target_fwhm_arcsec", (1.7, 2.2, 3.0)),
    "noise_clean": _ladder("sky_sigma_fraction", (0.70, 0.40, 0.10)),
    "noise_texture": _ladder("correlation_length_px", (1.0, 2.0, 4.0)),
    "dust_removed": _ladder("lane_fill_fraction", (0.33, 0.67, 1.0)),
    "splat_blobs": _ladder("fractional_amplitude", (0.02, 0.05, 0.10)),
    # n_removed = max(1, ceil(f n)) of the n detected stars, faintest first; a rung that would
    # repeat the previous rung's count is not planted.
    "stars_missing": _ladder("fraction_removed", (0.0, 0.5, 1.0)),
    # Gaussian-fit FWHM of the injected star as a fraction of the base field-star FWHM.
    "star_oversharp": _ladder("fwhm_fraction_of_base", (0.75, 0.55, 0.35)),
}
FAULT_TYPES = tuple(FAULT_LADDERS)
# dust_removed is opt-in: on DEV pilots its colour gate found a lane in few bases, the fill was
# not visible at any severity, and on renders it filled red inter-arm gaps rather than lanes.
DEFAULT_FAULTS = tuple(f for f in FAULT_TYPES if f != "dust_removed")

# Off-target tolerances: a fault that moves a property it does not target by more than this
# is flagged in the manifest (``off_target_violations``), not silently kept.
TOL_COLOUR_MAG = 0.02
TOL_R50_FRAC = 0.05
TOL_SKY_SIGMA_FRAC = 0.05
TOL_FLUX_FRAC = 0.02

# Which properties each fault is allowed to move.
_TARGETS: dict[str, set[str]] = {
    "clean": set(),
    "colour_bluer": {"g_minus_r", "flux_g"},
    "colour_redder": {"g_minus_r", "flux_g"},
    "compactness": {"r50_px"},
    "psf_sharp": {"r50_px", "star_fwhm_arcsec"},
    "psf_soft": {"r50_px", "star_fwhm_arcsec"},
    "noise_clean": {"sky_sigma", "lag1_r"},
    "noise_texture": {"lag1_r"},
    "dust_removed": {"g_minus_r", "r_minus_i", "flux_g", "flux_r", "flux_i", "r50_px"},
    "splat_blobs": set(),
    "stars_missing": {"star_fwhm_arcsec"},
    "star_oversharp": set(),
    "star_injected": set(),
}

INJECTED_STAR_R_MAG = 18.5
INJECTED_STAR_COLOURS = (0.6, 0.2)  # g-r, r-i of a typical field star
MOFFAT_BETA = 3.0
SHARPEN_GAIN_CAP = 30.0
# Pre-smoothing of the source model before sharpening, so pixel noise is not what gets boosted.
SHARPEN_PRESMOOTH_PX = 1.0
SHARPEN_FLOOR_FWHM_ARCSEC = 0.4
SHARPEN_MAX_AMPLITUDE = 1.5
# Neighbour peaks above this (nMgy/px) are treated as saturated stars.
SATURATION_NMGY = 100.0
# FWHM fits use a 21 x 21 stamp so a 3" (7.6 px) PSF keeps its wings inside the fit.
FIT_HALF = 10
# Noise faults act on the high-pass residual only: below this scale the "noise" field also
# holds undetected faint light and sky gradients, which a noise fault must not touch.
NOISE_HIGHPASS_SIGMA_PX = 4.0


class HoldoutRefusedError(RuntimeError):
    """A HOLDOUT galaxy was requested as a base. Routine loop tools never see HOLDOUT."""


class FaultNotApplicableError(RuntimeError):
    """The base lacks what the fault needs (no field stars, no lane signal, no clean spot)."""


# ---------------------------------------------------------------------------------------------
# Bases
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Base:
    base_id: str
    kind: str  # "real" | "render"
    chw: np.ndarray
    meta: dict[str, Any]


def load_dev_entries(
    manifest_path: Path = MANIFEST_PATH,
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Return DEV entries and the set of HOLDOUT identifiers.

    HOLDOUT rows are partitioned off on their ``split`` field before anything else is read;
    only their uid/object_id are kept, and only so that a HOLDOUT request can be refused.
    """
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    dev: list[dict[str, Any]] = []
    holdout: set[str] = set()
    for entry in raw["entries"]:
        split = entry["split"]
        if split == "DEV":
            dev.append(entry)
        elif split == "HOLDOUT":
            holdout.update(str(entry[k]) for k in ("uid", "object_id") if entry.get(k) is not None)
        else:
            raise ValueError(f"Unknown split {split!r} in {manifest_path}")
    # judge.holdout_ids also covers dr7/specobj aliases and paired objects.
    from realism_loop.judge import holdout_ids

    holdout.update(str(i) for i in holdout_ids(Path(manifest_path)))
    return dev, frozenset(holdout)


def refuse_holdout(identifiers: Iterable[str], holdout_ids: frozenset[str]) -> None:
    hits = sorted(i for i in identifiers if str(i) in holdout_ids)
    if hits:
        raise HoldoutRefusedError(f"Refusing HOLDOUT galaxies as fault bases: {hits}")


def _validate_chw(arr: np.ndarray, source: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    if out.shape != (3, STAMP_PX, STAMP_PX):
        raise ValueError(f"{source}: expected (3, {STAMP_PX}, {STAMP_PX}) g,r,i, got {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{source}: non-finite pixels")
    return out


def select_real_bases(
    dev_entries: Sequence[dict[str, Any]],
    n_bases: int,
    seed: int,
    holdout_ids: frozenset[str],
    base_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """SDSS DEV galaxy bases in seeded, category-stratified round-robin order.

    Returns every eligible candidate in that order (``build`` takes the first ``n_bases`` that
    decompose cleanly), or exactly ``base_ids`` when given.
    """
    if base_ids:
        refuse_holdout(base_ids, holdout_ids)
        by_id = {e["uid"]: e for e in dev_entries} | {e["object_id"]: e for e in dev_entries}
        missing = [b for b in base_ids if b not in by_id]
        if missing:
            raise KeyError(f"Base ids not found among DEV entries: {missing}")
        return [by_id[b] for b in base_ids]
    pool: dict[str, list[dict[str, Any]]] = {c: [] for c in REAL_CATEGORIES}
    for e in dev_entries:
        if e["survey"] == SURVEY_ID and e["category"] in pool:
            pool[e["category"]].append(e)
    rng = np.random.default_rng(_derive_seed(seed, "real_base_selection"))
    for cat in REAL_CATEGORIES:
        pool[cat].sort(key=lambda e: e["uid"])
        rng.shuffle(pool[cat])
    chosen: list[dict[str, Any]] = []
    while any(pool.values()):
        for cat in REAL_CATEGORIES:
            if pool[cat]:
                chosen.append(pool[cat].pop())
    if len(chosen) < n_bases:
        raise ValueError(f"Only {len(chosen)} SDSS DEV galaxy bases available, asked for {n_bases}")
    return chosen


def load_real_base(entry: dict[str, Any], bench_dir: Path = BENCH_DIR) -> Base:
    if entry.get("split") != "DEV":
        raise HoldoutRefusedError(f"{entry.get('uid')}: split {entry.get('split')!r} is not DEV")
    if entry["survey"] != SURVEY_ID or abs(float(entry["pixel_scale_arcsec"]) - PIXEL_SCALE) > 1e-6:
        raise ValueError(f'{entry["uid"]}: not an SDSS 0.396"/px cutout')
    path = bench_dir / entry["npy_path"]
    chw = _validate_chw(np.load(path), str(path))
    meta = {
        k: entry[k] for k in ("uid", "object_id", "category", "petroRad_r", "modelMag_r", "specz")
    }
    meta["path"] = str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)
    return Base(base_id=f"real:{entry['uid']}", kind="real", chw=chw, meta=meta)


def load_render_bases(render_dirs: Sequence[Path], holdout_ids: frozenset[str]) -> list[Base]:
    """Load survey-matched Mode B renders (FITS or .npy, (3, 256, 256) g,r,i nMgy/px)."""
    bases: list[Base] = []
    for d in render_dirs:
        d = Path(d)
        files = sorted([*d.glob("*.fits"), *d.glob("*.npy")])
        if not files:
            raise FileNotFoundError(f"Render directory {d} holds no .fits or .npy renders")
        refuse_holdout([f.stem for f in files], holdout_ids)
        from realism_loop.judge import read_mode_b_fits

        named = read_mode_b_fits(d) if any(f.suffix == ".fits" for f in files) else []
        named += [(f.stem, np.load(f)) for f in files if f.suffix == ".npy"]
        for stem, arr in named:
            chw = _validate_chw(arr, f"{d}/{stem}")
            rel = str(d.relative_to(REPO_ROOT)) if d.is_relative_to(REPO_ROOT) else str(d)
            bases.append(
                Base(
                    base_id=f"render:{d.name}/{stem}",
                    kind="render",
                    chw=chw,
                    meta={"dir": rel, "stem": stem},
                )
            )
    return bases


# ---------------------------------------------------------------------------------------------
# Decomposition and measurement
# ---------------------------------------------------------------------------------------------


def _derive_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little")


def registry_psf_fwhm_arcsec() -> np.ndarray:
    specs = load_band_specs()
    return np.array(
        [float(specs[b]["typical_psf_fwhm_arcsec"]) for b in BAND_IDS], dtype=np.float64
    )


def _label(mask: np.ndarray) -> tuple[np.ndarray, int]:
    labels, n = cast(tuple[np.ndarray, int], label(mask))
    return np.asarray(labels), int(n)


def _dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    return np.asarray(binary_dilation(mask, iterations=iterations), dtype=bool)


def _mad_sigma(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


@dataclass
class Decomposition:
    sky: np.ndarray  # (3,)
    sigma: np.ndarray  # (3,) white-noise sky sigma
    background: np.ndarray  # (H, W) bool: pixels clear of every detected source
    all_weight: np.ndarray  # (H, W) feathered all-sources weight in [0, 1]
    central_mask: np.ndarray  # (H, W) bool: dilated central object
    central_weight: np.ndarray  # (H, W) feathered central weight in [0, 1]
    others_mask: np.ndarray  # (H, W) bool: other sources, zeroed in aperture photometry
    alpha: np.ndarray  # (3, H, W) raw-vs-smooth blend: 1 where the source is bright
    model: np.ndarray  # (3, H, W) sky-subtracted S/N-adaptive source model, all sources
    centroid: tuple[float, float]
    aperture_px: float
    psf_fwhm_arcsec: np.ndarray  # (3,) assumed base PSF FWHM per band
    psf_source: str
    truncated: bool = False
    pedestal: np.ndarray | float = 0.0  # (3, H, W) light the central object sits on
    central_threshold_sigma: float = 2.0
    stars: list[dict[str, Any]] = field(default_factory=list)
    labels: np.ndarray | None = None

    @property
    def central_model(self) -> np.ndarray:
        return (self.model - self.pedestal) * self.central_weight[None]

    def noise_fraction_in_model(self, weight: np.ndarray) -> np.ndarray:
        """Fraction of the pixel noise carried by ``weight * model`` (raw flux where alpha = 1)."""
        return np.clip(weight[None] * self.alpha, 0.0, 1.0)


def decompose(chw: np.ndarray) -> Decomposition:
    arr = np.asarray(chw, dtype=np.float64)
    _, h, w = arr.shape
    zero_frac = float(np.mean(np.any(arr == 0.0, axis=0)))
    if zero_frac > 0.005:
        raise ValueError(
            f"{zero_frac:.1%} of pixels are exactly zero (off-frame fill); noise unmeasurable"
        )
    k = 20
    corners = np.concatenate(
        [arr[:, :k, :k], arr[:, :k, -k:], arr[:, -k:, :k], arr[:, -k:, -k:]], axis=2
    ).reshape(3, -1)
    sky0 = np.median(corners, axis=1)
    sig0 = np.array([max(_mad_sigma(c), 1e-9) for c in corners])

    # Detection on the summed S/N image, smoothed at roughly the PSF scale.
    snr = np.sum((arr - sky0[:, None, None]) / sig0[:, None, None], axis=0) / math.sqrt(3.0)
    snr_s = gaussian_filter(snr, 1.5)
    sig_s = max(_mad_sigma(np.concatenate([snr_s[:k, :k], snr_s[-k:, -k:]], axis=None)), 1e-9)
    det = snr_s > 2.0 * sig_s
    lab, n = _label(det)
    if n:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        det = np.isin(lab, np.nonzero(sizes >= 6)[0])
    all_mask = _dilate(det, 4)
    background = np.logical_not(_dilate(det, 8))
    if background.sum() < 2000:
        raise ValueError("Too little clean sky to measure the noise (source mask covers the stamp)")
    sky = np.array([float(np.median(arr[b][background])) for b in range(3)])
    sigma = np.array([_mad_sigma(arr[b][background]) for b in range(3)])
    if not np.all(sigma > 0):
        raise ValueError(f"Non-positive sky sigma {sigma.tolist()}")

    labels, _ = _label(all_mask)
    yy, xx = np.mgrid[0:h, 0:w]
    rr_c = np.hypot(yy - (h - 1) / 2, xx - (w - 1) / 2)
    # Deblend the central object by raising the threshold until its component (the brightest
    # one touching the central 8 px) stops bleeding into a neighbour's halo or off the stamp.
    pos_r = np.maximum(arr[1] - sky0[1], 0.0)
    central_core = None
    central_threshold = float("nan")
    for t in (2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 35.0, 60.0):
        lab_t, _ = _label(snr_s > t * sig_s)
        ids = np.unique(lab_t[(rr_c <= 8.0) & (lab_t > 0)])
        if ids.size == 0:
            break
        comp = lab_t == int(ids[int(np.argmax([pos_r[lab_t == i].sum() for i in ids]))])
        touches_edge = comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any()
        if not touches_edge and float(rr_c[comp].max()) <= 0.48 * min(h, w):
            central_core, central_threshold = comp, t
            break
    if central_core is None:
        raise ValueError("No deblendable source within 8 px of the stamp centre")
    # Grow back part of the outskirts the higher threshold cut, but not into other sources.
    grow = 4 if central_threshold <= 2.0 else 8
    central_mask = _dilate(central_core, grow) & all_mask
    others_mask = all_mask & np.logical_not(central_mask)
    all_weight = np.clip(
        np.maximum(gaussian_filter(all_mask.astype(np.float64), 2.0), all_mask), 0, 1
    )
    central_weight = np.clip(
        np.maximum(gaussian_filter(central_mask.astype(np.float64), 2.0), central_mask), 0, 1
    )
    central_weight[others_mask] = 0.0

    raw = arr - sky[:, None, None]
    smooth = np.stack([gaussian_filter(raw[b], 1.5) for b in range(3)])
    sig_smooth = sigma / (2.0 * math.sqrt(math.pi) * 1.5)
    snr_band = smooth / sig_smooth[:, None, None]
    alpha = np.clip((snr_band - 20.0) / (60.0 - 20.0), 0.0, 1.0)
    model = (alpha * raw + (1.0 - alpha) * smooth) * all_weight[None]

    pos = np.maximum(model[1], 0.0) * central_mask
    tot = float(pos.sum())
    if tot <= 0:
        raise ValueError("Central object has no positive r-band flux")
    cy, cx = float((yy * pos).sum() / tot), float((xx * pos).sum() / tot)
    rr = np.hypot(yy - cy, xx - cx)
    extent = float(rr[central_mask].max() + 2.0)
    aperture = min(extent, 0.48 * min(h, w))
    # Faults act only on central light inside the measurement aperture (feathered over its last
    # 8 px), so a radial change cannot carry light across the aperture edge. Faint outskirts of
    # a galaxy larger than the stamp aperture are left as they are.
    central_weight *= np.clip((aperture - rr) / 8.0, 0.0, 1.0)
    # Neighbours' light, masked with the photometry's 6 px margin, never enters the central model.
    central_weight[_dilate(others_mask, 6)] = 0.0

    # A galaxy sitting on a star halo or sky gradient would carry that pedestal with it under a
    # radial rescale. Interpolate the light in a ring just outside the central mask across it
    # (normalised convolution) and keep that pedestal out of the central model.
    ring = _dilate(central_mask, 6) & np.logical_not(central_mask)
    ring_vals = np.stack([gaussian_filter(arr[b] - sky[b], 2.0) for b in range(3)]) * ring[None]
    ped_sigma = max(extent / 3.0, 8.0)
    norm = gaussian_filter(ring.astype(np.float64), ped_sigma)
    pedestal = np.stack([gaussian_filter(ring_vals[b], ped_sigma) for b in range(3)])
    pedestal = np.divide(pedestal, norm[None], out=np.zeros_like(pedestal), where=norm[None] > 1e-6)

    psf = registry_psf_fwhm_arcsec()
    decomp = Decomposition(
        sky=sky,
        sigma=sigma,
        background=background,
        all_weight=all_weight,
        central_mask=central_mask,
        central_weight=central_weight,
        others_mask=others_mask,
        alpha=alpha,
        model=model,
        centroid=(cy, cx),
        aperture_px=aperture,
        truncated=extent > aperture,
        pedestal=pedestal,
        central_threshold_sigma=central_threshold,
        psf_fwhm_arcsec=psf,
        psf_source="registry",
        labels=labels,
    )
    decomp.stars = find_field_stars(arr, decomp)
    if decomp.stars:
        measured_r = float(np.median([s["fwhm_arcsec"] for s in decomp.stars]))
        decomp.psf_fwhm_arcsec = psf * (measured_r / psf[1])
        decomp.psf_source = f"field_stars(n={len(decomp.stars)})"
    return decomp


def _fit_gaussian_fwhm(stamp: np.ndarray) -> tuple[float, float, float, float] | None:
    """Circular Gaussian + constant fit; returns (fwhm_px, y0, x0, rms_frac) or None."""
    n = stamp.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = (n - 1) / 2
    peak = float(stamp.max())
    if peak <= 0:
        return None

    def resid(p: np.ndarray) -> np.ndarray:
        a, y0, x0, s, b = p
        return (a * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * s * s)) + b - stamp).ravel()

    try:
        sol = least_squares(
            resid,
            x0=np.array([peak, c, c, 1.5, 0.0]),
            bounds=([0, c - 2, c - 2, 0.2, -np.inf], [np.inf, c + 2, c + 2, 8.0, np.inf]),
        )
    except ValueError:
        return None
    a, y0, x0, s, _ = sol.x
    rms = float(np.sqrt(np.mean(sol.fun**2)) / max(a, 1e-12))
    return float(s * FWHM_PER_SIGMA), float(y0), float(x0), rms


def find_field_stars(arr: np.ndarray, d: Decomposition, max_stars: int = 8) -> list[dict[str, Any]]:
    """Isolated, round, PSF-sized, high-S/N point sources outside the central object."""
    assert d.labels is not None
    h, w = d.labels.shape
    r = arr[1] - d.sky[1]
    stars: list[dict[str, Any]] = []
    for lid in range(1, int(d.labels.max()) + 1):
        comp = d.labels == lid
        if np.any(comp & d.central_mask) or comp.sum() > 2500:
            continue
        masked = np.where(comp, r, -np.inf)
        py, px = np.unravel_index(int(np.argmax(masked)), masked.shape)
        if r[py, px] < 25.0 * d.sigma[1] or not (
            FIT_HALF <= py < h - FIT_HALF and FIT_HALF <= px < w - FIT_HALF
        ):
            continue
        stamp = r[py - 6 : py + 7, px - 6 : px + 7]
        fit = _fit_gaussian_fwhm(stamp)
        if fit is None:
            continue
        fwhm_px, y0, x0, rms = fit
        fwhm_as = fwhm_px * PIXEL_SCALE
        # Second-moment ellipticity rejects elongated compact galaxies.
        pos = np.maximum(stamp, 0)
        yy, xx = np.mgrid[0:13, 0:13]
        t = pos.sum()
        my, mx = (yy * pos).sum() / t, (xx * pos).sum() / t
        qyy = ((yy - my) ** 2 * pos).sum() / t
        qxx = ((xx - mx) ** 2 * pos).sum() / t
        qxy = ((yy - my) * (xx - mx) * pos).sum() / t
        e = math.hypot(qxx - qyy, 2 * qxy) / max(qxx + qyy, 1e-12)
        if 0.8 <= fwhm_as <= 2.4 and rms < 0.08 and e < 0.2:
            stars.append(
                {
                    "label": lid,
                    "y": int(py) - 6 + y0,
                    "x": int(px) - 6 + x0,
                    "peak_px": (int(py), int(px)),
                    "fwhm_arcsec": fwhm_as,
                    "flux_r": float(r[comp].sum()),
                }
            )
    stars.sort(key=lambda s: -s["flux_r"])
    stars = stars[:max_stars]
    # Reject the broadest outliers (compact galaxies that slipped through).
    if len(stars) >= 3:
        med = float(np.median([s["fwhm_arcsec"] for s in stars]))
        stars = [s for s in stars if s["fwhm_arcsec"] <= 1.25 * med]
    return stars


def _r50(img_r: np.ndarray, d: Decomposition) -> float:
    """Signed curve-of-growth half-light radius about the base centroid, other sources masked."""
    h, w = img_r.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - d.centroid[0], xx - d.centroid[1])
    sel = (rr <= d.aperture_px) & np.logical_not(d.others_mask)
    r_sel = rr[sel]
    f_sel = img_r[sel]
    order = np.argsort(r_sel)
    cum = np.cumsum(f_sel[order])
    total = cum[-1]
    if total <= 0:
        return float("nan")
    idx = int(np.searchsorted(cum, 0.5 * total))
    return float(r_sel[order][min(idx, r_sel.size - 1)])


def _aperture_mask(d: Decomposition) -> np.ndarray:
    h, w = d.background.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - d.centroid[0], xx - d.centroid[1])
    # Neighbours are masked with a 6 px margin so a PSF change cannot leak their light in.
    return (rr <= d.aperture_px) & np.logical_not(_dilate(d.others_mask, 6))


def _aperture_flux(sub: np.ndarray, d: Decomposition) -> np.ndarray:
    sel = _aperture_mask(d)
    return np.array([float(sub[b][sel].sum()) for b in range(3)])


def _noise_texture(field_bg: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Lag-1 correlation and the 1/e autocorrelation length (px) over masked pixels."""
    z = np.where(mask, field_bg - np.median(field_bg[mask]), 0.0)
    m = mask.astype(np.float64)
    pad = [(0, 16), (0, 16)]
    fz = np.fft.rfft2(np.pad(z, pad))
    fm = np.fft.rfft2(np.pad(m, pad))
    acf = np.fft.irfft2(np.abs(fz) ** 2, s=np.pad(z, pad).shape)
    npair = np.fft.irfft2(np.abs(fm) ** 2, s=np.pad(z, pad).shape)
    acf = acf / np.maximum(npair, 1.0)
    acf = acf / acf[0, 0]
    lags = np.array([1.0] + [0.5 * (acf[0, k] + acf[k, 0]) for k in range(1, 13)])
    lag1 = float(lags[1])
    below = np.nonzero(lags < 1.0 / math.e)[0]
    if below.size == 0:
        length = 12.0
    else:
        k = int(below[0])
        length = float(k - 1 + (lags[k - 1] - 1 / math.e) / max(lags[k - 1] - lags[k], 1e-12))
    return lag1, length


def _stamp(img: np.ndarray, y: int, x: int) -> np.ndarray:
    return img[y - FIT_HALF : y + FIT_HALF + 1, x - FIT_HALF : x + FIT_HALF + 1]


def _star_fwhms(sub_r: np.ndarray, stars: Sequence[dict[str, Any]]) -> list[float]:
    out = []
    for s in stars:
        py, px = s["peak_px"]
        fit = _fit_gaussian_fwhm(_stamp(sub_r, py, px))
        if fit is not None:
            out.append(fit[0] * PIXEL_SCALE)
    return out


def measure(chw: np.ndarray, d: Decomposition, exclude: np.ndarray | None = None) -> dict[str, Any]:
    """Measure the properties the faults target, in the base's frame (sky, masks, centroid).

    ``exclude`` drops pixels (an injected star) from the sky-noise statistics.
    """
    arr = np.asarray(chw, dtype=np.float64)
    sub = arr - d.sky[:, None, None]
    flux = _aperture_flux(sub, d)
    sky_px = d.background if exclude is None else d.background & np.logical_not(exclude)
    gr = -2.5 * math.log10(max(flux[0], 1e-9) / max(flux[1], 1e-9))
    ri = -2.5 * math.log10(max(flux[1], 1e-9) / max(flux[2], 1e-9))
    sky_sigma = [_mad_sigma(sub[b][sky_px]) for b in range(3)]
    lag1, length = zip(*(_noise_texture(sub[b], sky_px) for b in range(3)), strict=True)
    # White-noise aperture flux error of the base: the floor below which an aperture change
    # is measurement noise, not a planted effect.
    n_ap = float(np.sum(_aperture_mask(d)))
    fwhms = _star_fwhms(sub[1], d.stars)
    return {
        "flux_g": float(flux[0]),
        "flux_r": float(flux[1]),
        "flux_i": float(flux[2]),
        "flux_err": [float(d.sigma[b] * math.sqrt(n_ap)) for b in range(3)],
        "g_minus_r": float(gr),
        "r_minus_i": float(ri),
        "r50_px": _r50(sub[1], d),
        "sky_sigma": [float(s) for s in sky_sigma],
        "lag1_r": [float(v) for v in lag1],
        "acf_length_px": [float(v) for v in length],
        "star_fwhm_arcsec": float(np.median(fwhms)) if fwhms else None,
        "n_stars_measured": len(fwhms),
    }


def compare(
    base_m: dict[str, Any], new_m: dict[str, Any], fault: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Measured effect versus the base, and the off-target properties that moved too far.

    Flux, colour and r50 tolerances are the fixed floors or three times the aperture noise
    error, whichever is larger; correlated replacement noise (``noise_texture``) inflates that
    error by its aperture-sum factor ``2 sqrt(pi) l``.
    """
    params = params or {}
    corr = math.sqrt(math.pi) * params["correlation_length_px"] if fault == "noise_texture" else 1.0
    rel = [
        corr * e / max(abs(base_m[f"flux_{b}"]), 1e-12)
        for e, b in zip(base_m["flux_err"], "gri", strict=True)
    ]
    tol_flux = [max(TOL_FLUX_FRAC, 3.0 * r) for r in rel]
    tol_gr = max(TOL_COLOUR_MAG, 3.0 * 1.0857 * math.hypot(rel[0], rel[1]))
    tol_ri = max(TOL_COLOUR_MAG, 3.0 * 1.0857 * math.hypot(rel[1], rel[2]))
    tol_r50 = max(TOL_R50_FRAC, 3.0 * rel[1])
    eff = {
        "delta_g_minus_r": new_m["g_minus_r"] - base_m["g_minus_r"],
        "delta_r_minus_i": new_m["r_minus_i"] - base_m["r_minus_i"],
        "r50_ratio": new_m["r50_px"] / base_m["r50_px"],
        "flux_ratio": [new_m[f"flux_{b}"] / base_m[f"flux_{b}"] for b in "gri"],
        "sky_sigma_ratio": [
            n / b for n, b in zip(new_m["sky_sigma"], base_m["sky_sigma"], strict=True)
        ],
        "lag1_r": new_m["lag1_r"],
        "acf_length_px": new_m["acf_length_px"],
        "star_fwhm_arcsec": new_m["star_fwhm_arcsec"],
        "base_star_fwhm_arcsec": base_m["star_fwhm_arcsec"],
    }
    allowed = _TARGETS[fault]
    bad: list[str] = []
    if "g_minus_r" not in allowed and abs(eff["delta_g_minus_r"]) > tol_gr:
        bad.append("g_minus_r")
    if (
        "r_minus_i" not in allowed
        and fault not in ("dust_removed",)
        and abs(eff["delta_r_minus_i"]) > tol_ri
    ):
        bad.append("r_minus_i")
    if "r50_px" not in allowed and abs(eff["r50_ratio"] - 1) > tol_r50:
        bad.append("r50_px")
    for b, ratio, tol in zip("gri", eff["flux_ratio"], tol_flux, strict=True):
        if f"flux_{b}" not in allowed and abs(ratio - 1) > tol:
            bad.append(f"flux_{b}")
    if "sky_sigma" not in allowed and any(
        abs(r - 1) > TOL_SKY_SIGMA_FRAC for r in eff["sky_sigma_ratio"]
    ):
        bad.append("sky_sigma")
    if "lag1_r" not in allowed and any(
        abs(n - b) > 0.05 for n, b in zip(new_m["lag1_r"], base_m["lag1_r"], strict=True)
    ):
        bad.append("lag1_r")
    if (
        "star_fwhm_arcsec" not in allowed
        and new_m["star_fwhm_arcsec"] is not None
        and base_m["star_fwhm_arcsec"] is not None
        and abs(new_m["star_fwhm_arcsec"] / base_m["star_fwhm_arcsec"] - 1) > 0.05
    ):
        bad.append("star_fwhm_arcsec")
    eff["tolerances"] = {"flux": tol_flux, "g_minus_r": tol_gr, "r_minus_i": tol_ri, "r50": tol_r50}
    eff["off_target_violations"] = bad
    return eff


# ---------------------------------------------------------------------------------------------
# Operators on the source model
# ---------------------------------------------------------------------------------------------


def _highpass_noise(arr: np.ndarray, d: Decomposition) -> tuple[np.ndarray, float]:
    """The residual noise field minus its low-pass part, and the white-noise variance share
    ``rho`` the low-pass keeps (``sum(kernel^2)`` for the discrete Gaussian)."""
    resid = arr - d.sky[:, None, None] - d.model
    low = gaussian_blur_bands(resid, [NOISE_HIGHPASS_SIGMA_PX] * 3)
    delta = np.zeros((65, 65))
    delta[32, 32] = 1.0
    rho = float(np.sum(gaussian_filter(delta, NOISE_HIGHPASS_SIGMA_PX) ** 2))
    return resid - low, rho


def _refill(rng: np.random.Generator, d: Decomposition, removed_fraction: np.ndarray) -> np.ndarray:
    """White noise replacing what ``removed_fraction * noise`` took out (variance-matched)."""
    keep = 1.0 - removed_fraction
    scale = d.sigma[:, None, None] * np.sqrt(np.clip(1.0 - keep * keep, 0.0, 1.0))
    return rng.standard_normal(removed_fraction.shape) * scale


def gaussian_blur_bands(model: np.ndarray, sigma_px: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.stack(
        [
            gaussian_filter(model[b], s, mode="constant") if s > 0 else model[b]
            for b, s in enumerate(sigma_px)
        ]
    )


def sharpen_bands(
    model: np.ndarray,
    sigma0_px: Sequence[float] | np.ndarray,
    sigma1_px: float,
    gain_cap: float = SHARPEN_GAIN_CAP,
) -> np.ndarray:
    """Gain-capped Gaussian ratio filter taking a sigma0 PSF towards sigma1.

    The ratio ``P1 / P0`` rolls into a plateau at ``gain_cap`` through ``G tanh(r / G)``; it is
    monotone in k, so unlike a Tikhonov filter it has no gain peak to imprint a ring pattern.
    """
    pad = 32
    out = []
    for b, s0 in enumerate(sigma0_px):
        img = np.pad(model[b], pad, mode="constant")
        ky = np.fft.fftfreq(img.shape[0])[:, None] * 2 * np.pi
        kx = np.fft.rfftfreq(img.shape[1])[None, :] * 2 * np.pi
        k2 = ky * ky + kx * kx
        ratio = np.exp(np.minimum(0.5 * k2 * (s0 * s0 - sigma1_px * sigma1_px), 50.0))
        h = np.tanh(ratio / gain_cap) / math.tanh(1.0 / gain_cap)
        res = np.fft.irfft2(np.fft.rfft2(img) * h, s=img.shape)
        out.append(res[pad:-pad, pad:-pad])
    return np.stack(out)


def rescale_about(model: np.ndarray, centre: tuple[float, float], s: float) -> np.ndarray:
    """Flux-conserving radial rescale ``I'(x) = I(c + (x - c) / s) / s^2``."""
    _, h, w = model.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cy, cx = centre
    coords = [cy + (yy - cy) / s, cx + (xx - cx) / s]
    out = np.stack([map_coordinates(model[b], coords, order=3, mode="constant") for b in range(3)])
    return out / (s * s)


def _shrink_and_reconvolve(model: np.ndarray, d: Decomposition, s: float) -> np.ndarray:
    # Shrinking the observed image shrinks the PSF with it; reconvolving with sigma0 sqrt(1 - s^2)
    # restores a Gaussian PSF exactly, so compactness does not double as a sharper PSF.
    out = rescale_about(model, d.centroid, s)
    sig0 = d.psf_fwhm_arcsec / FWHM_PER_SIGMA / PIXEL_SCALE
    out = gaussian_blur_bands(out, sig0 * math.sqrt(max(1.0 - s * s, 0.0)))
    tot_in = model.sum(axis=(1, 2))
    tot_out = out.sum(axis=(1, 2))
    return out * (tot_in / np.where(np.abs(tot_out) > 1e-12, tot_out, 1.0))[:, None, None]


def calibrate_shrink(d: Decomposition, target_ratio: float) -> float:
    """Intrinsic shrink factor whose reconvolved model has r50 ratio ``target_ratio``."""
    mc = d.central_model
    r0 = _r50(mc[1], d)
    lo, hi = 0.05, 1.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        r = _r50(_shrink_and_reconvolve(mc, d, mid)[1], d) / r0
        if r > target_ratio:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def correlated_noise(
    rng: np.random.Generator, shape: tuple[int, int], kernel_sigma_px: float
) -> np.ndarray:
    """Unit-variance Gaussian noise convolved with a Gaussian kernel of ``kernel_sigma_px``."""
    rad = int(math.ceil(4.5 * kernel_sigma_px))
    ax = np.arange(-rad, rad + 1, dtype=np.float64)
    g = np.exp(-0.5 * (ax / kernel_sigma_px) ** 2)
    kern = np.outer(g, g)
    kern /= math.sqrt(float(np.sum(kern * kern)))
    pad = rad
    white = rng.standard_normal((shape[0] + 2 * pad, shape[1] + 2 * pad))
    return fftconvolve(white, kern, mode="valid")


def splat_texture(
    rng: np.random.Generator, d: Decomposition, r50_px: float, n_blobs: int = 80
) -> np.ndarray:
    """Zero-mean, unit-RMS field of signed elliptical Gaussians placed on the galaxy light."""
    mc = np.maximum(d.central_model[1], 0.0)
    h, w = mc.shape
    p = mc.ravel() / mc.sum()
    idx = rng.choice(mc.size, size=n_blobs, p=p)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    tex = np.zeros((h, w))
    for i in idx:
        y0, x0 = divmod(int(i), w)
        sa = max(rng.uniform(0.10, 0.30) * r50_px, 1.5)
        sb = sa * rng.uniform(0.3, 1.0)
        th = rng.uniform(0, np.pi)
        dy, dx = yy - y0, xx - x0
        u = dx * math.cos(th) + dy * math.sin(th)
        v = -dx * math.sin(th) + dy * math.cos(th)
        tex += rng.choice((-1.0, 1.0)) * np.exp(-0.5 * ((u / sa) ** 2 + (v / sb) ** 2))
    bright = d.central_model[1] > 5.0 * d.sigma[1]
    if bright.sum() < 20:
        raise FaultNotApplicableError("Too few bright galaxy pixels to modulate")
    tex = (tex - tex[bright].mean()) / max(float(tex[bright].std()), 1e-12)
    return tex


def lane_deficit(d: Decomposition, r50_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Colour-gated negative high-frequency residual of the central model, per band."""
    mc = d.central_model
    # The reference must be smoother than a PSF-broadened lane, or the lane is in it too.
    s = float(np.clip(0.25 * r50_px, 3.0, 10.0))
    smooth = gaussian_blur_bands(mc, (s, s, s))
    resid = mc - smooth
    deficit = np.minimum(resid, 0.0)
    g1 = gaussian_blur_bands(mc, (1.0, 1.0, 1.0))
    bright = (g1[0] > 3 * d.sigma[0]) & (g1[1] > 5 * d.sigma[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        local = -2.5 * np.log10(np.maximum(g1[0], 1e-9) / np.maximum(g1[1], 1e-9))
        ref = -2.5 * np.log10(np.maximum(smooth[0], 1e-9) / np.maximum(smooth[1], 1e-9))
    excess = np.where(bright, local - ref, 0.0)
    gate = np.clip(excess / 0.1, 0.0, 1.0) * (deficit[1] < -2.0 * d.sigma[1])
    return deficit, gate


def moffat_star(
    shape: tuple[int, int],
    y0: float,
    x0: float,
    fwhm_arcsec: float,
    flux: float,
    oversample: int = 9,
) -> np.ndarray:
    """Pixel-integrated, unit-normalised Moffat profile scaled to ``flux``."""
    alpha = (fwhm_arcsec / PIXEL_SCALE) / (2.0 * math.sqrt(2 ** (1 / MOFFAT_BETA) - 1))
    rad = 20
    n = 2 * rad + 1
    sub = (np.arange(n * oversample) + 0.5) / oversample - rad - 0.5
    fy = sub - (y0 - round(y0))
    fx = sub - (x0 - round(x0))
    r2 = fy[:, None] ** 2 + fx[None, :] ** 2
    prof = (1 + r2 / alpha**2) ** (-MOFFAT_BETA)
    prof = prof.reshape(n, oversample, n, oversample).sum(axis=(1, 3))
    prof *= flux / prof.sum()
    out = np.zeros(shape)
    cy, cx = int(round(y0)), int(round(x0))
    out[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1] = prof
    return out


def _injection_site(rng: np.random.Generator, d: Decomposition) -> tuple[float, float]:
    h, w = d.background.shape
    clear = d.background.copy()
    # Clear of every source by 12 px, inside the stamp by 24 px, outside the galaxy aperture.
    clear = np.logical_not(_dilate(np.logical_not(clear), 12))
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(yy - d.centroid[0], xx - d.centroid[1])
    ok = clear & (rr > d.aperture_px + 8) & (yy >= 24) & (yy < h - 24) & (xx >= 24) & (xx < w - 24)
    cand = np.argwhere(ok)
    if cand.size == 0:
        raise FaultNotApplicableError("No clean sky site for an injected star")
    y, x = cand[int(rng.integers(len(cand)))]
    return float(y) + rng.uniform(-0.5, 0.5), float(x) + rng.uniform(-0.5, 0.5)


def _site_mask(d: Decomposition, y0: float, x0: float, radius: float = 20.0) -> np.ndarray:
    h, w = d.background.shape
    yy, xx = np.mgrid[0:h, 0:w]
    return np.hypot(yy - y0, xx - x0) <= radius


def _star_flux_per_band() -> np.ndarray:
    fr = 10 ** ((22.5 - INJECTED_STAR_R_MAG) / 2.5)
    gr, ri = INJECTED_STAR_COLOURS
    return np.array([fr * 10 ** (-0.4 * gr), fr, fr * 10 ** (0.4 * ri)])


def _probe_psf_fwhm(op: Callable[[np.ndarray], np.ndarray], d: Decomposition) -> float:
    """Push a noiseless base-PSF Gaussian star through ``op`` and fit its r-band FWHM."""
    n = 41
    yy, xx = np.mgrid[0:n, 0:n] - (n - 1) / 2
    probe = np.zeros((3, STAMP_PX, STAMP_PX))
    s0 = d.psf_fwhm_arcsec / FWHM_PER_SIGMA / PIXEL_SCALE
    c = STAMP_PX // 2
    for b in range(3):
        probe[b, c - 20 : c + 21, c - 20 : c + 21] = np.exp(-(yy**2 + xx**2) / (2 * s0[b] ** 2))
    fit = _fit_gaussian_fwhm(_stamp(op(probe)[1], c, c))
    return float("nan") if fit is None else fit[0] * PIXEL_SCALE


# ---------------------------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------------------------


@dataclass
class Planted:
    chw: np.ndarray
    params: dict[str, Any]
    extra: dict[str, Any]
    exclude: np.ndarray | None = None


def plant_fault(
    chw: np.ndarray, d: Decomposition, fault: str, severity: str, rng_seed: int, base_r50: float
) -> Planted:
    """Plant ``fault`` at ``severity``.

    ``rng_seed`` is per (base, fault) and shared over severities, so only amplitude changes.
    """
    if fault not in FAULT_LADDERS:
        raise KeyError(f"Unknown fault {fault!r}; known: {FAULT_TYPES}")
    params: dict[str, Any] = dict(FAULT_LADDERS[fault][severity])
    rng = np.random.default_rng(rng_seed)
    arr = np.asarray(chw, dtype=np.float64)
    extra: dict[str, Any] = {}
    sig0_px = d.psf_fwhm_arcsec / FWHM_PER_SIGMA / PIXEL_SCALE

    if fault in ("colour_bluer", "colour_redder"):
        # Integrated g - r shifts by delta when the aperture g flux scales by 10^(-0.4 delta). The
        # gain goes on the central model only (r, i, neighbours and any pedestal untouched), so it
        # is scaled up by aperture flux / model flux to land the integrated shift exactly.
        # Linear delta: the noise realisation is unchanged.
        target_gain = 10 ** (-0.4 * params["delta_g_minus_r_mag"])
        mc_g = d.central_model[0]
        f_ap = float((arr[0] - d.sky[0])[_aperture_mask(d)].sum())
        f_model = float(mc_g[_aperture_mask(d)].sum())
        if f_model <= 0 or f_ap <= 0:
            raise FaultNotApplicableError("Central object has no positive g flux in the aperture")
        gain = 1.0 + (target_gain - 1.0) * f_ap / f_model
        out = arr.copy()
        out[0] += (gain - 1.0) * mc_g
        params["integrated_g_gain"] = target_gain
        params["model_g_gain"] = gain
        # The galaxy's own colour shift; it exceeds the integrated one where the aperture also
        # holds pedestal light (a galaxy on a halo), which is then over-coloured to compensate.
        extra["central_model_delta_g_minus_r"] = -2.5 * math.log10(max(gain, 1e-12))
    elif fault == "compactness":
        s = calibrate_shrink(d, params["r50_ratio"])
        mc = d.central_model
        removed = d.noise_fraction_in_model(d.central_weight)
        shrunk = _shrink_and_reconvolve(mc, d, s)
        out = arr - mc + _refill(rng, d, removed) + shrunk
        # The footprint the galaxy vacated must look like sky: no ghost ring, no noise hole.
        vacated = (mc[1] > 3.0 * d.sigma[1]) & (np.abs(shrunk[1]) < 0.5 * d.sigma[1])
        vacated &= np.logical_not(_dilate(d.others_mask, 6))
        if vacated.sum() >= 50:
            resid = (out[1] - d.sky[1] - np.broadcast_to(d.pedestal, out.shape)[1])[vacated]
            extra["vacated_px"] = int(vacated.sum())
            extra["vacated_mean_over_sigma"] = float(np.mean(resid) / d.sigma[1])
            extra["vacated_std_over_sigma"] = float(np.std(resid) / d.sigma[1])
        params["intrinsic_shrink_factor"] = s
        params["reconvolution_sigma_px"] = (sig0_px * math.sqrt(1 - s * s)).tolist()
    elif fault in ("psf_soft", "psf_sharp"):
        target = params["target_fwhm_arcsec"]
        sig1 = target / FWHM_PER_SIGMA / PIXEL_SCALE
        m = d.model
        if (
            target >= d.psf_fwhm_arcsec[1]
            if fault == "psf_sharp"
            else target <= d.psf_fwhm_arcsec[1]
        ):
            raise FaultNotApplicableError(
                f'Target {target}" is not {"sharper" if fault == "psf_sharp" else "softer"} than '
                f'the base PSF ({d.psf_fwhm_arcsec[1]:.2f}")'
            )
        if fault == "psf_soft":
            extra_sig = np.sqrt(np.maximum(sig1**2 - sig0_px**2, 0.0))
            params["extra_blur_sigma_px"] = extra_sig.tolist()

            def op(x: np.ndarray) -> np.ndarray:
                return gaussian_blur_bands(x, extra_sig)

            removed = d.noise_fraction_in_model(d.all_weight)
            out = arr - m + _refill(rng, d, removed) + op(m)
        else:
            # Sharpening a saturated star rings whatever the severity: that ring, not the PSF,
            # would be the tell.
            peak_other = float(np.max((arr - d.sky[:, None, None])[:, d.others_mask], initial=0.0))
            if peak_other > SATURATION_NMGY:
                raise FaultNotApplicableError(
                    f"Neighbour peaks at {peak_other:.0f} nMgy/px (saturated star): it would ring"
                )
            # The change is a * (S(xs) - xs): S sharpens a pre-smoothed model (effective PSF
            # sigma0' = sqrt(sigma0^2 + s^2)) towards the floor, and a is bisected so the probe
            # star lands on the target FWHM. a = 0 is the identity, so the ladder is graded.
            pre = SHARPEN_PRESMOOTH_PX
            sig0_eff = np.sqrt(sig0_px**2 + pre * pre)
            sig_floor = SHARPEN_FLOOR_FWHM_ARCSEC / FWHM_PER_SIGMA / PIXEL_SCALE

            def change(x: np.ndarray) -> np.ndarray:
                xs = gaussian_blur_bands(x, [pre] * 3)
                return sharpen_bands(xs, sig0_eff, sig_floor) - xs

            def probe_at(a: float) -> float:
                return _probe_psf_fwhm(lambda x: x + a * change(x), d)

            def amplitude(tgt: float) -> tuple[float, bool]:
                lo, hi = 0.0, SHARPEN_MAX_AMPLITUDE
                if probe_at(hi) > tgt:
                    return SHARPEN_MAX_AMPLITUDE, False
                for _ in range(16):
                    mid = 0.5 * (lo + hi)
                    if probe_at(mid) > tgt:
                        lo = mid
                    else:
                        hi = mid
                return 0.5 * (lo + hi), True

            amp, reachable = amplitude(target)
            if not reachable:
                # Pushing the amplitude further rings every star and knot (seen on DEV sheets
                # at amplitude 4): the tell would be the ringing, not a sharper PSF.
                raise FaultNotApplicableError(
                    f'{target}" is past the reachable floor ({probe_at(amp):.2f}" at amplitude '
                    f"{SHARPEN_MAX_AMPLITUDE})"
                )

            def op(x: np.ndarray) -> np.ndarray:
                return x + amp * change(x)

            ms = gaussian_blur_bands(m, [pre] * 3)
            snr = ms / (d.sigma / (2.0 * math.sqrt(math.pi) * pre))[:, None, None]
            beta = np.clip((snr - 10.0) / 40.0, 0.0, 1.0)
            # Fading the input (not the output) keeps the filter's unit DC gain, so flux is
            # conserved, and leaves faint pixels with nothing to amplify.
            faded = beta * m
            out = arr + amp * change(faded)
            params.update(
                {
                    "gain_cap": SHARPEN_GAIN_CAP,
                    "presmooth_sigma_px": pre,
                    "floor_fwhm_arcsec": SHARPEN_FLOOR_FWHM_ARCSEC,
                    "amplitude": amp,
                    "target_reachable": reachable,
                }
            )
        params["base_psf_fwhm_arcsec"] = d.psf_fwhm_arcsec.tolist()
        params["base_psf_source"] = d.psf_source
        extra["probe_star_fwhm_arcsec"] = _probe_psf_fwhm(op, d)
    elif fault == "noise_clean":
        # Scaling the high-pass residual by f leaves the low-pass share rho of white-noise
        # variance untouched, so f is solved from f^2 + rho (1 - f^2) = target^2. Inside sources
        # only the faint, smoothed-off part is scaled; bright pixels keep their noise.
        target = params["sky_sigma_fraction"]
        noise, rho = _highpass_noise(arr, d)
        f = math.sqrt(max((target * target - rho) / (1.0 - rho), 0.0))
        out = arr - (1.0 - f) * noise
        params["applied_highpass_scale"] = f
        params["highpass_sigma_px"] = NOISE_HIGHPASS_SIGMA_PX
    elif fault == "noise_texture":
        # A Gaussian kernel of sigma l / 2 gives an autocorrelation exp(-r^2 / l^2): 1/e at l.
        ell = params["correlation_length_px"]
        params["kernel_sigma_px"] = 0.5 * ell
        noise, _ = _highpass_noise(arr, d)
        share = 1.0 - d.noise_fraction_in_model(d.all_weight)
        corr = np.stack([correlated_noise(rng, arr.shape[1:], 0.5 * ell) for _ in range(3)])
        # Normalise each realisation on the measured sky pixels so "same sigma" holds on this
        # stamp, not only in expectation (an l = 4 px field has ~150 independent samples here).
        corr /= np.array([_mad_sigma(c[d.background]) for c in corr])[:, None, None]
        out = arr - noise + share * d.sigma[:, None, None] * corr
        params["highpass_sigma_px"] = NOISE_HIGHPASS_SIGMA_PX
    elif fault == "splat_blobs":
        a = params["fractional_amplitude"]
        tex = splat_texture(rng, d, base_r50)
        mc = d.central_model
        delta = a * mc * tex[None]
        # Remove the net flux the modulation added in each 1 px annulus about the centroid, so
        # the curve of growth (total flux and r50) is unchanged and only the texture is new.
        h, w = mc.shape[1:]
        yy, xx = np.mgrid[0:h, 0:w]
        ann = np.hypot(yy - d.centroid[0], xx - d.centroid[1]).astype(np.int64).ravel()
        for b in range(3):
            num = np.bincount(ann, weights=delta[b].ravel())
            den = np.bincount(ann, weights=mc[b].ravel())
            ratio = np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > 1e-12)
            delta[b] -= ratio[ann].reshape(h, w) * mc[b]
        # The annulus correction removes the texture's radial part; rescale so the fractional
        # RMS on bright galaxy pixels is the requested amplitude.
        bright = mc[1] > 5.0 * d.sigma[1]
        delta *= a / max(float(np.std(delta[1][bright] / mc[1][bright])), 1e-12)
        out = arr + delta
        extra["fractional_rms_measured"] = float(np.std(delta[1][bright] / mc[1][bright]))
    elif fault == "dust_removed":
        deficit, gate = lane_deficit(d, base_r50)
        if gate.sum() < 30:
            raise FaultNotApplicableError(
                f"Lane gate covers {gate.sum():.0f} px (< 30): no lane signal"
            )
        f = params["lane_fill_fraction"]
        delta = -f * deficit * gate[None]
        out = arr + delta
        lane = gate > 0.5
        mc = d.central_model
        params["approximate"] = True
        extra["lane_px"] = int(lane.sum())
        extra["lane_deficit_filled_fraction"] = float(
            delta[1][lane].sum() / max(-deficit[1][lane].sum(), 1e-12)
        )
        with np.errstate(divide="ignore"):
            before = -2.5 * math.log10(mc[0][lane].sum() / mc[1][lane].sum())
            after = -2.5 * math.log10(
                (mc[0] + delta[0])[lane].sum() / (mc[1] + delta[1])[lane].sum()
            )
        extra["lane_delta_g_minus_r"] = after - before
    elif fault == "stars_missing":
        if not d.stars:
            raise FaultNotApplicableError("No qualifying field stars to remove")
        n = len(d.stars)
        counts = [
            max(1, math.ceil(FAULT_LADDERS[fault][s]["fraction_removed"] * n - 1e-9))
            for s in SEVERITIES
        ]
        rung = SEVERITIES.index(severity)
        n_remove = counts[rung]
        if rung and n_remove == counts[rung - 1]:
            raise FaultNotApplicableError(
                f"{severity} would remove {n_remove} of {n} stars, the same as the rung below"
            )
        faintest_first = sorted(d.stars, key=lambda s: s["flux_r"])[:n_remove]
        assert d.labels is not None
        comp = np.isin(d.labels, [s["label"] for s in faintest_first])
        wgt = np.clip(np.maximum(gaussian_filter(comp.astype(np.float64), 2.0), comp), 0, 1)
        wgt[d.central_mask] = 0.0
        out = arr - d.model * wgt[None] + _refill(rng, d, d.noise_fraction_in_model(wgt))
        params["n_stars_detected"] = n
        params["n_stars_removed"] = n_remove
        res = gaussian_filter(out[1] - d.sky[1], 1.5)
        sig_s = d.sigma[1] / (2.0 * math.sqrt(math.pi) * 1.5)
        extra["removed_star_residual_peak_snr"] = max(
            float(
                res[
                    s["peak_px"][0] - 2 : s["peak_px"][0] + 3,
                    s["peak_px"][1] - 2 : s["peak_px"][1] + 3,
                ].max()
            )
            / sig_s
            for s in faintest_first
        )
    elif fault == "star_oversharp":
        y0, x0 = _injection_site(np.random.default_rng(rng_seed ^ 0x5EED), d)
        target = params["fwhm_fraction_of_base"] * d.psf_fwhm_arcsec
        out, fw = _inject_star(arr, y0, x0, target)
        params["target_fit_fwhm_arcsec"] = target.tolist()
        params["moffat_fwhm_arcsec"] = fw
        params.update(
            {"site_yx": [y0, x0], "r_mag": INJECTED_STAR_R_MAG, "moffat_beta": MOFFAT_BETA}
        )
        sub = out[1] - d.sky[1]
        cy, cx = int(round(y0)), int(round(x0))
        fit = _fit_gaussian_fwhm(_stamp(sub, cy, cx))
        extra["injected_star_fwhm_arcsec"] = None if fit is None else fit[0] * PIXEL_SCALE
        extra["base_psf_fwhm_arcsec_r"] = float(d.psf_fwhm_arcsec[1])
    else:  # pragma: no cover - FAULT_LADDERS and this switch are kept in step
        raise KeyError(fault)
    exclude = _site_mask(d, *params["site_yx"]) if "site_yx" in params else None
    return Planted(chw=out.astype(np.float32), params=params, extra=extra, exclude=exclude)


def _moffat_for_fit_fwhm(y0: float, x0: float, target_arcsec: float) -> float:
    """Moffat FWHM whose pixel-integrated profile Gaussian-fits to ``target_arcsec``.

    A beta = 3 Moffat fits ~15% broader than its own FWHM, so injecting at the nominal FWHM would
    make the "PSF-matched" control softer than the field stars it is meant to match.
    """
    frac = (y0 - round(y0), x0 - round(x0))

    def fit(fw: float) -> float:
        img = moffat_star((41, 41), 20.0 + frac[0], 20.0 + frac[1], fw, 1.0)
        res = _fit_gaussian_fwhm(_stamp(img, 20, 20))
        return float("nan") if res is None else res[0] * PIXEL_SCALE

    lo, hi = 0.02, 4.0 * target_arcsec
    if fit(lo) >= target_arcsec:
        return lo  # below what the pixel grid can show: the sharpest star it can hold
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if fit(mid) < target_arcsec:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _inject_star(
    arr: np.ndarray, y0: float, x0: float, fit_fwhm_arcsec: np.ndarray
) -> tuple[np.ndarray, list[float]]:
    fl = _star_flux_per_band()
    fws = [_moffat_for_fit_fwhm(y0, x0, float(f)) for f in fit_fwhm_arcsec]
    star = np.stack([moffat_star(arr.shape[1:], y0, x0, fws[b], fl[b]) for b in range(3)])
    return arr + star, fws


def plant_matched_star(chw: np.ndarray, d: Decomposition, rng_seed: int) -> Planted:
    """Control for ``star_oversharp``: the same star at the same site with the base PSF."""
    arr = np.asarray(chw, dtype=np.float64)
    y0, x0 = _injection_site(np.random.default_rng(rng_seed ^ 0x5EED), d)
    out, fws = _inject_star(arr, y0, x0, d.psf_fwhm_arcsec)
    cy, cx = int(round(y0)), int(round(x0))
    fit = _fit_gaussian_fwhm(_stamp(out[1] - d.sky[1], cy, cx))
    return Planted(
        chw=out.astype(np.float32),
        params={
            "site_yx": [y0, x0],
            "r_mag": INJECTED_STAR_R_MAG,
            "target_fit_fwhm_arcsec": d.psf_fwhm_arcsec.tolist(),
            "moffat_fwhm_arcsec": fws,
            "moffat_beta": MOFFAT_BETA,
        },
        extra={"injected_star_fwhm_arcsec": None if fit is None else fit[0] * PIXEL_SCALE},
        exclude=_site_mask(d, y0, x0),
    )


# ---------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------


def _chain(*its: Iterable[Base]) -> Iterable[Base]:
    for it in its:
        yield from it


def _item_id(seed: int, base_id: str, fault: str, severity: str) -> str:
    return hashlib.sha256(
        f"{SET_VERSION}|{seed}|{base_id}|{fault}|{severity}".encode()
    ).hexdigest()[:16]


def _repo_metrics(chw: np.ndarray) -> dict[str, float]:
    # Cross-check only: these helpers rectify noise and integrate to the stamp edge, so their
    # r50 tracks neighbours and sky on real stamps. Imported lazily (astropy, torch).
    from realism_loop.quantitative_metrics import (
        compute_colour_metrics,
        compute_image_and_noise_metrics,
        compute_statmorph_metrics,
    )

    sm = compute_statmorph_metrics(chw)
    col = compute_colour_metrics(chw, sm["r50_px"])
    noi = compute_image_and_noise_metrics(chw)
    return {
        "statmorph_r50_px": sm["r50_px"],
        "statmorph_concentration_c": sm["concentration_c"],
        "colour_01": col["color_01"],
        "sky_mad_r": noi["sky_mad"],
        "sky_lag1_r": noi["sky_lag1_r"],
    }


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def build_items_for_base(
    base: Base, seed: int, faults: Sequence[str], repo_metrics: bool = False
) -> tuple[list[dict[str, Any]], list[np.ndarray], list[dict[str, Any]]]:
    d = decompose(base.chw)
    base_m = measure(base.chw, d)
    if not math.isfinite(base_m["r50_px"]) or base_m["r50_px"] < 2.0:
        raise FaultNotApplicableError(f"{base.base_id}: base r50 {base_m['r50_px']} unusable")
    items: list[dict[str, Any]] = []
    arrays: list[np.ndarray] = []
    skipped: list[dict[str, Any]] = []
    base_info = {
        "base_id": base.base_id,
        "base_kind": base.kind,
        "base_meta": base.meta,
        "base_psf_fwhm_arcsec": d.psf_fwhm_arcsec.tolist(),
        "base_psf_source": d.psf_source,
        "base_central_truncated_at_aperture": d.truncated,
        "base_central_threshold_sigma": d.central_threshold_sigma,
        "base_aperture_px": d.aperture_px,
        "base_measured": base_m,
    }
    rm_base = _repo_metrics(base.chw) if repo_metrics else None

    def record(fault: str, severity: str, p: Planted) -> None:
        new_m = measure(p.chw, d, p.exclude)
        ref_m = base_m if p.exclude is None else measure(base.chw, d, p.exclude)
        item = {
            "id": _item_id(seed, base.base_id, fault, severity),
            **base_info,
            "fault_type": fault,
            "severity": severity,
            "is_control": fault in ("clean", "star_injected"),
            "parameters": p.params,
            "measured": new_m,
            "measured_effect": {**compare(ref_m, new_m, fault, p.params), **p.extra},
        }
        if rm_base is not None:
            rm = _repo_metrics(p.chw)
            item["repo_metrics"] = {"base": rm_base, "faulted": rm}
        items.append(item)
        arrays.append(p.chw)

    record("clean", "none", Planted(chw=base.chw.copy(), params={}, extra={}))
    try:
        record(
            "star_injected",
            "control",
            plant_matched_star(base.chw, d, _derive_seed(seed, base.base_id, "star")),
        )
    except FaultNotApplicableError as exc:
        skipped.append({"base_id": base.base_id, "fault_type": "star_injected", "reason": str(exc)})
    for fault in faults:
        # Both star faults share one site, so the oversharp star and its control differ only in PSF.
        key = "star" if fault == "star_oversharp" else fault
        rng_seed = _derive_seed(seed, base.base_id, key)
        for sev in SEVERITIES:
            try:
                record(fault, sev, plant_fault(base.chw, d, fault, sev, rng_seed, base_m["r50_px"]))
            except FaultNotApplicableError as exc:
                skipped.append(
                    {
                        "base_id": base.base_id,
                        "fault_type": fault,
                        "severity": sev,
                        "reason": str(exc),
                    }
                )
    return items, arrays, skipped


def summarise(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median intended-vs-measured per fault and severity, with the off-target violation rate."""
    out: dict[str, Any] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in items:
        groups.setdefault((it["fault_type"], it["severity"]), []).append(it)
    for (fault, sev), grp in sorted(groups.items()):
        eff = [g["measured_effect"] for g in grp]

        def med(key: str, idx: int | None = None, eff: list[dict[str, Any]] = eff) -> float | None:
            vals = [e[key] if idx is None else e[key][idx] for e in eff if e.get(key) is not None]
            vals = [v for v in vals if v is not None and math.isfinite(v)]
            return float(np.median(vals)) if vals else None

        row = {
            "n": len(grp),
            "intended": grp[0]["parameters"] if fault not in ("clean",) else {},
            "median_delta_g_minus_r": med("delta_g_minus_r"),
            "median_delta_r_minus_i": med("delta_r_minus_i"),
            "median_r50_ratio": med("r50_ratio"),
            "median_flux_ratio_r": med("flux_ratio", 1),
            "median_sky_sigma_ratio_r": med("sky_sigma_ratio", 1),
            "median_lag1_r_r": med("lag1_r", 1),
            "median_acf_length_px_r": med("acf_length_px", 1),
            "median_star_fwhm_arcsec": med("star_fwhm_arcsec"),
            "off_target_violation_rate": float(
                np.mean([bool(e["off_target_violations"]) for e in eff])
            ),
            "off_target_violations": sorted({v for e in eff for v in e["off_target_violations"]}),
        }
        for k in (
            "probe_star_fwhm_arcsec",
            "fractional_rms_measured",
            "lane_deficit_filled_fraction",
            "lane_delta_g_minus_r",
            "injected_star_fwhm_arcsec",
        ):
            if any(k in e for e in eff):
                row[f"median_{k}"] = med(k)
        out[f"{fault}/{sev}"] = row
    return out


def build(
    out_dir: Path,
    n_bases: int,
    seed: int,
    render_dirs: Sequence[Path],
    faults: Sequence[str] = DEFAULT_FAULTS,
    base_ids: Sequence[str] | None = None,
    manifest_path: Path = MANIFEST_PATH,
    bench_dir: Path = BENCH_DIR,
    repo_metrics: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass --overwrite to replace it")
    unknown = [f for f in faults if f not in FAULT_LADDERS]
    if unknown:
        raise KeyError(f"Unknown faults {unknown}; known: {FAULT_TYPES}")
    dev, holdout = load_dev_entries(manifest_path)
    if base_ids:
        n_bases = len(base_ids)
    candidates = select_real_bases(dev, n_bases, seed, holdout, base_ids)
    renders = load_render_bases(render_dirs, holdout)

    arr_dir = out_dir / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)
    for stale in arr_dir.glob("*.npy"):
        stale.unlink()
    all_items: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    t0 = time.time()
    n_used = {"real": 0, "render": 0}

    def real_bases() -> Iterable[Base]:
        for entry in candidates:
            if n_used["real"] >= n_bases:
                return
            yield load_real_base(entry, bench_dir)

    for i, base in enumerate(_chain(real_bases(), renders)):
        try:
            items, arrays, sk = build_items_for_base(base, seed, faults, repo_metrics)
        except (FaultNotApplicableError, ValueError) as exc:
            # A real base that cannot be decomposed is replaced by the next candidate; a render
            # base is not replaceable, so its skip is what the manifest reports.
            skipped.append({"base_id": base.base_id, "fault_type": "*", "reason": str(exc)})
            print(f"[{i + 1}] {base.base_id}: base skipped ({exc})", flush=True)
            continue
        n_used[base.kind] += 1
        for it, a in zip(items, arrays, strict=True):
            path = arr_dir / f"{it['id']}.npy"
            np.save(path, a)
            it["array_path"] = str(path.relative_to(out_dir))
        all_items.extend(items)
        skipped.extend(sk)
        print(f"[{i + 1}] {base.base_id}: {len(items)} items ({time.time() - t0:.0f}s)", flush=True)
    if n_used["real"] < n_bases:
        raise ValueError(f"Only {n_used['real']} usable SDSS DEV galaxy bases, asked for {n_bases}")

    manifest = {
        "set_version": SET_VERSION,
        "seed": seed,
        "survey": SURVEY_ID,
        "bands": list(BAND_IDS),
        "flux_units": "nanomaggies per pixel",
        "pixel_scale_arcsec": PIXEL_SCALE,
        "cutout_px": STAMP_PX,
        "display": "forward_model.survey_cutout_to_rgb_u8(chw, 'sdss_dr17')",
        "fault_ladders": FAULT_LADDERS,
        "tolerances": {
            "colour_mag": TOL_COLOUR_MAG,
            "r50_frac": TOL_R50_FRAC,
            "sky_sigma_frac": TOL_SKY_SIGMA_FRAC,
            "flux_frac": TOL_FLUX_FRAC,
            "lag1_abs": 0.05,
            "star_fwhm_frac": 0.05,
        },
        "fault_targets": {k: sorted(v) for k, v in _TARGETS.items()},
        "render_dirs": [str(Path(p)) for p in render_dirs],
        "n_bases": n_used,
        "summary": summarise(all_items),
        "skipped": skipped,
        "items": all_items,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(_jsonable(manifest), indent=1), encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="Build a planted-fault calibration set")
    b.add_argument("--n-bases", type=int, default=40, help="Number of DEV real galaxy bases")
    b.add_argument("--out", type=Path, default=DEFAULT_OUT)
    b.add_argument("--seed", type=int, default=20261211)
    b.add_argument(
        "--render-dir",
        type=Path,
        action="append",
        default=None,
        help="Mode B render directory (repeatable). "
        f"Default: {DEFAULT_RENDER_DIR.relative_to(REPO_ROOT)}",
    )
    b.add_argument("--no-renders", action="store_true", help="Real bases only")
    b.add_argument(
        "--faults",
        nargs="+",
        default=list(DEFAULT_FAULTS),
        choices=FAULT_TYPES,
        help="Faults to plant (dust_removed is opt-in; see DEFAULT_FAULTS)",
    )
    b.add_argument(
        "--base-ids", nargs="+", default=None, help="Explicit DEV uids/objIDs (HOLDOUT refused)"
    )
    b.add_argument(
        "--repo-metrics", action="store_true", help="Also record quantitative_metrics cross-checks"
    )
    b.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if args.no_renders and args.render_dir:
        parser.error("--no-renders and --render-dir are contradictory")
    render_dirs = [] if args.no_renders else (args.render_dir or [DEFAULT_RENDER_DIR])
    manifest = build(
        out_dir=args.out,
        n_bases=args.n_bases,
        seed=args.seed,
        render_dirs=render_dirs,
        faults=args.faults,
        base_ids=args.base_ids,
        repo_metrics=args.repo_metrics,
        overwrite=args.overwrite,
    )
    print(json.dumps(_jsonable(manifest["summary"]), indent=1))
    print(f"{len(manifest['items'])} items, {len(manifest['skipped'])} skipped -> {args.out}")


if __name__ == "__main__":
    main()
