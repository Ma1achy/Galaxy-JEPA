#!/usr/bin/env python3
"""High-resolution realism critic: Claude lists what is wrong with a render, and why.

The blind judge (visual_judge.py) asks "which of these is synthetic?" of survey-size stamps and
is barely above chance on most planted faults (judge_sweep/v1). The critic asks a different
question of a different picture: one render shown large (survey pixels nearest-neighbour
upsampled so each is visible, plus automatic zoomed crops of the nucleus, an arm, the sky edge
and the brightest field star), beside matched real references at the same zoom, and a rubric of
physical expectations. It returns a structured issue list (region, category, what is wrong,
severity, likely cause, renderer subsystem and knob) and an overall realism score.

This module is the shared core: rubrics, image views and crops, the prompt and schema, response
parsing, and capped batch submission. Its two consumers are critic_calibration.py (recall on
planted faults, the upsampled blind re-run, S2 example critiques; $8 cap) and critic_matrix.py
(the element x instrument x morphology x scale critique matrix; $4 cap).

Scoring never uses another model: every issue carries a `category` from a frozen enum, and a
planted fault counts as found when its issue list holds that fault's category (FAULT_CATEGORIES,
fixed before any calibration response was read).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field
from scipy.ndimage import gaussian_filter, maximum_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop import judge_sweep as js  # noqa: E402
from tools.realism_loop import visual_judge as vj  # noqa: E402
from tools.realism_loop.forward_model import (  # noqa: E402
    encode_clean_rgb_png_bytes,
    survey_cutout_to_rgb_u8,
)

CRITIC_DIR = vj.BENCH_DIR / "critic"
MAX_LONG_EDGE = 1568  # above this the API downscales the image before the model sees it

# --------------------------------------------------------------------------- frozen vocabulary

SEVERITIES = ("minor", "moderate", "severe")

#: Issue categories. Directional where a fault has a direction, so a critic cannot score a planted
#: "too blue" by complaining about colour in general.
CATEGORIES: dict[str, str] = {
    "colour_too_blue": "the galaxy (or a component) is bluer overall than real objects of its kind",
    "colour_too_red": "the galaxy (or a component) is redder overall than real objects of its kind",
    "colour_gradient_wrong": "the radial/structural colour pattern is wrong (e.g. no red bulge)",
    "palette_or_stretch_wrong": "whole-image palette or display stretch differs from the survey",
    "too_compact": "light too concentrated or the galaxy too small for its type and references",
    "too_extended": "light too spread out or the galaxy too large/diffuse",
    "profile_shape_wrong": "light profile shape implausible (not size): edges, plateaus, breaks",
    "psf_too_sharp": "image (galaxy and stars alike) sharper than the instrument's seeing/PSF",
    "psf_too_soft": "image (galaxy and stars alike) blurrier than the instrument's seeing/PSF",
    "noise_too_clean": "sky noise weaker than the survey's, or absent; too smooth a background",
    "noise_correlated": "noise grain larger than one pixel: blotchy, smoothed or correlated noise",
    "noise_too_strong": "noise stronger than the survey's",
    "sky_background_wrong": "background level, gradient or flatness wrong",
    "blob_or_splat_texture": "smooth round blobs, overlapping Gaussian/splat discs, lumpy texture",
    "rendering_artefact": "seams, tiling, aliasing, banding, clipping or other computer artefacts",
    "star_too_sharp": "one or more stars sharper than the frame's PSF (other stars, the galaxy)",
    "star_too_soft": "one or more stars softer than the frame's PSF",
    "star_profile_wrong": "stellar profile shape wrong (hard edges, no wings, wrong rings/colour)",
    "field_stars_missing": "too few or no field stars for a real patch of sky at this depth",
    "field_too_crowded": "too many field stars or background objects",
    "background_galaxies_wrong": "background galaxies absent, cloned, wrong sizes/colours",
    "diffraction_spikes_wrong": "spike count, angle, length, width or chromatic structure wrong",
    "saturation_or_bleed_wrong": "saturation, bleed trails or halos wrong for the detector",
    "hii_regions_wrong": "HII regions/star-forming knots wrong (placement, sizes, colour, look)",
    "dust_wrong": "dust lanes/filaments wrong (placement, feathering, colour, contrast)",
    "diffuse_gas_wrong": "diffuse ionised gas wrong (missing, fog-like, wrong colour)",
    "arm_structure_wrong": "spiral arm geometry or texture wrong",
    "bulge_or_nucleus_wrong": "bulge or nucleus wrong (profile, colour, shape, nuclear source)",
    "bar_wrong": "bar wrong (shape, length, colour, lanes, connection to arms)",
    "outer_disc_wrong": "outer disc or truncation wrong",
    "tidal_features_wrong": "tidal tails, shells, bridges or debris wrong",
    "survey_artefact_wrong": "trails, ghosts, bleeds or cosmic rays wrong for the instrument",
    "other": "anything that fits none of the above",
}

SUBSYSTEMS: dict[str, str] = {
    "galaxy_structure": "morphology params: bulge/disc/arms/bar sizes, Sersic n, scale lengths",
    "stellar_populations_colour": "SEDs, ages/metallicities, colour gradients",
    "dust": "dust geometry, opacity, albedo, scattering",
    "star_formation_hii": "HII/star-forming knot placement, sizes, luminosity function",
    "gas_emission": "diffuse ionised gas, line emission channels",
    "splat_rendering": "splat count, kernel size/shape, LOD hierarchy, compositing",
    "psf_optics": "PSF model, seeing, Mode A telescope optics",
    "diffraction_spikes": "spike mode, strength, pupil geometry",
    "noise_detector": "detector noise model, sky noise, correlation, read noise",
    "sky_background": "sky level, cirrus, scattered light",
    "field_content": "field stars, deep field galaxies, companions",
    "survey_artefacts": "trails, ghosts, bleed, cosmic rays, star rings",
    "display_stretch_palette": "survey preset palette, Lupton Q, display gain",
    "forward_model_calibration": "flux calibration, resampling, survey forward model",
    "camera_framing": "camera zoom, inclination, cropping",
    "other": "anything else",
}

#: Planted fault -> the category that names it (strict: direction must match). Frozen before the
#: first calibration response was read; a change after that is post hoc and must be reported.
FAULT_CATEGORIES: dict[str, frozenset[str]] = {
    "colour_bluer": frozenset({"colour_too_blue"}),
    "colour_redder": frozenset({"colour_too_red"}),
    "compactness": frozenset({"too_compact"}),
    "psf_soft": frozenset({"psf_too_soft"}),
    "psf_sharp": frozenset({"psf_too_sharp"}),
    "noise_clean": frozenset({"noise_too_clean"}),
    "noise_texture": frozenset({"noise_correlated"}),
    "splat_blobs": frozenset({"blob_or_splat_texture"}),
    "star_oversharp": frozenset({"star_too_sharp"}),
    "stars_missing": frozenset({"field_stars_missing"}),
}
#: Lenient: the right family, either direction. Reported beside the strict rate, never instead.
FAULT_FAMILIES: dict[str, frozenset[str]] = {
    "colour_bluer": frozenset(
        {"colour_too_blue", "colour_too_red", "colour_gradient_wrong", "palette_or_stretch_wrong"}
    ),
    "compactness": frozenset({"too_compact", "too_extended", "profile_shape_wrong"}),
    "psf_soft": frozenset({"psf_too_sharp", "psf_too_soft"}),
    "noise_clean": frozenset(
        {"noise_too_clean", "noise_correlated", "noise_too_strong", "sky_background_wrong"}
    ),
    "splat_blobs": frozenset({"blob_or_splat_texture", "rendering_artefact"}),
    "star_oversharp": frozenset({"star_too_sharp", "star_too_soft", "star_profile_wrong"}),
    "stars_missing": frozenset({"field_stars_missing"}),
}
FAULT_FAMILIES["colour_redder"] = FAULT_FAMILIES["colour_bluer"]
FAULT_FAMILIES["psf_sharp"] = FAULT_FAMILIES["psf_soft"]
FAULT_FAMILIES["noise_texture"] = FAULT_FAMILIES["noise_clean"]

# --------------------------------------------------------------------------- rubrics


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Scene(_Strict):
    params: dict[str, Any] = {}
    obs: dict[str, Any] = {}
    camera: dict[str, Any] = {}  # patched onto the scale's camera, after the morphology's
    # Patched after `camera`, per morphology: framings that depend on the galaxy's size (the
    # outer-disc close-up's pan to the disc edge) cannot share one camera.
    camera_by_morphology: dict[str, dict[str, Any]] = {}
    obs_by_morphology: dict[str, dict[str, Any]] = {}  # patched after `obs`, as above
    # Overrides the scale's survey_view: an artefact lives in detector pixels, so its close-up is
    # a crop of the survey frame, not a zoomed native view.
    survey_view: bool | None = None


class Element(_Strict):
    label: str
    rubric: list[str] = Field(min_length=1)
    crops: list[str] = Field(min_length=1)
    matrix: bool = True
    morphologies: list[str] | None = None  # None: every morphology
    instruments: list[str] | None = None
    scales: list[str] | None = None
    scene: Scene = Scene()
    scene_by_scale: dict[str, Scene] = {}


class InstrumentSpec(_Strict):
    label: str
    survey_preset: str
    view: str
    optics: str
    band: str
    real_look: str


class BandSpec(_Strict):
    label: str
    supported: bool
    expectation: str


class MorphologySpec(_Strict):
    label: str
    preset: str
    expectation: str
    camera: dict[str, Any] = {}
    # Regional and close-up checkpoint cameras pan to a spiral-arm position; compact galaxies
    # need that pan pulled in or the frame shows empty sky.
    pan_factor: float = Field(default=1.0, ge=0)
    # Sampling weight: how often the matrix visits this value relative to its peers.
    weight: float = Field(default=1.0, gt=0)


class ScaleSpec(_Strict):
    label: str
    checkpoint: str
    camera: dict[str, Any] = {}
    survey_view: bool
    weight: float = Field(default=1.0, gt=0)


class Rubrics(_Strict):
    elements: dict[str, Element]
    instruments: dict[str, InstrumentSpec]
    bands: dict[str, BandSpec]
    morphologies: dict[str, MorphologySpec]
    scales: dict[str, ScaleSpec]

    def model_post_init(self, _ctx: Any) -> None:
        for name, el in self.elements.items():
            for crop in el.crops:
                if crop not in CROP_STRATEGIES:
                    raise ValueError(f"Element {name}: unknown crop {crop!r}")
            for attr, known in (
                ("morphologies", self.morphologies),
                ("instruments", self.instruments),
                ("scales", self.scales),
            ):
                if unknown := set(getattr(el, attr) or ()) - set(known):
                    raise ValueError(f"Element {name}: unknown {attr} {sorted(unknown)}")
            if unknown := set(el.scene_by_scale) - set(self.scales):
                raise ValueError(f"Element {name}: scene_by_scale names {sorted(unknown)}")
            for sc in (el.scene, *el.scene_by_scale.values()):
                for attr in ("camera_by_morphology", "obs_by_morphology"):
                    if unknown := set(getattr(sc, attr)) - set(self.morphologies):
                        raise ValueError(f"Element {name}: {attr} names {sorted(unknown)}")
        for name, inst in self.instruments.items():
            if inst.band not in self.bands:
                raise ValueError(f"Instrument {name}: unknown band {inst.band!r}")
            if not self.bands[inst.band].supported:
                raise ValueError(f"Instrument {name}: band {inst.band} is marked unsupported")


def critic_config(cfg: vj.JudgeConfig | None = None) -> vj.CriticConfig:
    cfg = cfg or vj.load_config()
    if cfg.critic is None:
        raise ValueError(f"{vj.CONFIG_PATH} has no critic: section")
    return cfg.critic


def load_rubrics(path: Path | None = None, cfg: vj.CriticConfig | None = None) -> Rubrics:
    path = path or REPO_ROOT / (cfg or critic_config()).rubrics
    return Rubrics.model_validate(yaml.safe_load(Path(path).read_text()))


# --------------------------------------------------------------------------- images and crops

#: Crop side as a fraction of the frame's long edge. 0.25 of a 256 px stamp is 64 survey px,
#: which at 12x fills the 768 px crop view; of a 1024 px display frame it is 256 px at 3x.
CROP_FRACTION = {"bar": 0.375, "spikes": 0.375, "tidal": 0.375, "artefact": 0.375}
DEFAULT_CROP_FRACTION = 0.25


def stretch(chw: np.ndarray, survey_id: str = js.SURVEY_ID) -> np.ndarray:
    """Calibrated pixels to display RGB through the judge's one stretch (visual_judge.present)."""
    return survey_cutout_to_rgb_u8(np.asarray(chw, dtype=np.float32), survey_id)


def png_bytes(rgb: np.ndarray) -> bytes:
    if max(rgb.shape[:2]) > MAX_LONG_EDGE:
        raise ValueError(f"{rgb.shape[:2]} exceeds {MAX_LONG_EDGE} px; the API would downscale it")
    return encode_clean_rgb_png_bytes(np.ascontiguousarray(rgb, dtype=np.uint8))


def fit(rgb: np.ndarray, target_px: int) -> np.ndarray:
    """Nearest-neighbour upsample by the largest integer factor that stays within target_px, so
    every source pixel becomes a visible square. Frames already larger are area-downsampled."""
    long_edge = max(rgb.shape[:2])
    if long_edge <= target_px:
        f = max(1, target_px // long_edge)
        return np.repeat(np.repeat(rgb, f, axis=0), f, axis=1)
    from PIL import Image

    h, w = rgb.shape[:2]
    s = target_px / long_edge
    img = Image.fromarray(rgb).resize((round(w * s), round(h * s)), Image.Resampling.BOX)
    return np.asarray(img)


def decode_png(data: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@dataclass(frozen=True)
class Window:
    y0: int
    x0: int
    size: int

    def contains(self, y: float, x: float) -> bool:
        return self.y0 <= y < self.y0 + self.size and self.x0 <= x < self.x0 + self.size

    def scaled(self, factor: float) -> Window:
        return Window(round(self.y0 * factor), round(self.x0 * factor), round(self.size * factor))


@dataclass
class Geometry:
    """What the crop finders know about a frame, measured from its display pixels only."""

    lum: np.ndarray
    redness: np.ndarray
    centre: tuple[int, int]
    r_edge: float
    bg: float
    noise: float
    s: float  # frame px per 1/256 of the long edge, so smoothing scales with the frame


def measure(rgb: np.ndarray) -> Geometry:
    img = rgb.astype(np.float64) / 255.0
    lum = img.mean(axis=-1)
    redness = (img[..., 0] - img[..., 2]) / np.maximum(img.sum(axis=-1), 1e-3)
    h, w = lum.shape
    s = max(1.0, max(h, w) / 256)
    b = max(4, min(h, w) // 16)
    border = np.concatenate(
        [lum[:b].ravel(), lum[-b:].ravel(), lum[:, :b].ravel(), lum[:, -b:].ravel()]
    )
    bg = float(np.median(border))
    noise = float(1.4826 * np.median(np.abs(border - bg))) or 1e-3
    smooth = gaussian_filter(lum, 4 * s)
    cy0, cy1, cx0, cx1 = h // 4, 3 * h // 4, w // 4, 3 * w // 4
    sub = smooth[cy0:cy1, cx0:cx1]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    centre = (cy0 + int(iy), cx0 + int(ix))
    # Galaxy edge: where the azimuthal median of the smoothed light falls to 8% of the way from
    # the sky to the peak. Display pixels are asinh-stretched, so this sits in the faint disc.
    yy, xx = np.indices(lum.shape)
    rr = np.hypot(yy - centre[0], xx - centre[1])
    peak = float(smooth[centre])
    thresh = bg + 0.08 * max(peak - bg, 1e-3)
    r_edge = 0.7 * max(h, w)
    for r in np.arange(2 * s, 0.7 * max(h, w), s):
        ring = (rr >= r) & (rr < r + 2 * s)
        if ring.any() and np.median(smooth[ring]) < thresh:
            r_edge = float(r)
            break
    r_edge = float(np.clip(r_edge, 0.08 * max(h, w), 0.7 * max(h, w)))
    return Geometry(lum, redness, centre, r_edge, bg, noise, s)


def _annulus(g: Geometry, lo: float, hi: float) -> np.ndarray:
    yy, xx = np.indices(g.lum.shape)
    rr = np.hypot(yy - g.centre[0], xx - g.centre[1])
    return (rr >= lo * g.r_edge) & (rr <= hi * g.r_edge)


def _argmax_in(score: np.ndarray, mask: np.ndarray) -> tuple[int, int] | None:
    if not mask.any():
        return None
    masked = np.where(mask, score, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return int(iy), int(ix)


def _along_brightest_angle(g: Geometry, radius: float, smooth_px: float) -> tuple[int, int]:
    sm = gaussian_filter(g.lum, smooth_px)
    h, w = g.lum.shape
    best, best_v = (g.centre[0], g.centre[1]), -np.inf
    for a in np.linspace(0, 2 * np.pi, 72, endpoint=False):
        y = g.centre[0] + radius * math.sin(a)
        x = g.centre[1] + radius * math.cos(a)
        if 0 <= y < h and 0 <= x < w:
            v = float(sm[int(y), int(x)])
            if v > best_v:
                best, best_v = (int(y), int(x)), v
    return best


def _star(g: Geometry) -> tuple[int, int] | None:
    """Brightest compact source away from the nucleus. Compact = a difference of Gaussians at a
    PSF-sized or a saturated-star-sized scale stands 8 robust sigma above that DoG's own noise
    (smoothing changes the noise, so the raw-pixel sigma would mis-set the bar); brightest = the
    lightly smoothed display value, because a saturated star has a flat core and a weaker DoG
    than a faint sharp one."""
    smooth = gaussian_filter(g.lum, g.s)
    compact = np.zeros(g.lum.shape, bool)
    for lo, hi in ((1, 4), (2, 8)):
        dog = gaussian_filter(g.lum, lo * g.s) - gaussian_filter(g.lum, hi * g.s)
        sigma = 1.4826 * float(np.median(np.abs(dog - np.median(dog)))) or 1e-4
        compact |= dog > 8 * sigma
    peaks = (smooth == maximum_filter(smooth, size=int(6 * g.s) | 1)) & compact
    peaks &= ~_annulus(g, 0.0, 0.15)
    return _argmax_in(smooth, peaks) if peaks.any() else None


def _sharpest_star(g: Geometry) -> tuple[int, int] | None:
    """Most compact point source away from the nucleus: the strongest PSF-scale DoG peak. Frozen
    as first used for the planted-fault calibration (every tier saw these crops), where it lands
    on the injected star whether that star is oversharp or matched."""
    dog = gaussian_filter(g.lum, g.s) - gaussian_filter(g.lum, 4 * g.s)
    sigma = 1.4826 * float(np.median(np.abs(dog - np.median(dog)))) or 1e-4
    peaks = (dog == maximum_filter(dog, size=int(6 * g.s) | 1)) & (dog > 8 * sigma)
    peaks &= ~_annulus(g, 0.0, 0.15)
    return _argmax_in(dog, peaks) if peaks.any() else None


def _centre(g: Geometry) -> tuple[int, int]:
    return g.centre


def _arm(g: Geometry) -> tuple[int, int] | None:
    hp = gaussian_filter(g.lum, 2 * g.s) - gaussian_filter(g.lum, 12 * g.s)
    return _argmax_in(gaussian_filter(hp, 4 * g.s), _annulus(g, 0.3, 0.8))


def _hii(g: Geometry) -> tuple[int, int] | None:
    knots = np.clip(g.lum - gaussian_filter(g.lum, 4 * g.s), 0, None)
    blue = np.clip(np.median(g.redness) - g.redness, 0, None) + 0.02
    return _argmax_in(gaussian_filter(knots * blue, 10 * g.s), _annulus(g, 0.2, 1.0))


def _dust(g: Geometry) -> tuple[int, int] | None:
    dark = np.clip(gaussian_filter(g.lum, 12 * g.s) - gaussian_filter(g.lum, 2 * g.s), 0, None)
    red = 1.0 + np.clip(g.redness - np.median(g.redness), 0, None)
    return _argmax_in(gaussian_filter(dark * red, 6 * g.s), _annulus(g, 0.1, 0.8))


def _background(g: Geometry, size: int) -> tuple[int, int]:
    sm = gaussian_filter(g.lum, 8 * g.s)
    h, w = sm.shape
    best, best_v = (size // 2, size // 2), np.inf
    step = max(1, size // 4)
    for y in range(size // 2, h - size // 2 + 1, step):
        for x in range(size // 2, w - size // 2 + 1, step):
            v = float(sm[y - size // 2 : y + size // 2, x - size // 2 : x + size // 2].mean())
            if v < best_v:
                best, best_v = (y, x), v
    return best


CROP_STRATEGIES: dict[str, str] = {
    "nucleus": "the nucleus and bulge",
    "bar": "the bar and its ends",
    "arm": "the strongest arm/disc structure at 0.3-0.8 of the galaxy radius",
    "hii": "the densest cluster of compact blue knots",
    "dust": "the darkest, reddest lane-like structure inside the disc",
    "outer_disc": "the outer disc near the galaxy's faint edge",
    "sky_edge": "the galaxy's edge straddling into the sky",
    "tidal": "the faint outskirts beyond the disc edge",
    "background": "the emptiest sky patch",
    "brightest_star": "the brightest point source away from the nucleus",
    # The label the calibration's prompts carried; kept byte-identical across tiers.
    "sharpest_star": "the brightest compact point source away from the nucleus",
    "spikes": "the brightest point source with room for its spikes",
    # Placed only through Frame.windows (critic_matrix.artefact_window), never by find_crop.
    "artefact": "the survey artefact overlay, located by differencing against a twin render",
}


def find_crop(rgb: np.ndarray, strategy: str, geometry: Geometry | None = None) -> Window | None:
    """A square crop window placed by `strategy` from the display pixels alone. None when the
    strategy finds nothing (e.g. no field star): a missing crop is reported, never invented."""
    if strategy not in CROP_STRATEGIES:
        raise ValueError(f"Unknown crop strategy {strategy!r}")
    if strategy == "artefact":
        raise ValueError("The artefact crop is placed by an imposed window, not from pixels")
    g = geometry or measure(rgb)
    h, w = g.lum.shape
    size = round(max(h, w) * CROP_FRACTION.get(strategy, DEFAULT_CROP_FRACTION))
    size = min(size, h, w)
    centre: tuple[int, int] | None
    if strategy in ("nucleus", "bar"):
        centre = _centre(g)
    elif strategy == "arm":
        centre = _arm(g)
    elif strategy == "hii":
        centre = _hii(g)
    elif strategy == "dust":
        centre = _dust(g)
    elif strategy == "outer_disc":
        centre = _along_brightest_angle(g, 0.85 * g.r_edge, 6 * g.s)
    elif strategy == "sky_edge":
        centre = _along_brightest_angle(g, g.r_edge, 6 * g.s)
    elif strategy == "tidal":
        centre = _along_brightest_angle(g, 1.4 * g.r_edge, 8 * g.s)
    elif strategy == "background":
        centre = _background(g, size)
    elif strategy == "sharpest_star":
        centre = _sharpest_star(g)
    else:
        centre = _star(g)
    if centre is None:
        return None
    y0 = int(np.clip(centre[0] - size // 2, 0, h - size))
    x0 = int(np.clip(centre[1] - size // 2, 0, w - size))
    return Window(y0, x0, size)


@dataclass
class View:
    label: str  # what the model is told, e.g. "R2 - crop: nucleus"
    png: bytes
    window: Window | None = None  # in the source frame's pixels; None = whole frame
    source: str = ""


@dataclass
class Frame:
    """One picture of the subject (a survey stamp, a native display frame) and its crops."""

    name: str  # "R" for the render, "N" for a native frame, "A".."D" for references
    rgb: np.ndarray
    note: str  # provenance the model is told: instrument, pixel scale, upsampling, caveats
    crops: Sequence[str] = ()
    whole_px: int = 1024
    crop_px: int = 768
    windows: dict[str, Window] | None = None  # imposed windows (aligned frames share them)
    missing: list[str] = field(default_factory=list)

    def views(self) -> list[View]:
        out = [View(f"{self.name}0 - whole frame", png_bytes(fit(self.rgb, self.whole_px)))]
        g = measure(self.rgb) if self.windows is None else None
        placed: list[Window] = []
        for strategy in self.crops:
            win = (
                self.windows.get(strategy)
                if self.windows is not None
                else find_crop(self.rgb, strategy, g)
            )
            if win is None:
                self.missing.append(strategy)
                continue
            # Two finders landing on one spot (a star on the nucleus) would show the same pixels
            # twice; the second is dropped and reported as missing.
            if any(
                abs(win.y0 - p.y0) < p.size / 2 and abs(win.x0 - p.x0) < p.size / 2 for p in placed
            ):
                self.missing.append(f"{strategy} (same place as an earlier crop)")
                continue
            placed.append(win)
            pix = self.rgb[win.y0 : win.y0 + win.size, win.x0 : win.x0 + win.size]
            factor = max(1, self.crop_px // win.size)
            out.append(
                View(
                    f"{self.name}{len(out)} - crop: {CROP_STRATEGIES[strategy]} "
                    f"({win.size} px square at x={win.x0}, y={win.y0}, shown at {factor}x)",
                    png_bytes(fit(pix, self.crop_px)),
                    win,
                    strategy,
                )
            )
        return out

    def window_map(self) -> dict[str, Window]:
        """Where this frame's crops landed, so an aligned frame can show the same sky."""
        g = measure(self.rgb)
        return {s: w for s in self.crops if (w := find_crop(self.rgb, s, g)) is not None}


def _image_block(png: bytes) -> dict:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(png).decode("ascii"),
        },
    }


# --------------------------------------------------------------------------- prompt and schema

SYSTEM_PROMPT = """\
You are a professional observational astronomer and imaging scientist reviewing the output of a \
procedural galaxy renderer. Your job is to find what makes a render look unlike real data, \
describe it precisely, and point the renderer's developers at the cause. You are not asked \
whether the image is synthetic; assume it is a render, and look for problems.

You will see the render as a whole frame and as zoomed crops. Survey stamps are shown with \
nearest-neighbour upsampling, so each square block is one detector pixel: judge noise grain, \
PSF size and texture at that pixel level. You may also see the renderer's native high-resolution \
frame, and real reference images from the same or a similar instrument, displayed through the \
same stretch where possible. Real data have their own imperfections; the references show what \
those look like, so do not report as a fault something the references share.

Use the rubric you are given as a checklist of physical expectations. For each problem you can \
actually see:
- view: the label of the image where it is clearest (e.g. "R2");
- region: where in that image (e.g. "north-west arm, 0.6 of the radius");
- category: the one category that names it best (definitions below; pick the direction that \
matches what you see, e.g. too blue versus too red);
- what: what is wrong, concretely, compared with real data or the references;
- severity: minor (only on close inspection), moderate (noticeable to an expert), severe \
(obvious at a glance);
- likely_cause: the physical or pipeline cause you suspect;
- subsystem and knob: the renderer subsystem and the parameter or setting to look at.

Report only what you can see. An empty issue list is a valid answer for a convincing image; do \
not pad the list, and do not repeat one problem under several categories. Order issues from most \
to least severe. Then give an overall realism score from 0 (obviously synthetic) to 10 \
(indistinguishable from real data of this instrument), with a short rationale.

Issue categories:
{categories}

Renderer subsystems:
{subsystems}

Respond only with JSON matching the required schema."""


def system_prompt() -> str:
    cats = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
    subs = "\n".join(f"- {k}: {v}" for k, v in SUBSYSTEMS.items())
    return SYSTEM_PROMPT.format(categories=cats, subsystems=subs)


OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "view": {"type": "string"},
                    "region": {"type": "string"},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "what": {"type": "string"},
                    "severity": {"type": "string", "enum": list(SEVERITIES)},
                    "likely_cause": {"type": "string"},
                    "subsystem": {"type": "string", "enum": list(SUBSYSTEMS)},
                    "knob": {"type": "string"},
                },
                "required": [
                    "view",
                    "region",
                    "category",
                    "what",
                    "severity",
                    "likely_cause",
                    "subsystem",
                    "knob",
                ],
                "additionalProperties": False,
            },
        },
        "overall_score": {"type": "number"},
        "overall_rationale": {"type": "string"},
    },
    "required": ["issues", "overall_score", "overall_rationale"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Brief:
    """What the critic is asked to look at: one element's rubric in one instrument, band,
    morphology and scale context. Built from the rubrics YAML."""

    element: str
    instrument: str | None = None
    morphology: str | None = None
    scale: str | None = None


def brief_text(brief: Brief, rubrics: Rubrics, extra: str = "") -> str:
    el = rubrics.elements[brief.element]
    lines = [f"Focus element: {el.label}."]
    if brief.instrument:
        inst = rubrics.instruments[brief.instrument]
        band = rubrics.bands[inst.band]
        lines += [
            f"Instrument and palette: {inst.label}. What real data from it look like: "
            f"{inst.real_look}",
            f"Band: {band.label}. {band.expectation}",
        ]
    if brief.morphology:
        morph = rubrics.morphologies[brief.morphology]
        lines.append(f"Intended morphology: {morph.label}. {morph.expectation}")
    if brief.scale:
        lines.append(f"Scale: {rubrics.scales[brief.scale].label}.")
    lines.append("Rubric for this element (physical expectations to check):")
    lines += [f"- {item}" for item in el.rubric]
    lines.append(
        "Concentrate on this element, but also report any severe problem elsewhere in the frame."
    )
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def user_content(brief: str, render: Sequence[Frame], references: Sequence[Frame]) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": brief}]
    for frame in render:
        content.append({"type": "text", "text": f"RENDER ({frame.name}): {frame.note}"})
        for v in frame.views():
            content += [{"type": "text", "text": v.label}, _image_block(v.png)]
        if frame.missing:
            content.append(
                {"type": "text", "text": f"No crop shown for: {', '.join(frame.missing)}."}
            )
    if references:
        content.append({"type": "text", "text": "REAL REFERENCES (not renders):"})
    for frame in references:
        content.append({"type": "text", "text": f"Reference {frame.name}: {frame.note}"})
        for v in frame.views():
            content += [{"type": "text", "text": v.label}, _image_block(v.png)]
    content.append(
        {"type": "text", "text": "List the render's issues and give its overall realism score."}
    )
    return content


def request_params(content: list[dict], model: str, effort: str, max_tokens: int) -> dict[str, Any]:
    """Messages API params for one critique. No temperature, no prefill and no thinking field:
    thinking is adaptive on every 5.5 model and effort is the control."""
    return {
        "model": model,
        "max_tokens": max_tokens,
        "system": [
            {"type": "text", "text": system_prompt(), "cache_control": {"type": "ephemeral"}}
        ],
        "messages": [{"role": "user", "content": content}],
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
        },
    }


def n_images(params: dict) -> int:
    return sum(b["type"] == "image" for m in params["messages"] for b in m["content"])


# --------------------------------------------------------------------------- responses


def parse_critique(message: Any) -> dict:
    """Outcome first (refusal, truncation, invalid), then the validated issue list."""
    stop = vj._get(message, "stop_reason")
    record: dict[str, Any] = {"stop_reason": stop, "served_by": vj._get(message, "model")}
    if stop == "refusal":
        record["outcome"] = "refusal"
        return record
    if stop == "max_tokens":
        record["outcome"] = "truncated"
        return record
    blocks = vj._get(message, "content") or []
    text = next((vj._get(b, "text") for b in blocks if vj._get(b, "type") == "text"), None)
    record["thinking_blocks"] = sum(vj._get(b, "type") == "thinking" for b in blocks)
    try:
        body = json.loads(text or "")
        issues = list(body["issues"])
        score = float(body["overall_score"])
        rationale = str(body["overall_rationale"])
        for it in issues:
            if (
                it["category"] not in CATEGORIES
                or it["severity"] not in SEVERITIES
                or it["subsystem"] not in SUBSYSTEMS
            ):
                raise ValueError(f"Out-of-vocabulary issue {it}")
    except (ValueError, KeyError, TypeError):
        record.update(outcome="invalid", raw_text=text)
        return record
    if not 0.0 <= score <= 10.0:
        record.update(outcome="invalid", raw_text=text)
        return record
    record.update(outcome="ok", issues=issues, overall_score=score, overall_rationale=rationale)
    return record


def parse_by_id(message: Any, custom_id: str) -> dict:
    """The parser follows the request's kind, read off its custom id, so a batch resumed by any
    subcommand is parsed as what it was submitted as: blind odd-one-out grids by the visual
    judge's parser, everything else as a critique."""
    if custom_id.startswith(BLIND_PREFIX):
        return vj.parse_response(message, js.K)
    return parse_critique(message)


BLIND_PREFIX = "blindx4-"


def categories_found(record: dict, min_severity: str = "minor") -> set[str]:
    floor = SEVERITIES.index(min_severity)
    return {
        it["category"]
        for it in record.get("issues", [])
        if SEVERITIES.index(it["severity"]) >= floor
    }


# --------------------------------------------------------------------------- capped batches


@dataclass(frozen=True)
class Request:
    custom_id: str  # unique per (model, item) in a ledger; the ledger claims on it
    model: str
    params: dict


def count_input_tokens(client: Any, req: Request) -> int:
    """count_tokens (free) on one request, padded 10% + 64 so it bounds same-shaped requests."""
    p = req.params
    counted = client.messages.count_tokens(
        model=req.model,
        system=p["system"],
        messages=p["messages"],
        output_config=p["output_config"],
    )
    return int(int(vj._get(counted, "input_tokens")) * 1.1) + 64


def run_batches(
    client: Any,
    ledger: js.Ledger,
    requests: Sequence[Request],
    cfg: vj.JudgeConfig,
    results_path: Path,
    *,
    chunk: int = 40,
    poll_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict]:
    """Submit every unclaimed request in capped chunks, then collect, parse and book cost.

    The judge sweep's protocol: a batch cannot be stopped once submitted, so each chunk reserves
    its worst case (counted input of the largest request in it, plus max_tokens of output, at
    batch prices) and is refused before the API call if spent + reserved + that would cross the
    cap. Chunks are submitted while they fit, so batches run concurrently; when the next does not
    fit, the oldest open batch is collected (turning its reservation into actual spend) and the
    chunk is retried; with nothing left to collect it is refused. Batch ids reach the ledger
    before polling, so an interrupted run resumes."""
    out: list[dict] = []
    for entry in [b for b in ledger.batches if not b["collected"]]:
        print(f"  resuming {entry['batch_id']} ({entry['model']})")
        out += _collect(client, ledger, entry, cfg, results_path, poll_s, sleep)
    chunks: list[list[Request]] = []
    by_model: dict[str, list[Request]] = {}
    for r in requests:
        if r.custom_id not in ledger.claimed(r.model):
            by_model.setdefault(r.model, []).append(r)
    for pending in by_model.values():
        chunks += [pending[i : i + chunk] for i in range(0, len(pending), chunk)]
    token_cache: dict[tuple[str, int], int] = {}
    open_entries: list[dict] = []
    for part in chunks:
        model = part[0].model
        spec = cfg.models[model]
        biggest = max(part, key=lambda r: (n_images(r.params), len(json.dumps(r.params))))
        key = (model, n_images(biggest.params))
        if key not in token_cache:
            token_cache[key] = count_input_tokens(client, biggest)
        max_tokens = max(r.params["max_tokens"] for r in part)
        worst = js.worst_case_usd(len(part), token_cache[key], max_tokens, spec)
        while ledger.spent + ledger.reserved + worst > ledger.cap and open_entries:
            out += _collect(client, ledger, open_entries.pop(0), cfg, results_path, poll_s, sleep)
        if ledger.spent + ledger.reserved + worst > ledger.cap:
            raise js.CapExceeded(
                f"REFUSED: {model} batch of {len(part)} could cost ${worst:.3f}; spent "
                f"${ledger.spent:.3f} + reserved ${ledger.reserved:.3f} + that > cap "
                f"${ledger.cap:.2f}"
            )
        batch = client.messages.batches.create(
            requests=[{"custom_id": r.custom_id, "params": r.params} for r in part]
        )
        entry = {
            "batch_id": vj._get(batch, "id"),
            "model": model,
            "trial_ids": [r.custom_id for r in part],
            "max_tokens": max_tokens,
            "input_tokens_est": token_cache[key],
            "reserved_usd": worst,
            "collected": False,
            "spent_usd": 0.0,
            "submitted_at": time.time(),
        }
        ledger.batches.append(entry)
        ledger.save()
        open_entries.append(entry)
        print(f"  submitted {entry['batch_id']} {model}: {len(part)}, reserved ${worst:.3f}")
    for entry in open_entries:
        out += _collect(client, ledger, entry, cfg, results_path, poll_s, sleep)
    return out


def _collect(
    client: Any,
    ledger: js.Ledger,
    entry: dict,
    cfg: vj.JudgeConfig,
    results_path: Path,
    poll_s: float,
    sleep: Callable[[float], None],
) -> list[dict]:
    spec = cfg.models[entry["model"]]
    batch = client.messages.batches.retrieve(entry["batch_id"])
    while vj._get(batch, "processing_status") != "ended":
        sleep(poll_s)
        batch = client.messages.batches.retrieve(entry["batch_id"])
    got: dict[str, dict] = {}
    for item in client.messages.batches.results(entry["batch_id"]):
        result = vj._get(item, "result")
        kind = vj._get(result, "type")
        if kind == "succeeded":
            message = vj._get(result, "message")
            record = parse_by_id(message, vj._get(item, "custom_id"))
            record["usage"] = vj.usage_dict(vj._get(message, "usage"))
            record["cost_usd"] = vj.cost_usd(record["usage"], spec, batch=True)
        else:
            record = {"outcome": f"batch_{kind}", "error": str(vj._get(result, "error"))[:500]}
        got[vj._get(item, "custom_id")] = record
    records = [
        {
            "model": entry["model"],
            "custom_id": cid,
            "batch_id": entry["batch_id"],
            "max_tokens": entry["max_tokens"],
            **got.get(cid, {"outcome": "batch_missing"}),
        }
        for cid in entry["trial_ids"]
    ]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a") as fh:
        for r in records:
            fh.write(json.dumps(r, default=str) + "\n")
    entry["collected"] = True
    entry["spent_usd"] = sum(r.get("cost_usd", 0.0) for r in records)
    ledger.save()
    outcomes = Counter(r["outcome"] for r in records)
    print(
        f"  collected {entry['batch_id']} {entry['model']}: {dict(outcomes)} "
        f"${entry['spent_usd']:.4f} (total spent ${ledger.spent:.4f})"
    )
    return records


def load_results(path: Path) -> dict[tuple[str, str], dict]:
    """Latest record per (model, custom_id)."""
    out: dict[tuple[str, str], dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            out[(r["model"], r["custom_id"])] = r
    return out


def format_critique(record: dict) -> str:
    """A critique as readable markdown, for reports."""
    if record.get("outcome") != "ok":
        return f"_{record.get('outcome')}_"
    lines = [f"**Score {record['overall_score']:.1f}/10.** {record['overall_rationale']}", ""]
    for it in record["issues"]:
        lines.append(
            f"- **{it['severity']} / {it['category']}** ({it['view']}, {it['region']}): "
            f"{it['what']} _Cause:_ {it['likely_cause']} _Look at:_ {it['subsystem']} / "
            f"{it['knob']}"
        )
    if not record["issues"]:
        lines.append("- (no issues reported)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- any render

STAMP_NOTE = (
    "{survey} survey stamp, {scale} arcsec/px, {px} x {px} px, displayed with the survey's "
    "Lupton asinh stretch; the whole frame and crops are nearest-neighbour upsampled, so each "
    "square block is one detector pixel."
)
NATIVE_NOTE = (
    "the renderer's native linear frame of the same sky BEFORE the survey forward model: no PSF "
    "and no noise (do not report those absences), same stretch at matched surface brightness; "
    "crops cover the same sky as the matching R crops."
)
DISPLAY_NOTE = (
    "the renderer's own display frame (webgpu_batch_render.mjs pngOutPath): its display tone map "
    "and idealised optics; judge structure and palette, not survey noise or PSF."
)
REFERENCE_NOTE = "real {survey} galaxy, same pixel scale, size and stretch as the render stamp."


def render_frames(
    stamp: np.ndarray,
    ccfg: vj.CriticConfig,
    crops: Sequence[str],
    *,
    survey_id: str = js.SURVEY_ID,
    pixel_scale_arcsec: float = 0.396,
    native: np.ndarray | None = None,
    display: np.ndarray | None = None,
) -> list[Frame]:
    """The render as the critic sees it: the survey stamp (R) with crops, optionally its native
    linear frame over the same sky (N, the same crop windows, flux per pixel rescaled to the
    stamp's pixel area so one stretch shows one surface brightness) and the renderer's display
    frame (D, whole only)."""
    px = stamp.shape[-1]
    frames = [
        Frame(
            "R",
            stretch(stamp, survey_id),
            STAMP_NOTE.format(survey=survey_id, scale=pixel_scale_arcsec, px=px),
            crops=crops,
            whole_px=ccfg.whole_px,
            crop_px=ccfg.crop_px,
        )
    ]
    if native is not None:
        scale = native.shape[-1] / px
        windows = frames[0].window_map()
        frames.append(
            Frame(
                "N",
                stretch(native * scale**2, survey_id),
                NATIVE_NOTE,
                crops=[s for s in ("nucleus", "arm") if s in windows],
                whole_px=ccfg.whole_px,
                crop_px=ccfg.crop_px,
                windows={s: w.scaled(scale) for s, w in windows.items()},
            )
        )
    if display is not None:
        frames.append(Frame("D", display, DISPLAY_NOTE, whole_px=ccfg.whole_px))
    return frames


def reference_stamp_frames(
    refs: Sequence[tuple[np.ndarray, str]], ccfg: vj.CriticConfig, survey_id: str = js.SURVEY_ID
) -> list[Frame]:
    """Real survey stamps through the same stretch, each with its sky-edge crop; the string is
    appended to the note (e.g. "the galaxy that conditioned the render")."""
    return [
        Frame(
            "ABCD"[i],
            stretch(chw, survey_id),
            REFERENCE_NOTE.format(survey=survey_id) + (f" {extra}" if extra else ""),
            crops=("sky_edge",),
            whole_px=ccfg.reference_px,
            crop_px=ccfg.crop_px,
        )
        for i, (chw, extra) in enumerate(refs)
    ]


def critique_render(
    client: Any,
    stamp: np.ndarray,
    out: Path,
    *,
    models: Sequence[str],
    cap: float,
    element: str = "survey_stamp",
    instrument: str = "sdss",
    morphology: str | None = None,
    native: np.ndarray | None = None,
    display: np.ndarray | None = None,
    references: Sequence[tuple[np.ndarray, str]] = (),
    name: str = "render",
    cfg: vj.JudgeConfig | None = None,
) -> list[dict]:
    """Critique one render (a calibrated (3, H, W) survey stamp) on the batch API under its own
    capped ledger in `out`. The custom id carries a hash of the request content, so a changed
    render is a new request and an unchanged one returns its stored critique; nothing returned
    at all is an error, never a silent no-op."""
    cfg = cfg or vj.load_config()
    ccfg = critic_config(cfg)
    rubrics = load_rubrics(cfg=ccfg)
    frames = render_frames(
        stamp, ccfg, rubrics.elements[element].crops, native=native, display=display
    )
    refs = reference_stamp_frames(references, ccfg)
    brief = Brief(element, instrument, morphology)
    content = user_content(brief_text(brief, rubrics), frames, refs)
    stem = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:20]
    requests = []
    for m in models:
        params = request_params(content, m, ccfg.effort[m], ccfg.max_tokens)
        digest = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
        tier = m.removeprefix("claude-").removesuffix("-5-5")
        requests.append(Request(f"adhoc-{tier}-{stem}-{digest}", m, params))
    out.mkdir(parents=True, exist_ok=True)
    ledger = js.Ledger.load(out / "ledger.json", cap)
    run_batches(client, ledger, requests, cfg, out / "results.jsonl")
    stored = load_results(out / "results.jsonl")
    records = [stored.get((r.model, r.custom_id)) for r in requests]
    if missing := [r.custom_id for r, rec in zip(requests, records, strict=True) if rec is None]:
        raise RuntimeError(f"No critique came back for {missing}")
    return [rec for rec in records if rec is not None]


def cmd_critique(args: Any) -> None:
    refs = []
    if args.refs:
        arrays, _, holdout, _ = js.comparison_pool()
        vj.assert_no_holdout(args.refs, holdout, "Critic references")
        refs = [(arrays[u], "") for u in args.refs]
    try:
        records = critique_render(
            vj.make_client(),
            np.load(args.stamp),
            args.out,
            models=args.models,
            cap=args.cap,
            element=args.element,
            instrument=args.instrument,
            morphology=args.morphology,
            native=np.load(args.native) if args.native else None,
            display=decode_png(Path(args.display).read_bytes()) if args.display else None,
            references=refs,
            name=Path(args.stamp).stem,
        )
    except js.CapExceeded as exc:
        print(f"\n!!! {exc}\n", file=sys.stderr)
        raise SystemExit(2) from exc
    for r in records:
        print(f"## {r['model']}\n\n{format_critique(r)}\n")


def main(argv: Sequence[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(
        description="High-resolution critic of one render. Calibration: critic_calibration.py; "
        "the critique matrix: critic_matrix.py."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("critique")
    p.add_argument("--stamp", type=Path, required=True, help="calibrated (3,H,W) survey .npy")
    p.add_argument("--native", type=Path, help="calibrated native (3,H',W') .npy, same sky")
    p.add_argument("--display", type=Path, help="renderer display PNG (pngOutPath)")
    p.add_argument("--refs", nargs="*", default=[], help="DEV pool uids as real references")
    p.add_argument("--element", default="survey_stamp")
    p.add_argument("--instrument", default="sdss")
    p.add_argument("--morphology", default=None)
    p.add_argument("--models", nargs="+", default=["claude-sonnet-5-5"])
    p.add_argument("--cap", type=float, default=0.5)
    p.add_argument("--out", type=Path, default=CRITIC_DIR / "adhoc")
    p.set_defaults(fn=cmd_critique)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
