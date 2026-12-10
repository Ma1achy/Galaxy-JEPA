#!/usr/bin/env python3
"""Mode B Multi-Survey Forward Model & Canonical Metadata-Stripped PNG Stretch Pipeline.

Implements Phase 3 of ``docs/realism_goal.md``:
1. Reads filter/instrument parameters from ``configs/bands/registry.yaml`` dynamically.
2. Builds oversampled 2D instrument PSFs *including* authentic spider-vane diffraction spikes
   (4-vane SDSS/DECaLS/HSC/HST+Airy, 6+2 hexagonal JWST NIRCam/MIRI, 6-vane Euclid/Roman,
   UV halo GALEX) normalized to sum(K) == 1.0.
3. Applies sub-pixel oversampled FFT PSF convolution -> WCS pixel-scale flux-conserving
   downsampling -> survey AB zero-point conversion -> sky pedestal -> Poisson source+sky shot
   noise + spatially correlated coadd/drizzle Gaussian sky noise -> CCD full-well saturation
   clamping & vertical charge-bleed trails.
4. Provides the SINGLE shared Lupton et al. (2004) asinh RGB stretch and raw metadata-stripped
   PNG encoder (``IHDR`` + ``IDAT`` + ``IEND`` chunks ONLY) used identically on real calibrated
   survey cutouts and Mode B forward-modelled renders so blind judges and CNNs cannot detect
   pipeline differences.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
import struct
from typing import Any
import zlib

import numpy as np
from scipy.ndimage import zoom as nd_zoom
from scipy.signal import fftconvolve
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BAND_REGISTRY_PATH = REPO_ROOT / "configs" / "bands" / "registry.yaml"


@dataclass(frozen=True)
class SurveyForwardProfile:
    """Declarative survey forward-model and shared Lupton stretch specification."""

    survey_id: str
    band_ids: tuple[str, ...]
    cutout_px: int
    pixel_scale_arcsec: float
    # Linear conversion from canonical nanomaggies (AB ZP = 22.5) per (0.396")^2 reference area
    # to the survey's native calibrated pixel flux units (after pixel-area scaling).
    nmgy_to_survey_unit: tuple[float, ...]
    sky_pedestal: tuple[float, ...]
    sky_sigma: tuple[float, ...]
    target_lag1_r: float
    shot_gain_e_per_unit: float
    spider_type: str  # "4vane_0deg" | "4vane_45deg" | "4vane_45deg_airy" | "jwst_6plus2" | "6vane_euclid" | "uv_halo"
    moffat_beta: float
    spike_energy_frac: float
    ccd_full_well: float | None
    ccd_bleed_decay: float
    # Canonical Lupton (2004) RGB stretch shared identically between real cutouts & Mode B renders
    rgb_mapping: str  # "210" | "galex_2band" | "jwst_2band" | "wise_2band" | "hst_2band"
    lupton_scales: tuple[float, float, float]
    lupton_alpha: float
    lupton_q: float
    subtract_corner_sky: bool = True
    adaptive_non_nmgy_norm: bool = False


# Calibrated against empirical DEV corner noise, lag-1 correlation, and AB zero points
SURVEY_PROFILES: dict[str, SurveyForwardProfile] = {
    "sdss_dr17": SurveyForwardProfile(
        survey_id="sdss_dr17",
        band_ids=("sdss.g", "sdss.r", "sdss.i"),
        cutout_px=256,
        pixel_scale_arcsec=0.396,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.00068, 0.00107, 0.00183),
        sky_sigma=(0.01607, 0.02608, 0.04383),
        target_lag1_r=0.017,
        shot_gain_e_per_unit=1150.0,
        spider_type="4vane_0deg",
        moffat_beta=3.0,
        spike_energy_frac=0.022,
        ccd_full_well=165.0,
        ccd_bleed_decay=0.84,
        rgb_mapping="210",
        lupton_scales=(0.74, 1.00, 1.42),
        lupton_alpha=8.5,
        lupton_q=8.0,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=False,
    ),
    "decals_dr10": SurveyForwardProfile(
        survey_id="decals_dr10",
        band_ids=("decals.g", "decals.r", "decals.z"),
        cutout_px=256,
        pixel_scale_arcsec=0.262,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.00030, 0.00058, 0.00105),
        sky_sigma=(0.00117, 0.00212, 0.00587),
        target_lag1_r=0.553,
        shot_gain_e_per_unit=950.0,
        spider_type="4vane_45deg",
        moffat_beta=2.5,
        spike_energy_frac=0.025,
        ccd_full_well=220.0,
        ccd_bleed_decay=0.86,
        rgb_mapping="210",
        lupton_scales=(0.64, 1.00, 1.46),
        lupton_alpha=14.0,
        lupton_q=8.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=False,
    ),
    "hsc_dr2": SurveyForwardProfile(
        survey_id="hsc_dr2",
        band_ids=("hsc.g", "hsc.r", "hsc.i"),
        cutout_px=256,
        pixel_scale_arcsec=0.168,
        # HSC DR2 HiPS calibrated flux ~27.0 AB ZP (10^((27.0-22.5)/2.5) = 63.0957)
        nmgy_to_survey_unit=(63.1, 63.1, 63.1),
        sky_pedestal=(0.03784, 0.05222, 0.03654),
        sky_sigma=(0.02525, 0.03169, 0.03757),
        target_lag1_r=0.580,
        shot_gain_e_per_unit=60.0,
        spider_type="4vane_0deg",
        moffat_beta=2.6,
        spike_energy_frac=0.024,
        ccd_full_well=1800.0,
        ccd_bleed_decay=0.85,
        rgb_mapping="210",
        lupton_scales=(0.76, 1.00, 1.34),
        lupton_alpha=0.35,
        lupton_q=8.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=False,
    ),
    "galex_gr6_7": SurveyForwardProfile(
        survey_id="galex_gr6_7",
        band_ids=("galex.fuv", "galex.nuv"),
        cutout_px=128,
        pixel_scale_arcsec=1.500,
        # Exact GALEX AB ZPs: FUV=18.82, NUV=20.08 vs nMgy ZP=22.5 -> 10^((ZP-22.5)/2.5)
        nmgy_to_survey_unit=(0.03373, 0.10765),
        sky_pedestal=(0.00005, 0.00252),
        sky_sigma=(0.00022, 0.00109),
        target_lag1_r=0.387,
        shot_gain_e_per_unit=1200.0,
        spider_type="uv_halo",
        moffat_beta=2.2,
        spike_energy_frac=0.0,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="galex_2band",
        lupton_scales=(1.00, 1.18, 2.55),
        lupton_alpha=135.0,
        lupton_q=7.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=False,
    ),
    "euclid_q1_ero": SurveyForwardProfile(
        survey_id="euclid_q1_ero",
        band_ids=("euclid.vis", "euclid.nisp.y", "euclid.nisp.h"),
        cutout_px=256,
        pixel_scale_arcsec=0.100,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.0, 0.0, 0.0),
        sky_sigma=(0.0024, 0.0042, 0.0052),
        target_lag1_r=0.525,
        shot_gain_e_per_unit=800.0,
        spider_type="6vane_euclid",
        moffat_beta=3.2,
        spike_energy_frac=0.042,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="210",
        lupton_scales=(0.64, 0.90, 1.48),
        lupton_alpha=4.2,
        lupton_q=9.0,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
    "roman_wfi": SurveyForwardProfile(
        survey_id="roman_wfi",
        band_ids=("roman.wfi.f062", "roman.wfi.f129", "roman.wfi.f184"),
        cutout_px=256,
        pixel_scale_arcsec=0.110,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.0, 0.0, 0.0),
        sky_sigma=(0.0016, 0.0019, 0.0022),
        target_lag1_r=0.420,
        shot_gain_e_per_unit=1100.0,
        spider_type="6vane_euclid",
        moffat_beta=3.4,
        spike_energy_frac=0.045,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="210",
        lupton_scales=(0.72, 0.96, 1.36),
        lupton_alpha=12.0,
        lupton_q=9.0,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=False,
    ),
    "hst_archival": SurveyForwardProfile(
        survey_id="hst_archival",
        band_ids=("hst.wfc3.f438w", "hst.wfc3.f555w", "hst.acs.f814w"),
        cutout_px=256,
        pixel_scale_arcsec=0.050,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.0, 0.0, 0.0),
        sky_sigma=(0.0022, 0.0019, 0.0026),
        target_lag1_r=0.550,
        shot_gain_e_per_unit=1400.0,
        spider_type="4vane_45deg_airy",
        moffat_beta=3.5,
        spike_energy_frac=0.048,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="210",
        lupton_scales=(0.82, 1.00, 1.32),
        lupton_alpha=4.0,
        lupton_q=7.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
    "hst_phat": SurveyForwardProfile(
        survey_id="hst_phat",
        band_ids=("hst.wfc3.f336w", "hst.acs.f475w", "hst.acs.f814w"),
        cutout_px=256,
        pixel_scale_arcsec=0.050,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.0, 0.0, 0.0),
        sky_sigma=(0.0018, 0.0020, 0.0028),
        target_lag1_r=0.518,
        shot_gain_e_per_unit=1400.0,
        spider_type="4vane_45deg_airy",
        moffat_beta=3.5,
        spike_energy_frac=0.048,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="210",
        lupton_scales=(0.78, 1.00, 1.45),
        lupton_alpha=4.0,
        lupton_q=7.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
    "jwst_phangs": SurveyForwardProfile(
        survey_id="jwst_phangs",
        band_ids=("jwst.nircam.f200w", "jwst.miri.f770w"),
        cutout_px=256,
        pixel_scale_arcsec=0.063,
        nmgy_to_survey_unit=(1.0, 1.0),
        sky_pedestal=(0.0, 0.0),
        sky_sigma=(0.0015, 0.0030),
        target_lag1_r=0.540,
        shot_gain_e_per_unit=1800.0,
        spider_type="jwst_6plus2",
        moffat_beta=3.6,
        spike_energy_frac=0.062,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="jwst_2band",
        lupton_scales=(1.16, 0.96, 1.08),
        lupton_alpha=4.0,
        lupton_q=8.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
    "twomass_jhk": SurveyForwardProfile(
        survey_id="twomass_jhk",
        band_ids=("twomass.j", "twomass.h", "twomass.k"),
        cutout_px=256,
        pixel_scale_arcsec=1.000,
        nmgy_to_survey_unit=(1.0, 1.0, 1.0),
        sky_pedestal=(0.0, 0.0, 0.0),
        sky_sigma=(0.025, 0.035, 0.038),
        target_lag1_r=0.261,
        shot_gain_e_per_unit=240.0,
        spider_type="4vane_0deg",
        moffat_beta=2.8,
        spike_energy_frac=0.028,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="210",
        lupton_scales=(0.88, 1.00, 1.15),
        lupton_alpha=4.0,
        lupton_q=7.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
    "unwise_w1w2": SurveyForwardProfile(
        survey_id="unwise_w1w2",
        band_ids=("wise.w1", "wise.w2"),
        cutout_px=256,
        pixel_scale_arcsec=2.750,
        nmgy_to_survey_unit=(1.0, 1.0),
        sky_pedestal=(0.0, 0.0),
        sky_sigma=(0.030, 0.045),
        target_lag1_r=0.727,
        shot_gain_e_per_unit=320.0,
        spider_type="4vane_45deg",
        moffat_beta=2.6,
        spike_energy_frac=0.034,
        ccd_full_well=None,
        ccd_bleed_decay=0.0,
        rgb_mapping="wise_2band",
        lupton_scales=(1.12, 1.00, 0.94),
        lupton_alpha=4.0,
        lupton_q=7.5,
        subtract_corner_sky=True,
        adaptive_non_nmgy_norm=True,
    ),
}


def load_band_specs(registry_path: Path = BAND_REGISTRY_PATH) -> dict[str, dict[str, Any]]:
    """Load declarative band specifications from ``configs/bands/registry.yaml``."""
    raw = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
    return dict(raw["bands"])


def build_instrument_psf_kernel(
    band_spec: dict[str, Any],
    grid_pixel_scale_arcsec: float,
    spider_type: str = "4vane_0deg",
    moffat_beta: float = 3.0,
    spike_energy_frac: float = 0.03,
    max_half_px: int = 48,
) -> np.ndarray:
    """Build a flux-normalised 2D PSF kernel on ``grid_pixel_scale_arcsec`` including spider spikes.

    Includes:
    - Isotropic Moffat core + extended seeing/scattering wings matched to ``typical_psf_fwhm_arcsec``.
    - Telescope pupil spider-vane diffraction rays (angles, count, and wavelength-scaled Airy
      modulation ``sinc^2`` along each vane) as part of the instrument PSF itself.
    """
    fwhm_arcsec = float(band_spec["typical_psf_fwhm_arcsec"])
    lam_um = float(band_spec["effective_wavelength_um"])
    fwhm_px = max(fwhm_arcsec / max(grid_pixel_scale_arcsec, 1e-5), 0.85)

    # Half-size covers both Moffat wings and diffraction spikes out to >= 14x FWHM
    half = int(min(max(round(fwhm_px * 12.0), 15), max_half_px))
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    r = np.sqrt(r2 + 1e-12)

    # Moffat alpha so that 2 * alpha * sqrt(2^(1/beta) - 1) == fwhm_px
    denom = 2.0 * math.sqrt(max(2.0 ** (1.0 / moffat_beta) - 1.0, 1e-6))
    alpha = max(fwhm_px / denom, 0.45)
    core = (1.0 + r2 / (alpha * alpha)) ** (-moffat_beta)

    # Wide faint scattering aureole (Racine 1996 / Sandin 2014 extended PSF wings)
    alpha_wing = alpha * 2.8
    aureole = (1.0 + r2 / (alpha_wing * alpha_wing)) ** (-1.85)
    psf_core = 0.92 * core / max(float(np.sum(core)), 1e-12) + 0.08 * aureole / max(float(np.sum(aureole)), 1e-12)

    if spider_type == "uv_halo" or spike_energy_frac <= 1e-6:
        psf = psf_core
        return (psf / np.sum(psf)).astype(np.float32)

    if spider_type == "4vane_0deg":
        angles_deg = [0.0, 90.0]
        weights = [1.0, 1.0]
    elif spider_type in ("4vane_45deg", "4vane_45deg_airy"):
        angles_deg = [45.0, 135.0]
        weights = [1.0, 1.0]
    elif spider_type == "6vane_euclid":
        angles_deg = [0.0, 60.0, 120.0]
        weights = [1.0, 1.0, 1.0]
    elif spider_type == "jwst_6plus2":
        # JWST 6 hexagonal primary spikes (30, 90, 150 deg lines) + weaker horizontal strut (0 deg)
        angles_deg = [30.0, 90.0, 150.0, 0.0]
        weights = [1.0, 1.0, 1.0, 0.32]
    else:
        angles_deg = [0.0, 90.0]
        weights = [1.0, 1.0]

    lam_scale = max(lam_um / 0.65, 0.45)
    vane_width_px = max(0.48 * math.sqrt(lam_scale), 0.38)
    spikes = np.zeros_like(r)
    for ang_deg, w_ang in zip(angles_deg, weights):
        th = math.radians(ang_deg)
        c_t, s_t = math.cos(th), math.sin(th)
        along = np.abs(xx * c_t + yy * s_t)
        perp = np.abs(-xx * s_t + yy * c_t)
        trans = np.exp(-0.5 * (perp / vane_width_px) ** 2)
        radial_decay = 1.0 / (1.0 + (along / max(fwhm_px * 1.15 * lam_scale, 0.8)) ** 2.15)
        # Mild physical Fraunhofer modulation along space-telescope diffraction spikes
        if spider_type in ("jwst_6plus2", "4vane_45deg_airy", "6vane_euclid"):
            mod = 0.78 + 0.22 * np.cos(along / max(1.35 * lam_scale, 0.6)) ** 2
        else:
            mod = 1.0
        spikes += w_ang * trans * radial_decay * mod

    if spider_type == "4vane_45deg_airy":
        r_airy = max(fwhm_px * 1.45, 1.2)
        airy_ring = np.exp(-0.5 * ((r - r_airy) / max(0.45 * fwhm_px, 0.5)) ** 2) * 0.15
        spikes += airy_ring

    spike_sum = float(np.sum(spikes))
    if spike_sum > 1e-12:
        spikes /= spike_sum
        psf = (1.0 - spike_energy_frac) * psf_core + spike_energy_frac * spikes
    else:
        psf = psf_core

    psf = np.maximum(psf, 0.0)
    psf /= float(np.sum(psf))
    return psf.astype(np.float32)


def _downsample_flux_conserving(img_hi: np.ndarray, out_px: int) -> np.ndarray:
    """Resample 2D high-res image onto (out_px, out_px) conserving integrated total flux."""
    h_in, w_in = img_hi.shape
    if h_in == out_px and w_in == out_px:
        return img_hi.copy()
    # Exact integer block-sum fast path when h_in is a multiple of out_px
    if h_in % out_px == 0 and w_in % out_px == 0 and h_in >= out_px:
        fy = h_in // out_px
        fx = w_in // out_px
        return img_hi.reshape(out_px, fy, out_px, fx).sum(axis=(1, 3))
    total_before = float(np.sum(img_hi, dtype=np.float64))
    scale_y = out_px / float(h_in)
    scale_x = out_px / float(w_in)
    # Surface-brightness interpolation scaled by pixel-area ratio
    out = nd_zoom(img_hi, (scale_y, scale_x), order=1, prefilter=False) / max(scale_y * scale_x, 1e-8)
    total_after = float(np.sum(out, dtype=np.float64))
    if abs(total_before) > 1e-12 and abs(total_after) > 1e-12:
        out *= total_before / total_after
    return out.astype(np.float32)


def generate_correlated_sky_noise(
    rng: np.random.Generator,
    shape: tuple[int, int],
    sigma: float,
    target_lag1_r: float,
) -> np.ndarray:
    """Generate 2D zero-mean Gaussian sky noise with exact marginal ``sigma`` and ``target_lag1_r``."""
    white = rng.standard_normal(shape, dtype=np.float64)
    if sigma <= 0.0:
        return np.zeros(shape, dtype=np.float32)
    if target_lag1_r <= 0.03:
        return (white * sigma).astype(np.float32)

    r_clamped = min(max(target_lag1_r, 0.03), 0.97)

    # Solve exact discrete 1D Gaussian kernel lag-1 autocorrelation via fast bisection
    def _discrete_r1(sk: float) -> float:
        rad_t = max(int(math.ceil(sk * 4.5)), 3)
        idx = np.arange(-rad_t, rad_t + 1, dtype=np.float64)
        g = np.exp(-0.5 * (idx / sk) ** 2)
        g /= math.sqrt(float(np.sum(g * g)))
        return float(np.sum(g[:-1] * g[1:]))

    lo, hi = 0.25, 12.0
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        if _discrete_r1(mid) < r_clamped:
            lo = mid
        else:
            hi = mid
    sig_k = 0.5 * (lo + hi)
    rad = max(int(math.ceil(sig_k * 4.5)), 3)
    ax = np.arange(-rad, rad + 1, dtype=np.float64)
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    kern = np.exp(-0.5 * (xx * xx + yy * yy) / (sig_k * sig_k))
    l2_norm = math.sqrt(float(np.sum(kern * kern)))
    kern /= max(l2_norm, 1e-12)
    corr = fftconvolve(white, kern, mode="same")
    return (corr * sigma).astype(np.float32)


def apply_ccd_saturation_and_bleed(
    band_img: np.ndarray,
    full_well: float,
    bleed_decay: float = 0.85,
) -> np.ndarray:
    """Simulate CCD full-well charge clamping and vertical column bleeding along axis 0."""
    if not np.any(band_img > full_well):
        return band_img
    out = band_img.astype(np.float64).copy()
    h, w = out.shape
    sat_cols = np.where(np.any(out > full_well, axis=0))[0]
    for col in sat_cols:
        line = out[:, col]
        excess_peaks = np.where(line > full_well)[0]
        for y0 in excess_peaks:
            overflow = (line[y0] - full_well) * 0.48
            line[y0] = full_well
            # Charge spills symmetrically up and down the readout column
            for sign in (-1, 1):
                charge = overflow
                y = y0 + sign
                while 0 <= y < h and charge > 0.02 * full_well:
                    room = max(full_well - line[y], 0.0)
                    deposit = min(room, charge * (1.0 - bleed_decay) + 0.18 * full_well)
                    line[y] = min(full_well, line[y] + deposit)
                    charge = charge * bleed_decay - deposit * 0.35
                    y += sign
        out[:, col] = np.minimum(line, full_well)
    return out.astype(np.float32)


def apply_mode_b_forward_model(
    mode_a_chw: np.ndarray,
    mode_a_pixel_scale_arcsec: float,
    survey_id: str,
    rng: np.random.Generator | int | None = 0,
    registry_bands: dict[str, dict[str, Any]] | None = None,
) -> np.ndarray:
    """Pass a clean high-resolution Mode A linear render (C_in, H_hi, W_hi) in nMgy/px through
    a survey's Mode B forward model without modifying the input array.

    Returns calibrated ``(C_survey, cutout_px, cutout_px)`` float32 cutout in the survey's native space.
    """
    if survey_id not in SURVEY_PROFILES:
        raise KeyError(f"Unknown survey_id {survey_id!r}; known: {sorted(SURVEY_PROFILES)}")
    prof = SURVEY_PROFILES[survey_id]
    bands_db = registry_bands if registry_bands is not None else load_band_specs()
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    src = np.asarray(mode_a_chw, dtype=np.float32)
    if src.ndim != 3:
        raise ValueError(f"Expected 3D (C, H, W) Mode A array, got shape {src.shape}")

    n_bands = len(prof.band_ids)
    out_planes: list[np.ndarray] = []

    for b_idx, bid in enumerate(prof.band_ids):
        src_plane = src[min(b_idx, src.shape[0] - 1)].astype(np.float64, copy=True)
        bspec = bands_db[bid]

        # 1. Oversampled 2D instrument PSF (including spider-vane diffraction spikes) on Mode A grid
        psf_hi = build_instrument_psf_kernel(
            band_spec=bspec,
            grid_pixel_scale_arcsec=mode_a_pixel_scale_arcsec,
            spider_type=prof.spider_type,
            moffat_beta=prof.moffat_beta,
            spike_energy_frac=prof.spike_energy_frac,
        )
        blurred_hi = fftconvolve(np.maximum(src_plane, 0.0), psf_hi.astype(np.float64), mode="same")
        blurred_hi = np.maximum(blurred_hi, 0.0)

        # 2. Flux-conserving WCS resampling onto the survey's pixel grid
        resampled_nmgy = _downsample_flux_conserving(blurred_hi.astype(np.float32), prof.cutout_px)

        # 3. Survey zero-point unit conversion + sky pedestal
        unit_scale = prof.nmgy_to_survey_unit[b_idx]
        signal = resampled_nmgy.astype(np.float64) * unit_scale
        sky_ped = prof.sky_pedestal[b_idx]

        # 4. Source Poisson shot noise + spatially correlated coadd/drizzle sky noise:
        # In real Lanczos-3 / Drizzle / IMCOM coadds (`target_lag1_r > 0.05`), detector shot noise enters on
        # native exposures BEFORE resampling onto the coadd grid, so it shares the coadd correlation kernel
        # (eliminating unphysical 1-px salt-and-pepper white shot speckle on coadded galaxies!).
        shot_var = np.maximum(signal, 0.0) / max(prof.shot_gain_e_per_unit, 1.0)
        unit_corr_shot = generate_correlated_sky_noise(
            rng=gen,
            shape=(prof.cutout_px, prof.cutout_px),
            sigma=1.0,
            target_lag1_r=prof.target_lag1_r,
        ).astype(np.float64)
        shot_noise = unit_corr_shot * np.sqrt(shot_var)
        corr_sky_noise = generate_correlated_sky_noise(
            rng=gen,
            shape=(prof.cutout_px, prof.cutout_px),
            sigma=prof.sky_sigma[b_idx],
            target_lag1_r=prof.target_lag1_r,
        )
        observed = (signal + sky_ped + shot_noise + corr_sky_noise).astype(np.float32)

        # 5. CCD full-well saturation & vertical column bleed (for CCD surveys)
        if prof.ccd_full_well is not None:
            observed = apply_ccd_saturation_and_bleed(
                observed,
                full_well=prof.ccd_full_well,
                bleed_decay=prof.ccd_bleed_decay,
            )
        out_planes.append(observed)

    return np.stack(out_planes, axis=0).astype(np.float32)


def estimate_corner_sky(chw: np.ndarray) -> np.ndarray:
    """Estimate per-band sky background pedestal from the 4 outer corners of a cutout."""
    c, h, w = chw.shape
    k = max(min(20, h // 6, w // 6), 4)
    corners = np.concatenate(
        [
            chw[:, :k, :k].reshape(c, -1),
            chw[:, :k, -k:].reshape(c, -1),
            chw[:, -k:, :k].reshape(c, -1),
            chw[:, -k:, -k:].reshape(c, -1),
        ],
        axis=1,
    ).astype(np.float64)
    return np.median(corners, axis=1)


def survey_cutout_to_rgb_u8(
    chw_f32: np.ndarray,
    survey_id: str,
    target_size_px: int | None = None,
) -> np.ndarray:
    """Convert ANY calibrated cutout (real or Mode B render) to 8-bit sRGB via the IDENTICAL
    Lupton et al. (2004, PASP 116, 133) colour-preserving asinh stretch.
    """
    arr = np.asarray(chw_f32, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected (C, H, W) cutout, got {arr.shape}")

    prof = SURVEY_PROFILES.get(survey_id)
    c, h, w = arr.shape

    if prof is None or prof.subtract_corner_sky:
        sky = estimate_corner_sky(arr)
        sub = arr - sky[:, None, None]
    else:
        sub = arr.copy()

    mapping = prof.rgb_mapping if prof is not None else ("210" if c >= 3 else "jwst_2band")
    if mapping == "210" and c >= 3:
        r_ch, g_ch, b_ch = sub[2], sub[1], sub[0]
    elif mapping == "galex_2band" and c >= 2:
        fuv, nuv = sub[0], sub[1]
        r_ch = nuv
        g_ch = 0.65 * nuv + 0.35 * fuv
        b_ch = fuv
    elif mapping in ("jwst_2band", "wise_2band", "hst_2band") and c == 2:
        short_b, long_b = sub[0], sub[1]
        r_ch = long_b
        g_ch = 0.52 * long_b + 0.48 * short_b
        b_ch = short_b
    elif c == 1:
        r_ch = g_ch = b_ch = sub[0]
    else:
        r_ch, g_ch, b_ch = sub[-1], sub[c // 2], sub[0]

    scales = prof.lupton_scales if prof is not None else (1.0, 1.0, 1.0)
    q_val = prof.lupton_q if prof is not None else 8.0
    alpha = prof.lupton_alpha if prof is not None else 6.0

    # For archival non-nanomaggy units (ADU, MJy/sr, DN, e-/s), normalise by robust 99.2th percentile
    # identically on real cutouts and Mode B renders so dynamic range matches without manual tuning.
    if prof is None or prof.adaptive_non_nmgy_norm:
        lum_raw = (r_ch + g_ch + b_ch) / 3.0
        p_hi = float(np.percentile(lum_raw, 99.2))
        if p_hi > 1e-12:
            alpha = 1.65 / p_hi

    r_s = r_ch * scales[0]
    g_s = g_ch * scales[1]
    b_s = b_ch * scales[2]

    # Lupton et al. (2004) Eq. 5-8: preserve negative noise fluctuations slightly above black floor
    ped = 0.018 / max(alpha * q_val, 1e-6)
    r_p = np.maximum(r_s + ped, 0.0)
    g_p = np.maximum(g_s + ped, 0.0)
    b_p = np.maximum(b_s + ped, 0.0)

    inten = (r_p + g_p + b_p) / 3.0
    denom = np.maximum(inten, 1e-12)
    stretch = np.arcsinh(alpha * q_val * inten) / (q_val * denom)

    rgb = np.stack([r_p * stretch, g_p * stretch, b_p * stretch], axis=-1)
    # Smooth highlight roll-off preventing harsh flat channel clipping on bright star/bulge cores
    max_c = np.max(rgb, axis=-1, keepdims=True)
    over = max_c > 1.0
    if np.any(over):
        # Soft shoulder above 0.92 + natural core desaturation on saturated peaks
        mapped = rgb / np.power(1.0 + np.power(np.maximum(max_c, 1e-6), 3.2), 1.0 / 3.2)
        sat_mix = np.clip((max_c - 1.35) / (max_c + 2.5), 0.0, 0.75)
        rgb = mapped * (1.0 - sat_mix) + sat_mix * 1.0
    else:
        rgb = rgb / np.power(1.0 + np.power(np.maximum(max_c, 1e-6), 3.2), 1.0 / 3.2)

    rgb = np.clip(rgb, 0.0, 1.0)
    if target_size_px is not None and (h != target_size_px or w != target_size_px):
        sy = target_size_px / float(h)
        sx = target_size_px / float(w)
        rgb = np.clip(nd_zoom(rgb, (sy, sx, 1.0), order=1, prefilter=False), 0.0, 1.0)

    return np.round(rgb * 255.0).astype(np.uint8)


def encode_clean_rgb_png_bytes(rgb_u8: np.ndarray) -> bytes:
    """Write minimal specification-compliant PNG bytes with ONLY ``IHDR``, ``IDAT``, ``IEND``.

    Zero ``tEXt``, ``zTXt``, ``iTXt``, ``eXIf``, ``tIME``, ``pHYs``, ``gAMA``, ``sRGB``, or library
    version fingerprints can ever leak into blind judge tests.
    """
    arr = np.asarray(rgb_u8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) uint8 RGB image, got {arr.shape}")
    height, width, _ = arr.shape

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    # Filter byte 0 (None) prepended to each scanline; deterministic zlib level=6 compression
    raw_rows = b"".join(b"\x00" + arr[y].tobytes() for y in range(height))
    compressed = zlib.compress(raw_rows, level=6)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit truecolour RGB
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def inspect_png_chunks(png_bytes: bytes) -> list[str]:
    """Return ordered list of PNG chunk tags in ``png_bytes`` for strict metadata-stripping tests."""
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Not a valid PNG byte stream")
    pos = 8
    chunks: list[str] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        tag = png_bytes[pos + 4 : pos + 8].decode("ascii")
        chunks.append(tag)
        pos += 12 + length
    return chunks


def survey_cutout_to_clean_png_bytes(
    chw_f32: np.ndarray,
    survey_id: str,
    target_size_px: int | None = None,
) -> bytes:
    """Canonical pipeline turning a real cutout or Mode B render into metadata-free PNG bytes."""
    rgb_u8 = survey_cutout_to_rgb_u8(chw_f32, survey_id=survey_id, target_size_px=target_size_px)
    return encode_clean_rgb_png_bytes(rgb_u8)
