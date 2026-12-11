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


_FOURIER_PSF_CACHE: dict[tuple[Any, ...], np.ndarray] = {}


@dataclass(frozen=True)
class PupilOpticsSpec:
    """Physical telescope exit-pupil & detector specification for Fourier-optics PSF synthesis."""

    aperture_shape: str  # "circular" | "hexagonal_18"
    aperture_diameter_m: float
    focal_length_m: float
    pixel_size_um: float
    central_obstruction_ratio: float
    spider_vanes: tuple[tuple[float, float, float], ...]  # (angle_deg, width_frac, offset_frac)
    wavefront_rms_nm: float = 0.0
    seeing_fwhm_arcsec: float = 0.0
    filter_frac_bandwidth: float = 0.22


PUPIL_SPECS_BY_SPIDER: dict[str, PupilOpticsSpec] = {
    "4vane_0deg": PupilOpticsSpec(
        aperture_shape="circular",
        aperture_diameter_m=2.50,
        focal_length_m=12.50,
        pixel_size_um=24.0,
        central_obstruction_ratio=0.52,
        spider_vanes=((0.0, 0.014, 0.0), (90.0, 0.014, 0.0)),
        wavefront_rms_nm=50.0,
        seeing_fwhm_arcsec=1.20,
    ),
    "4vane_45deg": PupilOpticsSpec(
        aperture_shape="circular",
        aperture_diameter_m=4.00,
        focal_length_m=10.67,
        pixel_size_um=15.0,
        central_obstruction_ratio=0.38,
        spider_vanes=((45.0, 0.010, 0.0), (135.0, 0.010, 0.0)),
        wavefront_rms_nm=45.0,
        seeing_fwhm_arcsec=1.10,
    ),
    "4vane_45deg_airy": PupilOpticsSpec(
        aperture_shape="circular",
        aperture_diameter_m=2.40,
        focal_length_m=57.60,
        pixel_size_um=15.0,
        central_obstruction_ratio=0.33,
        spider_vanes=((45.0, 0.011, 0.0), (135.0, 0.011, 0.0)),
        wavefront_rms_nm=22.0,
        seeing_fwhm_arcsec=0.0,
    ),
    "6vane_euclid": PupilOpticsSpec(
        aperture_shape="circular",
        aperture_diameter_m=2.36,
        focal_length_m=18.60,
        pixel_size_um=10.0,
        central_obstruction_ratio=0.303,
        spider_vanes=(
            (-3.8, 0.0118, 0.13),
            (3.8, 0.0118, -0.13),
            (56.2, 0.0118, 0.13),
            (63.8, 0.0118, -0.13),
            (116.2, 0.0118, 0.13),
            (123.8, 0.0118, -0.13),
        ),
        wavefront_rms_nm=32.0,
        seeing_fwhm_arcsec=0.0,
    ),
    "jwst_6plus2": PupilOpticsSpec(
        aperture_shape="hexagonal_18",
        aperture_diameter_m=6.50,
        focal_length_m=131.40,
        pixel_size_um=18.0,
        central_obstruction_ratio=0.18,
        spider_vanes=((90.0, 0.015, 0.0), (30.0, 0.015, 0.0), (150.0, 0.015, 0.0)),
        wavefront_rms_nm=72.0,
        seeing_fwhm_arcsec=0.0,
    ),
    "uv_halo": PupilOpticsSpec(
        aperture_shape="circular",
        aperture_diameter_m=0.50,
        focal_length_m=3.00,
        pixel_size_um=22.0,
        central_obstruction_ratio=0.36,
        spider_vanes=(),
        wavefront_rms_nm=90.0,
        seeing_fwhm_arcsec=4.60,
    ),
}

_JWST_18_HEX_CENTRES: tuple[tuple[float, float], ...] = tuple(
    (q * 0.378 + s * 0.189, s * 0.86602540378 * 0.378)
    for q in range(-2, 3)
    for s in range(-2, 3)
    if 1 <= max(abs(q), abs(s), abs(q + s)) <= 2
)


def compute_fourier_pupil_psf(
    pupil_spec: PupilOpticsSpec,
    wavelength_um: float,
    angular_step_arcsec: float | None = None,
    grid_size: int = 256,
    num_sub_lambdas: int = 1,
) -> tuple[np.ndarray, float, float]:
    """Compute Fraunhofer Fourier-optics ``PSF(lambda) = |FFT(pupil(lambda))|^2`` (+ optional seeing OTF).

    Returns ``(psf_2d_normed, fwhm_arcsec, collecting_area_m2)``.
    """
    n = int(grid_size)
    d_m = max(float(pupil_spec.aperture_diameter_m), 1e-5)
    lam_ref_m = max(float(wavelength_um), 0.08) * 1e-6
    airy_arcsec = 1.028 * (lam_ref_m / d_m) * 206264.806247
    dtheta_arcsec = float(angular_step_arcsec) if angular_step_arcsec is not None else airy_arcsec / 4.5
    dtheta_rad = max(dtheta_arcsec, 1e-7) / 206264.806247

    bw = min(max(float(pupil_spec.filter_frac_bandwidth), 0.0), 0.45)
    if num_sub_lambdas <= 1 or bw <= 1e-5:
        sub_lams = [float(wavelength_um)]
        sub_weights = [1.0]
    else:
        us = np.linspace(-1.0, 1.0, int(num_sub_lambdas))
        ws = np.exp(-0.5 * (us * 1.45) ** 4)
        ws /= float(np.sum(ws))
        sub_lams = [max(float(wavelength_um) * (1.0 + 0.5 * bw * float(u)), 0.08) for u in us]
        sub_weights = [float(w) for w in ws]

    idx = np.arange(n, dtype=np.float64) - (n // 2)
    gy, gx = np.meshgrid(idx, idx, indexing="ij")
    r_max = 0.5 * d_m

    psf_acc = np.zeros((n, n), dtype=np.float64)
    area_m2_ref = 0.0

    for m_idx, (lam_um_m, w_m) in enumerate(zip(sub_lams, sub_weights)):
        lam_m = lam_um_m * 1e-6
        du_m = lam_m / (n * dtheta_rad)
        # Guard against Nyquist pupil wrap if requested angular step is coarser than 0.46 * lambda / D
        max_safe_du = (d_m / max(0.46 * n, 16.0))
        oversamp = 1
        if du_m < max_safe_du:
            oversamp = int(math.ceil(max_safe_du / max(du_m, 1e-12)))
        eff_dtheta_rad = dtheta_rad / oversamp
        eff_du_m = lam_m / (n * eff_dtheta_rad)

        ux = gx * eff_du_m
        uy = gy * eff_du_m
        nx = ux / r_max
        ny = uy / r_max
        r_norm = np.hypot(nx, ny)
        aa = max(eff_du_m / r_max, 1e-4)

        if pupil_spec.aperture_shape == "hexagonal_18":
            apothem = 0.5 * 0.378 * 0.968
            best_sd = np.full((n, n), 1e9, dtype=np.float64)
            for cx_h, cy_h in _JWST_18_HEX_CENTRES:
                ax_h = np.abs(nx - cx_h)
                ay_h = np.abs(ny - cy_h)
                sd_h = np.maximum(ay_h, 0.86602540378 * ax_h + 0.5 * ay_h) - apothem
                best_sd = np.minimum(best_sd, sd_h)
            t_cov = np.clip(0.5 - best_sd / aa, 0.0, 1.0)
            amp = np.sqrt(t_cov * t_cov * (3.0 - 2.0 * t_cov))
        else:
            t_out = np.clip(0.5 - (r_norm - 1.0) / aa, 0.0, 1.0)
            cov = t_out * t_out * (3.0 - 2.0 * t_out)
            eps = min(max(float(pupil_spec.central_obstruction_ratio), 0.0), 0.92)
            if eps > 1e-4:
                t_in = np.clip(0.5 - (eps - r_norm) / aa, 0.0, 1.0)
                cov *= t_in * t_in * (3.0 - 2.0 * t_in)
            amp = np.sqrt(np.clip(cov, 0.0, 1.0))

        for ang_deg, w_frac, off_frac in pupil_spec.spider_vanes:
            th = math.radians(ang_deg)
            ct, st = math.cos(th), math.sin(th)
            along = nx * ct + ny * st
            perp = -nx * st + ny * ct - off_frac
            half_w = max(w_frac, 0.002)
            # Exact sub-pixel box-overlap intensity transmission -> exact D^2 area conservation at any du_m!
            overlap = np.maximum(
                0.0,
                np.minimum(perp + 0.5 * aa, half_w) - np.maximum(perp - 0.5 * aa, -half_w),
            )
            vane_pass = np.sqrt(np.clip(1.0 - overlap / max(aa, 1e-6), 0.0, 1.0))
            if pupil_spec.aperture_shape == "hexagonal_18" and abs(ang_deg - 90.0) < 1.0:
                vane_pass = np.where(along < -0.05, 1.0, vane_pass)
            amp *= vane_pass

        if m_idx == len(sub_lams) // 2:
            area_m2_ref = float(np.sum(amp * amp) * (eff_du_m * eff_du_m))

        if pupil_spec.wavefront_rms_nm > 0.1:
            rms_um = pupil_spec.wavefront_rms_nm * 1e-3
            r2 = np.minimum(r_norm * r_norm, 1.0)
            phi = np.arctan2(ny, nx)
            opd_um = rms_um * (
                0.55 * math.sqrt(3.0) * (2.0 * r2 - 1.0)
                + 0.58 * math.sqrt(5.0) * (6.0 * r2 * r2 - 6.0 * r2 + 1.0)
                + 0.35 * math.sqrt(8.0) * r_norm * r2 * np.cos(3.0 * phi)
            )
            pupil_c = amp * np.exp((2j * math.pi / lam_um_m) * opd_um)
        else:
            pupil_c = amp.astype(np.complex128)

        field = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil_c)))
        psf_m = np.abs(field) ** 2

        if pupil_spec.seeing_fwhm_arcsec > 1e-4:
            # Kolmogorov atmospheric OTF: FWHM_atm(lambda) ~ lambda^(-1/5)
            fwhm_atm = pupil_spec.seeing_fwhm_arcsec * ((lam_um_m / 0.55) ** (-0.2))
            fwhm_px_eff = fwhm_atm / (dtheta_arcsec / oversamp)
            fx = np.fft.fftfreq(n) * n
            ky, kx = np.meshgrid(fx, fx, indexing="ij")
            kr = np.hypot(kx, ky)
            sigma_freq = n / (math.pi * max(fwhm_px_eff, 0.25))
            otf_atm = np.exp(-0.5 * (kr / max(sigma_freq, 1e-4)) ** (5.0 / 3.0))
            psf_m = np.maximum(np.real(np.fft.ifft2(np.fft.fft2(psf_m) * otf_atm)), 0.0)

        if oversamp > 1:
            # Block-bin oversampled centre region back onto requested dtheta_arcsec grid
            psf_m /= max(float(np.sum(psf_m)), 1e-18)
            psf_resamp = nd_zoom(psf_m, 1.0 / oversamp, order=1, prefilter=False)
            out_m = np.zeros((n, n), dtype=np.float64)
            mh, mw = psf_resamp.shape
            y0 = (n - mh) // 2
            x0 = (n - mw) // 2
            out_m[y0 : y0 + mh, x0 : x0 + mw] = np.maximum(psf_resamp, 0.0)
            psf_m = out_m

        s_m = float(np.sum(psf_m))
        if s_m > 1e-18:
            psf_acc += w_m * (psf_m / s_m)

    tot = float(np.sum(psf_acc))
    if tot > 1e-18:
        psf_acc /= tot

    # Measure sub-pixel radial FWHM in arcsec
    c = n // 2
    peak = float(psf_acc[c, c])
    fwhm_arcsec = 0.0
    if peak > 0:
        half_max = 0.5 * peak
        r_grid = np.hypot(gx, gy)
        max_b = min(c - 1, 96)
        prev_v = peak
        for b in range(1, max_b):
            mask = (r_grid >= b - 0.5) & (r_grid < b + 0.5)
            v = float(np.mean(psf_acc[mask])) if np.any(mask) else 0.0
            if v <= half_max:
                t_f = (prev_v - half_max) / max(prev_v - v, 1e-12)
                fwhm_arcsec = 2.0 * ((b - 1) + min(max(t_f, 0.0), 1.0)) * dtheta_arcsec
                break
            prev_v = v

    return psf_acc.astype(np.float32), fwhm_arcsec, area_m2_ref


def build_instrument_psf_kernel(
    band_spec: dict[str, Any],
    grid_pixel_scale_arcsec: float,
    spider_type: str = "4vane_0deg",
    moffat_beta: float = 3.0,
    spike_energy_frac: float = 0.03,
    max_half_px: int = 48,
) -> np.ndarray:
    """Build a flux-normalised 2D instrument PSF kernel via polychromatic Fraunhofer Fourier optics.

    Synthesises ``PSF(lambda) = |FFT(pupil(lambda))|^2`` integrated across 5 sub-wavelengths over the
    band's transmission profile (+ Kolmogorov seeing OTF matched to ``typical_psf_fwhm_arcsec`` and
    Racine/Sandin wide-angle scattering aureole), cached per ``(band, scale, spider_type)``.
    """
    fwhm_arcsec = float(band_spec["typical_psf_fwhm_arcsec"])
    lam_um = float(band_spec["effective_wavelength_um"])
    cache_key = (
        round(fwhm_arcsec, 5),
        round(lam_um, 5),
        round(float(grid_pixel_scale_arcsec), 5),
        spider_type,
        round(float(moffat_beta), 3),
        round(float(spike_energy_frac), 4),
        int(max_half_px),
    )
    cached = _FOURIER_PSF_CACHE.get(cache_key)
    if cached is not None:
        return cached

    fwhm_px = max(fwhm_arcsec / max(grid_pixel_scale_arcsec, 1e-5), 0.85)
    half = int(min(max(round(fwhm_px * 12.0), 15), max_half_px))
    base_pupil = PUPIL_SPECS_BY_SPIDER.get(spider_type, PUPIL_SPECS_BY_SPIDER["4vane_0deg"])

    # Match survey effective seeing/drizzle broadening to band_spec["typical_psf_fwhm_arcsec"]
    airy_only = 1.028 * ((lam_um * 1e-6) / base_pupil.aperture_diameter_m) * 206264.806247
    seeing_eff = math.sqrt(max(fwhm_arcsec * fwhm_arcsec - airy_only * airy_only, 0.0))
    eff_pupil = PupilOpticsSpec(
        aperture_shape=base_pupil.aperture_shape,
        aperture_diameter_m=base_pupil.aperture_diameter_m,
        focal_length_m=base_pupil.focal_length_m,
        pixel_size_um=base_pupil.pixel_size_um,
        central_obstruction_ratio=base_pupil.central_obstruction_ratio,
        spider_vanes=() if spike_energy_frac <= 1e-6 else base_pupil.spider_vanes,
        wavefront_rms_nm=base_pupil.wavefront_rms_nm,
        seeing_fwhm_arcsec=seeing_eff,
        filter_frac_bandwidth=base_pupil.filter_frac_bandwidth,
    )

    fft_n = 256 if half <= 64 else 512
    psf_full, _, _ = compute_fourier_pupil_psf(
        pupil_spec=eff_pupil,
        wavelength_um=lam_um,
        angular_step_arcsec=max(float(grid_pixel_scale_arcsec), 1e-4),
        grid_size=fft_n,
        num_sub_lambdas=5,
    )
    c = fft_n // 2
    crop = psf_full[c - half : c + half + 1, c - half : c + half + 1].astype(np.float64)

    # Wide faint scattering aureole (Racine 1996 / Sandin 2014 mirror microroughness wings)
    coords = np.arange(-half, half + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    r2 = xx * xx + yy * yy
    denom = 2.0 * math.sqrt(max(2.0 ** (1.0 / moffat_beta) - 1.0, 1e-6))
    alpha_wing = max(fwhm_px / denom, 0.45) * 2.8
    aureole = (1.0 + r2 / (alpha_wing * alpha_wing)) ** (-1.85)
    aureole /= max(float(np.sum(aureole)), 1e-12)
    crop /= max(float(np.sum(crop)), 1e-12)

    psf = np.maximum(0.94 * crop + 0.06 * aureole, 0.0)
    psf /= float(np.sum(psf))
    out = psf.astype(np.float32)
    _FOURIER_PSF_CACHE[cache_key] = out
    return out


def _downsample_flux_conserving(img_hi: np.ndarray, out_px: int) -> np.ndarray:
    """Resample 2D high-res image onto (out_px, out_px) on the same angular footprint, conserving integrated flux."""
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


def _integrate_detector_image(
    image: np.ndarray, out_px: int, input_scale_arcsec: float, output_scale_arcsec: float,
    *, preserve_congruent_response: bool = True, area_dtype: type = np.float32,
) -> np.ndarray:
    """Integrate cell flux onto a centred, axis-aligned detector footprint.

    Congruent fields keep the established calibrated sampling response. For
    different footprints, grids share their geometric centre. Areas outside the
    input have zero signal, and flux beyond the detector edge leaves the frame.
    Exact area integration accumulates in float64 before casting to area_dtype.
    """
    if not math.isfinite(input_scale_arcsec) or input_scale_arcsec <= 0.0:
        raise ValueError("Input pixel scale must be finite and positive")
    if not math.isfinite(output_scale_arcsec) or output_scale_arcsec <= 0.0:
        raise ValueError("Output pixel scale must be finite and positive")

    step = output_scale_arcsec / input_scale_arcsec
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("Detector pixel width on the input grid must be finite and positive")
    height, width = image.shape
    output_span = out_px * step
    if preserve_congruent_response and math.isclose(height, output_span) and math.isclose(width, output_span):
        # Congruent fields use the established calibrated sampling response.
        return _downsample_flux_conserving(image, out_px)

    def integrate_axis(samples: np.ndarray) -> np.ndarray:
        size = samples.shape[0]
        boundaries = np.clip((np.arange(out_px + 1) - out_px / 2) * step + size / 2, 0.0, size)
        index = boundaries.astype(np.intp)
        cumulative = np.concatenate(
            (np.zeros_like(samples[:1], dtype=np.float64), np.cumsum(samples, axis=0, dtype=np.float64)),
            axis=0,
        )
        integral = cumulative[index] + (boundaries - index)[:, None] * samples[np.minimum(index, size - 1)]
        return np.diff(integral, axis=0)

    return integrate_axis(integrate_axis(image).T).T.astype(area_dtype, copy=False)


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

    Returns a calibrated ``(C_survey, cutout_px, cutout_px)`` float32 cutout at the survey's native
    angular sampling. The grids are centred and axis-aligned. Source emission outside the
    input footprint is zero before applying optics. The detector receives PSF
    wings from the known source field and excludes flux beyond its own edges.
    """
    if survey_id not in SURVEY_PROFILES:
        raise KeyError(f"Unknown survey_id {survey_id!r}; known: {sorted(SURVEY_PROFILES)}")
    if not math.isfinite(mode_a_pixel_scale_arcsec) or mode_a_pixel_scale_arcsec <= 0.0:
        raise ValueError("Mode A pixel scale must be finite and positive")
    prof = SURVEY_PROFILES[survey_id]
    bands_db = registry_bands if registry_bands is not None else load_band_specs()
    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)

    src = np.asarray(mode_a_chw, dtype=np.float32)
    if src.ndim != 3 or not src.size:
        raise ValueError(f"Expected a nonempty (C, H, W) Mode A array, got shape {src.shape}")

    n_bands = len(prof.band_ids)
    out_planes: list[np.ndarray] = []
    detector_span = prof.cutout_px * prof.pixel_scale_arcsec / mode_a_pixel_scale_arcsec
    if not math.isfinite(detector_span) or detector_span <= 0.0:
        raise ValueError("Detector span on the input grid must be finite and positive")
    extends_source = any(
        size < detector_span and not math.isclose(size, detector_span) for size in src.shape[1:]
    )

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
        # The full convolution retains the optical wings where the detector
        # extends beyond the source image. Its odd PSF support keeps the centre.
        blurred_hi = fftconvolve(
            np.maximum(src_plane, 0.0), psf_hi.astype(np.float64),
            mode="full" if extends_source else "same",
        )
        blurred_hi = np.maximum(blurred_hi, 0.0)

        # 2. Integrate onto the centred native grid at its actual angular sampling.
        resampled_nmgy = _integrate_detector_image(
            blurred_hi.astype(np.float32),
            prof.cutout_px,
            mode_a_pixel_scale_arcsec,
            prof.pixel_scale_arcsec,
            # The optical support can extend to the exact detector footprint
            # even when the input field and detector differ.
            preserve_congruent_response=not extends_source,
        )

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
