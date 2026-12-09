"""Declarative multi-survey Band Registry & structured post-PSF masking types.

Inherits directly from :class:`~galaxy_jepa.core.config.RunConfig` (``extra='forbid'``)
so unknown band keys are loud load-time errors.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from pathlib import Path
from typing import Literal

import torch
import yaml  # type: ignore[import-untyped]

from galaxy_jepa.core.config import RunConfig


class MaskBit(IntFlag):
    """Structured ``uint16`` per-pixel mask applied strictly AFTER PSF convolution."""

    CLEAR = 0
    EDGE_PAD = 1 << 0
    BAD_PIX = 1 << 1
    SATURATED = 1 << 2
    DIFFRACTION_SPIKE = 1 << 3
    FOREGROUND_STAR = 1 << 4
    NEIGHBOUR_GALAXY = 1 << 5
    TRANSIENT_CR = 1 << 6


class BandSpec(RunConfig):
    """Single instrument + filter entry in the forward-model Band Registry."""

    band_id: str  # e.g. "sdss.r", "jwst.miri.f770w", "euclid.vis"
    survey: str
    instrument: str
    filter_name: str
    physics_regime: Literal["uv_opt_nir", "mir_pah", "fir_submm"]
    detector_type: Literal["photon", "energy"]  # photon dλ/λ vs bolometer energy dλ
    effective_wavelength_um: float
    bandwidth_um: float
    pixel_scale_arcsec: float
    typical_psf_fwhm_arcsec: float
    psf_backend: Literal["fft_oversampled", "analytic_gmm", "empirical_gaia_dr4"] = (
        "fft_oversampled"
    )
    psf_oversampling: int = 2
    n_quad_nodes: int = 3  # 5 for ultra-wide Euclid VIS / GALEX NUV
    to_nmgy_scale: float = 1.0  # linear conversion into canonical nMgy/(0.396")^2
    noise_model: Literal["multiscale_corr", "diag_ivar", "fourier_psd"] = "multiscale_corr"
    default_loss_mode: Literal["pixel_resolved", "coarse_spatial", "integrated_aperture"] = (
        "pixel_resolved"
    )
    grad_geometry: bool = True  # Hard-False for >= 2" coarse bands (GALEX/WISE/Herschel)!
    svo_filter_id: str = ""
    svo_curve_sha256: str = ""


class BandRegistry(RunConfig):
    """Validated collection of :class:`BandSpec` entries keyed by ``band_id``."""

    version: str = "v1"
    bands: dict[str, BandSpec]

    def get(self, band_id: str) -> BandSpec:
        if band_id not in self.bands:
            raise KeyError(f"Unknown band_id {band_id!r}; available: {sorted(self.bands)}")
        return self.bands[band_id]


def load_band_registry(path: str | Path) -> BandRegistry:
    """Load and strictly validate a YAML Band Registry file."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return BandRegistry.model_validate(raw)


@dataclass
class ObservationContext:
    """Per-cutout observation metadata (WCS, PSF, correlated noise, post-PSF bitmask)."""

    band: BandSpec
    redshift_z: float = 0.0
    galactic_ebv: float = 0.0
    local_psf_kernel: torch.Tensor | None = None  # (K_psf, K_psf) oversampled PSF summing to 1
    noise_ivar: torch.Tensor | None = None  # (H, W) inverse variance in native grid
    bitmask: torch.Tensor | None = None  # (H, W) uint16 MaskBit
    noise_corr_factors: tuple[float, float, float] = (1.0, 1.0, 1.0)  # eta_corr at s={1,2,4}
    aperture_mask: torch.Tensor | None = None  # (H, W) bool for integrated_aperture mode


@dataclass
class AuxPhysicalTarget:
    """Fenced-off 2D/scalar physical targets from optical IFU VACs (MaNGA / PHANGS-MUSE).

    Never simulates 4,500-channel IFU cubes in 3DGS v1; consumes reduced physical maps
    (stellar age, metallicity, Balmer A_V, H-alpha, kinematic inclination, spin lambda_R).
    """

    source_survey: Literal["manga_dr17", "phangs_muse", "sami"]
    stellar_age_gyr: torch.Tensor | None = None
    metallicity_zh: torch.Tensor | None = None
    balmer_av: torch.Tensor | None = None
    kinematic_incl_deg: float | None = None
    spin_lambda_r: float | None = None
