"""Noiseless, centred ACS/WFC F814W observations in native detector pixels."""

from __future__ import annotations

from functools import lru_cache
import math
from typing import Literal

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import fftconvolve

from .forward_model import (
    PUPIL_SPECS_BY_SPIDER,
    _integrate_detector_image,
    compute_fourier_pupil_psf,
    load_band_specs,
)

_NATIVE_PIXEL_ARCSEC = 0.05
_OPTICAL_HALF_WIDTH_ARCSEC = 1.20
_PUPIL_GRID_SIZE = 1024

# Centre-field WFC charge response at 8000 Å, ACS Instrument Handbook §5.6.1, Eq. 3.
_F814W_CHARGE_RESPONSE = np.array([[.02, .07, .02], [.07, .64, .07], [.02, .07, .02]])


@lru_cache(maxsize=4)
def _optical_kernel(scene_pixel_scale_arcsec: float) -> np.ndarray:
    band = load_band_specs()["hst.acs.f814w"]
    pupil = PUPIL_SPECS_BY_SPIDER["4vane_45deg_airy"]
    wavelength_um = float(band["effective_wavelength_um"])
    centre = _PUPIL_GRID_SIZE // 2
    if scene_pixel_scale_arcsec < _OPTICAL_HALF_WIDTH_ARCSEC / (centre - 1):
        raise ValueError("Scene pixels are too fine for the fixed angular PSF support")
    shortest_um = wavelength_um * (1 - 0.5 * pupil.filter_frac_bandwidth)
    optical_sampling_limit = 0.46 * shortest_um * 1e-6 / pupil.aperture_diameter_m * 206264.806247
    if scene_pixel_scale_arcsec > optical_sampling_limit:
        raise ValueError("Scene pixels must sample the shortest modelled wavelength")
    half = math.ceil(_OPTICAL_HALF_WIDTH_ARCSEC / scene_pixel_scale_arcsec)
    optical, _, _ = compute_fourier_pupil_psf(
        pupil, wavelength_um, scene_pixel_scale_arcsec, grid_size=_PUPIL_GRID_SIZE, num_sub_lambdas=5,
    )
    stamp = optical[centre - half : centre + half + 1, centre - half : centre + half + 1].astype(np.float64)
    return stamp / stamp.sum()


def observe_acs_f814w_native(
    source: np.ndarray,
    scene_pixel_scale_arcsec: float,
    detector_size_px: int,
    *,
    boundary: Literal["physical_detector_edge", "interior_roi"],
    source_stage: Literal["scene_linear"],
) -> np.ndarray:
    """Return the noiseless F814W expectation for a square native ACS window.

    Input samples are finite non-negative flux per scene pixel, in linear
    units, upstream of optics and detector effects. The output has the same
    flux units per native pixel. The detector and scene share an angular
    centre. Optical blur uses a finite normalised centre-field pupil kernel.
    Physical-edge mode treats all four sides of the square window as detector
    boundaries. Interior mode requires a full native-pixel halo inside the chip.
    Its result is cropped after charge redistribution.

    This prediction omits field distortion, pixel-area-map corrections, noise,
    saturation, absolute throughput, focusing changes and coadd processing.
    """
    if source_stage != "scene_linear":
        raise ValueError("Native ACS requires pre-optical linear scene flux")
    if boundary not in ("physical_detector_edge", "interior_roi"):
        raise ValueError("Specify the physical detector edge or an interior ROI")
    if not math.isfinite(scene_pixel_scale_arcsec) or scene_pixel_scale_arcsec <= 0:
        raise ValueError("Scene pixel scale must be finite and positive")
    if not isinstance(detector_size_px, (int, np.integer)) or isinstance(detector_size_px, bool) or detector_size_px < 1:
        raise ValueError("Detector size must be a positive integer")
    detector_size_px = int(detector_size_px)

    if np.iscomplexobj(source):
        raise ValueError("Source flux must be real")
    plane = np.asarray(source, dtype=np.float64)
    if plane.ndim != 2 or not plane.size or not np.isfinite(plane).all() or np.any(plane < 0):
        raise ValueError("Source must be a nonempty, finite, non-negative two-dimensional flux plane")

    kernel = _optical_kernel(scene_pixel_scale_arcsec)
    peak = float(plane.max())
    if peak == 0:
        return np.zeros((detector_size_px, detector_size_px), dtype=np.float64)
    optical = fftconvolve(plane / peak, kernel, mode="full")
    halo = int(boundary == "interior_roi")
    sampled = _integrate_detector_image(
        np.maximum(optical, 0.0),
        detector_size_px + 2 * halo, scene_pixel_scale_arcsec, _NATIVE_PIXEL_ARCSEC,
        preserve_congruent_response=False, area_dtype=np.float64,
    )
    charged = convolve(sampled, _F814W_CHARGE_RESPONSE, mode="constant", cval=0)
    if halo:
        charged = charged[1:-1, 1:-1]
    with np.errstate(over="ignore"):
        charged *= peak
    if not np.isfinite(charged).all():
        raise ValueError("Expected detector flux exceeds the float64 magnitude range")
    return charged
