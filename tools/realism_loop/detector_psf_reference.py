"""Independent detector-pixel integration for optical PSF experiments.

The input is optical PSF flux integrated over equal fine cells. Use this
operator before comparing a model with a detector-effective empirical PSF.
"""

from __future__ import annotations

import numpy as np


def _integrate_axis(samples: np.ndarray, step: float, shift: float) -> np.ndarray:
    size = samples.shape[0]
    positions = np.arange(size + 1, dtype=np.float64) - size // 2 - 0.5
    edges = np.clip(step * positions + shift + size // 2 + 0.5, 0.0, size)
    index = np.floor(edges).astype(np.intp)

    integral = np.concatenate(
        (np.zeros_like(samples[:1]), np.cumsum(samples, axis=0)), axis=0,
    )
    values = integral[index] + (edges - index)[:, None] * samples[np.minimum(index, size - 1)]
    return np.diff(values, axis=0)


def integrate_detector_pixels(
    optical_flux: np.ndarray,
    pixel_width: float,
    offset_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Integrate a centred optical PSF onto square detector pixels.

    The PSF origin is at index `shape // 2`. Width and offsets are measured
    in units of the fine cell width. Positive offsets move the detector
    grid relative to the optical source. Samples outside the finite input
    and output stamps contribute no flux, and no renormalisation is applied.
    """
    samples = np.asarray(optical_flux, dtype=np.float64)
    if samples.ndim != 2 or not samples.size or not np.isfinite(samples).all() or np.any(samples < 0):
        raise ValueError("Optical flux must be a nonempty finite non-negative image")
    if not np.isfinite(pixel_width) or pixel_width <= 0 or not np.isfinite(offset_xy).all():
        raise ValueError("Detector pixel width must be finite and positive, with finite offsets")

    offset_x, offset_y = offset_xy
    integrated_y = _integrate_axis(samples, pixel_width, offset_y)
    return _integrate_axis(integrated_y.T, pixel_width, offset_x).T
