"""Quality checks on real reference stamps, shared by every judge's reference selection.

A real stamp with a glitch present in one band only (a ringing cross from a resampled hot pixel,
a one-band trail) is a tell that marks it as real, and it is not survey morphology either. The
example that motivated this: DEV sdss_spirals_1237651752920875233 has an i-band-only cross of
+11.6/-3.6 nMgy against an i sky sigma of about 0.06 nMgy, with g and r at sky underneath.

Real sources are seen in every optical band. A red star bright at 20 sigma in i is still above
about 10 sigma in r, so "far from sky in one band, at sky in all others" separates glitches from
astronomy without a colour model. Strongly negative pixels count too: real sky never sits 20
sigma below itself unless something went wrong in that band.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

#: Significance a glitch pixel must reach in its own band.
HI_SIGMA = 20.0
#: Every other band must stay below this, within a few pixels (bands are not perfectly aligned).
LO_SIGMA = 3.0
NEIGHBOURHOOD_PX = 5
MIN_PIXELS = 3


def _significance(chw: np.ndarray) -> np.ndarray:
    arr = np.asarray(chw, dtype=np.float64)
    med = np.median(arr, axis=(1, 2), keepdims=True)
    mad = np.median(np.abs(arr - med), axis=(1, 2), keepdims=True)
    # Noise-free synthetic frames have MAD 0; a floor keeps the division finite there.
    sigma = np.maximum(1.4826 * mad, 1e-9 * np.maximum(np.abs(arr).max(), 1.0))
    return (arr - med) / sigma


def single_band_glitch(
    chw: np.ndarray,
    *,
    hi_sigma: float = HI_SIGMA,
    lo_sigma: float = LO_SIGMA,
    neighbourhood_px: int = NEIGHBOURHOOD_PX,
    min_pixels: int = MIN_PIXELS,
) -> dict | None:
    """Describe the worst single-band glitch in a (C, H, W) linear stamp, or None if clean."""
    arr = np.asarray(chw)
    if arr.ndim != 3 or arr.shape[0] < 2:
        raise ValueError(f"Need a (C>=2, H, W) stamp to compare bands, got {arr.shape}")
    sig = np.abs(_significance(arr))
    near = np.stack([maximum_filter(s, size=neighbourhood_px) for s in sig])
    worst = None
    for band in range(arr.shape[0]):
        others = np.delete(near, band, axis=0).max(axis=0)
        hit = (sig[band] > hi_sigma) & (others < lo_sigma)
        n = int(hit.sum())
        if n >= min_pixels and (worst is None or n > worst["pixels"]):
            ys, xs = np.nonzero(hit)
            values = np.asarray(arr[band], dtype=np.float64)[hit]
            worst = {
                "band": band,
                "pixels": n,
                "max": float(values.max()),
                "min": float(values.min()),
                "centre_yx": [int(np.median(ys)), int(np.median(xs))],
            }
    return worst


def drop_glitched(reals: dict[str, np.ndarray], **kwargs) -> tuple[dict, dict[str, dict]]:
    """Split reals into clean ones and {id: glitch description} for those dropped."""
    kept, dropped = {}, {}
    for image_id, chw in reals.items():
        if (glitch := single_band_glitch(chw, **kwargs)) is None:
            kept[image_id] = chw
        else:
            dropped[image_id] = glitch
    return kept, dropped
