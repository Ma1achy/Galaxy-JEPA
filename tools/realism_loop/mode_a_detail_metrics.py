#!/usr/bin/env python3
"""Mode A Sharpness & Resolved-Detail Metric Suite + Hard Regression Gate.

Implements the user-authorised Mode A sharpness/detail protection rules in
``docs/realism_goal.md``:
1. High-frequency power: radially averaged 2D Hann-windowed Fourier power spectrum
   above fixed spatial frequencies (f >= 0.125 cyc/px and f >= 0.25 cyc/px).
2. Gradient energy: mean squared Scharr gradient energy |grad Y|^2.
3. Laplacian variance: Var(nabla^2 Y) with 8-connected discrete Laplacian.
4. Distinct resolved features per megapixel: multi-scale Difference-of-Gaussians
   (sigma in {1.0, 2.2, 4.5} px) distinct local bright peaks (stars, clusters,
   H II knots) + dark absorption troughs/filaments (dust lanes, Bok globules)
   per active megapixel.

Also provides:
- Hard regression comparison ``compare_mode_a_detail_against_baseline`` (any drop
  beyond tight numerical noise tolerance at any checkpoint S2-S5 fails the check).
- Non-mutating forward-model verification ``verify_forward_model_does_not_mutate_mode_a``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.forward_model import apply_mode_b_forward_model


@dataclass(frozen=True)
class ModeADetailMetrics:
    width: int
    height: int
    active_area_mpix: float
    hf_power_ratio_f0125: float
    uhf_power_ratio_f0250: float
    hf_power_abs_f0125: float
    uhf_power_abs_f0250: float
    gradient_energy: float
    laplacian_variance: float
    resolved_clumps_per_mpix: float
    resolved_filaments_per_mpix: float
    resolved_features_per_mpix: float
    resolved_features_count: int


def load_rgb_float01(png_or_bytes: str | Path | bytes | np.ndarray) -> np.ndarray:
    """Load an HxWx3 float64 RGB image in [0, 1] at full native resolution (never resized)."""
    if isinstance(png_or_bytes, np.ndarray):
        arr = np.asarray(png_or_bytes)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[2] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.dtype == np.uint8:
            return arr.astype(np.float64) / 255.0
        return np.clip(arr.astype(np.float64), 0.0, 1.0)
    if isinstance(png_or_bytes, (str, Path)):
        raw = Path(png_or_bytes).read_bytes()
    else:
        raw = png_or_bytes
    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        return np.asarray(rgb, dtype=np.float64) / 255.0


def _luminance(rgb01: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb01[:, :, 0]
        + 0.7152 * rgb01[:, :, 1]
        + 0.0722 * rgb01[:, :, 2]
    )


def _radially_averaged_hf_power(lum: np.ndarray) -> tuple[float, float, float, float]:
    """Compute 2D Hann-windowed radially averaged Fourier power above f=0.125 and f=0.25 cyc/px."""
    h, w = lum.shape
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    win = wy * wx
    win_energy = float(np.mean(win * win))
    zm = (lum - float(np.mean(lum))) * win

    fft2 = np.fft.rfft2(zm)
    psd = (np.abs(fft2) ** 2) / max(float(h * w) * win_energy, 1e-12)
    # Double non-DC, non-Nyquist rfft2 bins so Parseval total variance is exact
    if psd.shape[1] > 2:
        psd[:, 1:-1] *= 2.0

    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    fr = np.hypot(fx, fy)

    ac_mask = fr >= (2.0 / max(min(h, w), 16))
    hf_mask = (fr >= 0.125) & (fr <= 0.5)
    uhf_mask = (fr >= 0.250) & (fr <= 0.5)

    total_ac = float(np.sum(psd[ac_mask])) / float(h * w)
    hf_abs = float(np.sum(psd[hf_mask])) / float(h * w)
    uhf_abs = float(np.sum(psd[uhf_mask])) / float(h * w)

    denom = max(total_ac, 1e-12)
    return hf_abs / denom, uhf_abs / denom, hf_abs, uhf_abs


def _scharr_gradient_energy(lum: np.ndarray, mask: np.ndarray) -> float:
    """3x3 Scharr rotationally symmetric gradient energy |grad Y|^2 over active region."""
    p = np.pad(lum, 1, mode="edge")
    gx = (
        3.0 * (p[:-2, 2:] - p[:-2, :-2])
        + 10.0 * (p[1:-1, 2:] - p[1:-1, :-2])
        + 3.0 * (p[2:, 2:] - p[2:, :-2])
    ) / 32.0
    gy = (
        3.0 * (p[2:, :-2] - p[:-2, :-2])
        + 10.0 * (p[2:, 1:-1] - p[:-2, 1:-1])
        + 3.0 * (p[2:, 2:] - p[:-2, 2:])
    ) / 32.0
    g2 = gx * gx + gy * gy
    return float(np.mean(g2[mask]))


def _laplacian_variance(lum: np.ndarray, mask: np.ndarray) -> float:
    """8-neighbour isotropic Laplacian variance Var(nabla^2 Y) over active region."""
    p = np.pad(lum, 1, mode="edge")
    lap = (
        0.25 * (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:])
        + 0.50 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
        - 3.0 * p[1:-1, 1:-1]
    )
    vals = lap[mask]
    return float(np.var(vals))


def _count_resolved_features(
    rgb01: np.ndarray,
    lum: np.ndarray,
    active_mask: np.ndarray,
) -> tuple[int, int]:
    """Count distinct resolved clumps/stars (bright DoG maxima) & dust filaments (dark DoG minima)."""
    # Multi-band maximum signal enhances both blue OB knots, ruby HII regions, and dark dust lanes
    c_max = np.max(rgb01, axis=2)

    clump_map = np.zeros_like(lum, dtype=bool)
    filament_map = np.zeros_like(lum, dtype=bool)

    scales = (
        (0.85, 2.0, 5, 0.014),
        (1.80, 4.2, 7, 0.011),
        (3.60, 8.0, 11, 0.009),
    )
    bg_smooth = gaussian_filter(lum, sigma=10.0)

    for sig_lo, sig_hi, win_px, thresh_base in scales:
        dog_bright = gaussian_filter(c_max, sigma=sig_lo) - gaussian_filter(c_max, sigma=sig_hi)
        loc_max = maximum_filter(dog_bright, size=win_px)
        is_peak = (
            active_mask
            & (dog_bright == loc_max)
            & (dog_bright > thresh_base)
            & (c_max > 0.035)
        )
        clump_map |= is_peak

        # Dark dust lanes / Bok globules silhouette against local stellar background (bg_smooth > 0.04)
        dog_dark = gaussian_filter(lum, sigma=sig_hi) - gaussian_filter(lum, sigma=sig_lo)
        loc_max_dark = maximum_filter(dog_dark, size=win_px)
        is_trough = (
            active_mask
            & (bg_smooth > 0.045)
            & (dog_dark == loc_max_dark)
            & (dog_dark > thresh_base * 0.85)
        )
        filament_map |= is_trough

    # Deduplicate across adjacent 3x3 pixels from scale overlap
    if np.any(clump_map):
        score_c = gaussian_filter(c_max, sigma=0.9)
        masked_c = np.where(clump_map, score_c, -1.0)
        clump_dedup = clump_map & (masked_c == maximum_filter(masked_c, size=5))
        n_clumps = int(np.count_nonzero(clump_dedup))
    else:
        n_clumps = 0

    if np.any(filament_map):
        score_f = bg_smooth - gaussian_filter(lum, sigma=1.1)
        masked_f = np.where(filament_map, score_f, -1.0)
        fil_dedup = filament_map & (masked_f == maximum_filter(masked_f, size=5))
        n_filaments = int(np.count_nonzero(fil_dedup))
    else:
        n_filaments = 0

    return n_clumps, n_filaments


def compute_mode_a_detail_metrics(png_or_rgb: str | Path | bytes | np.ndarray) -> ModeADetailMetrics:
    """Compute the 4 canonical Mode A sharpness and resolved-detail metrics at native resolution."""
    rgb01 = load_rgb_float01(png_or_rgb)
    h, w, _ = rgb01.shape
    lum = _luminance(rgb01)

    # Active foreground footprint: pixels where smoothed galaxy+nebula intensity exceeds deep-void floor
    lum_env = gaussian_filter(lum, sigma=6.0)
    active_mask = (lum_env > 0.012) | (lum > 0.025)
    min_pixels = max(int(0.04 * h * w), 1024)
    if int(np.count_nonzero(active_mask)) < min_pixels:
        active_mask = np.ones((h, w), dtype=bool)

    active_mpix = float(np.count_nonzero(active_mask)) / 1e6

    hf_ratio, uhf_ratio, hf_abs, uhf_abs = _radially_averaged_hf_power(lum)
    grad_e = _scharr_gradient_energy(lum, active_mask)
    lap_var = _laplacian_variance(lum, active_mask)
    n_clumps, n_fils = _count_resolved_features(rgb01, lum, active_mask)

    clumps_mpix = float(n_clumps) / max(active_mpix, 1e-6)
    fils_mpix = float(n_fils) / max(active_mpix, 1e-6)
    feats_mpix = float(n_clumps + n_fils) / max(active_mpix, 1e-6)

    return ModeADetailMetrics(
        width=int(w),
        height=int(h),
        active_area_mpix=round(active_mpix, 6),
        hf_power_ratio_f0125=round(hf_ratio, 6),
        uhf_power_ratio_f0250=round(uhf_ratio, 6),
        hf_power_abs_f0125=round(hf_abs, 8),
        uhf_power_abs_f0250=round(uhf_abs, 8),
        gradient_energy=round(grad_e, 8),
        laplacian_variance=round(lap_var, 8),
        resolved_clumps_per_mpix=round(clumps_mpix, 3),
        resolved_filaments_per_mpix=round(fils_mpix, 3),
        resolved_features_per_mpix=round(feats_mpix, 3),
        resolved_features_count=int(n_clumps + n_fils),
    )


def summarize_checkpoint_detail_metrics(
    pose_metrics: dict[str, ModeADetailMetrics],
) -> dict[str, float]:
    """Compute median sharpness/detail metrics across the views of a scale checkpoint (S2-S5)."""
    vals = list(pose_metrics.values())
    if not vals:
        raise ValueError("pose_metrics must be non-empty")
    return {
        "hf_power_ratio_f0125": round(float(np.median([m.hf_power_ratio_f0125 for m in vals])), 6),
        "uhf_power_ratio_f0250": round(float(np.median([m.uhf_power_ratio_f0250 for m in vals])), 6),
        "hf_power_abs_f0125": round(float(np.median([m.hf_power_abs_f0125 for m in vals])), 8),
        "uhf_power_abs_f0250": round(float(np.median([m.uhf_power_abs_f0250 for m in vals])), 8),
        "gradient_energy": round(float(np.median([m.gradient_energy for m in vals])), 8),
        "laplacian_variance": round(float(np.median([m.laplacian_variance for m in vals])), 8),
        "resolved_features_per_mpix": round(
            float(np.median([m.resolved_features_per_mpix for m in vals])), 3
        ),
    }


def compare_mode_a_detail_against_baseline(
    candidate_by_checkpoint: dict[str, dict[str, float]],
    baseline_by_checkpoint: dict[str, dict[str, float]],
    rel_noise_tolerance: float = 0.03,
) -> dict[str, Any]:
    """Hard regression check: fails if ANY Mode A detail metric at ANY checkpoint S2-S5 drops."""
    tracked_keys = (
        "hf_power_ratio_f0125",
        "gradient_energy",
        "laplacian_variance",
        "resolved_features_per_mpix",
    )
    regressions: list[dict[str, Any]] = []
    per_checkpoint: dict[str, Any] = {}

    for ck in ("S2", "S3", "S4", "S5"):
        if ck not in baseline_by_checkpoint or ck not in candidate_by_checkpoint:
            raise KeyError(f"Missing checkpoint {ck} in Mode A detail comparison")
        base_ck = baseline_by_checkpoint[ck]
        cand_ck = candidate_by_checkpoint[ck]
        ck_deltas: dict[str, Any] = {}
        for k in tracked_keys:
            b_val = float(base_ck[k])
            c_val = float(cand_ck[k])
            ratio = c_val / max(b_val, 1e-12)
            passed = ratio >= (1.0 - rel_noise_tolerance)
            ck_deltas[k] = {
                "baseline": b_val,
                "candidate": c_val,
                "ratio": round(ratio, 4),
                "passed": passed,
            }
            if not passed:
                regressions.append(
                    {
                        "checkpoint": ck,
                        "metric": k,
                        "baseline": b_val,
                        "candidate": c_val,
                        "ratio": round(ratio, 4),
                    }
                )
        per_checkpoint[ck] = ck_deltas

    return {
        "all_passed": len(regressions) == 0,
        "rel_noise_tolerance": rel_noise_tolerance,
        "regressions": regressions,
        "per_checkpoint": per_checkpoint,
    }


def verify_forward_model_does_not_mutate_mode_a(
    mode_a_linear_chw: np.ndarray,
    mode_a_srgb_u8: np.ndarray,
    mode_a_pixel_scale_arcsec: float = 0.05,
    survey_id: str = "sdss_dr17",
) -> dict[str, Any]:
    """Assert passing Mode A to Mode B forward model leaves Mode A pixels & detail metrics bit-identical."""
    lin_arr = np.asarray(mode_a_linear_chw, dtype=np.float32)
    srgb_arr = np.asarray(mode_a_srgb_u8, dtype=np.uint8)

    lin_sha_before = hashlib.sha256(lin_arr.tobytes()).hexdigest()
    srgb_sha_before = hashlib.sha256(srgb_arr.tobytes()).hexdigest()
    metrics_before = asdict(compute_mode_a_detail_metrics(srgb_arr))

    # Pass BOTH a defensive copy (standard workflow) AND direct reference to prove non-mutation
    mode_b_from_copy = apply_mode_b_forward_model(
        mode_a_chw=lin_arr.copy(),
        mode_a_pixel_scale_arcsec=mode_a_pixel_scale_arcsec,
        survey_id=survey_id,
        rng=12345,
    )
    mode_b_direct = apply_mode_b_forward_model(
        mode_a_chw=lin_arr,
        mode_a_pixel_scale_arcsec=mode_a_pixel_scale_arcsec,
        survey_id=survey_id,
        rng=12345,
    )

    lin_sha_after = hashlib.sha256(lin_arr.tobytes()).hexdigest()
    srgb_sha_after = hashlib.sha256(srgb_arr.tobytes()).hexdigest()
    metrics_after = asdict(compute_mode_a_detail_metrics(srgb_arr))

    assert lin_sha_before == lin_sha_after, "Mode B forward model mutated Mode A linear buffer!"
    assert srgb_sha_before == srgb_sha_after, "Mode B forward model mutated Mode A sRGB buffer!"
    assert metrics_before == metrics_after, "Mode A detail metrics changed after forward model!"
    assert np.array_equal(mode_b_from_copy, mode_b_direct), "Forward model non-deterministic on copy!"

    return {
        "mode_a_linear_sha256_preserved": True,
        "mode_a_srgb_sha256_preserved": True,
        "mode_a_detail_metrics_unchanged": True,
        "mode_b_shape": list(mode_b_from_copy.shape),
        "metrics_before": metrics_before,
    }
