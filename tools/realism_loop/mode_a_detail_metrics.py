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
from scipy.ndimage import gaussian_filter, label, maximum_filter, minimum_filter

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


def compute_microscale_and_repetition_metrics(
    png_or_rgb: str | Path | bytes | np.ndarray,
) -> dict[str, float]:
    """Quantify micro-scale turbulence, non-circularity, 2-pt clustering, and repetition/stripiness.

    Implements ``docs/realism_goal.md`` New issues §§ 4 & 5:
    - ``max_off_origin_autocorr``: max normalised 2D high-pass autocorrelation peak at lag >= 10 px
      (detects periodic tiling, duplicate patterns, or regular parallel stripes; real HST/JWST < 0.22).
    - ``structure_function_slope_zeta2``: log-log slope of 2nd-order 2D structure function
      S_2(lag) = <|Y(x + lag) - Y(x)|^2> across lags [2, 4, 8, 16, 32] px.
    - ``mean_clump_eccentricity`` & ``non_circular_clump_fraction``: second-moment eccentricity
      sqrt(1 - (b/a)^2) across resolved H II / star-forming regions (penalises round blobs/donuts).
    - ``two_point_clustering_slope``: negative power-law slope gamma of pair excess w(r) ~ r^-gamma
      among resolved star-forming peaks across r in [5, 80] px (Grasha+17 PHANGS-HST gamma > 0.25).
    - ``dust_stripe_coherence``: local dark-filament structure-tensor coherence index in [0, 1]
      over macro patches (penalises uniform parallel stripes vs multi-angle turbulent feathers/webs).
    """
    rgb01 = load_rgb_float01(png_or_rgb)
    h, w, _ = rgb01.shape
    lum = _luminance(rgb01)

    # 1. High-pass 2D Wiener-Khinchin autocorrelation repetition detector (lag in [10 .. min(H,W)//3] px)
    hp = lum - gaussian_filter(lum, sigma=4.5)
    hp_zm = hp - float(np.mean(hp))
    wy = np.hanning(h)[:, None]
    wx = np.hanning(w)[None, :]
    hp_win = hp_zm * (wy * wx)
    f_hp = np.fft.rfft2(hp_win)
    ac2 = np.fft.irfft2(np.abs(f_hp) ** 2, s=(h, w))
    ac0 = max(float(ac2[0, 0]), 1e-12)
    ac_shift = np.fft.fftshift(ac2) / ac0
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - cx, yy - cy)
    max_r = max(min(h, w) * 0.35, 16.0)
    ring_mask = (rr >= 10.0) & (rr <= max_r)
    max_off_ac = float(np.max(np.abs(ac_shift[ring_mask]))) if np.any(ring_mask) else 0.0

    # 2. 2nd-order 2D structure function slope across lags [2, 4, 8, 16, 32] px
    lags = [lag for lag in (2, 4, 8, 16, 32) if lag < min(h, w) // 3]
    s2_vals: list[float] = []
    for lag in lags:
        dx_d = lum[:, lag:] - lum[:, :-lag]
        dy_d = lum[lag:, :] - lum[:-lag, :]
        s2_vals.append(0.5 * (float(np.mean(dx_d * dx_d)) + float(np.mean(dy_d * dy_d))))
    if len(lags) >= 3 and min(s2_vals) > 1e-12:
        zeta2 = float(np.polyfit(np.log(np.asarray(lags, dtype=np.float64)), np.log(np.asarray(s2_vals)), 1)[0])
    else:
        zeta2 = 0.0

    # 3. Connected-component star-forming / H II clump eccentricity (penalises round blobs!)
    # Enhance pink/ruby H-alpha + blue OB excess over smooth background
    sf_band = np.maximum(rgb01[:, :, 0] - 0.55 * rgb01[:, :, 1], rgb01[:, :, 2] - 0.65 * rgb01[:, :, 1])
    sf_dog = gaussian_filter(sf_band, sigma=1.0) - gaussian_filter(sf_band, sigma=7.5)
    pos_vals = sf_dog[sf_dog > 1e-4]
    thresh_sf = float(np.percentile(pos_vals, 84.0)) if pos_vals.size > 64 else 0.015
    lbl, n_comp = label(sf_dog > max(thresh_sf, 0.008))
    ecc_list: list[float] = []
    centroids: list[tuple[float, float]] = []
    if n_comp > 0:
        slices = [None] * n_comp
        from scipy.ndimage import find_objects

        slices = find_objects(lbl)
        for comp_idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sub_m = lbl[sl] == comp_idx
            area = int(np.count_nonzero(sub_m))
            if area < 7 or area > 4500:
                continue
            sub_w = np.where(sub_m, np.maximum(sf_dog[sl], 1e-5), 0.0)
            w_tot = float(np.sum(sub_w))
            ly, lx = np.indices(sub_m.shape, dtype=np.float64)
            mx = float(np.sum(sub_w * lx) / w_tot)
            my = float(np.sum(sub_w * ly) / w_tot)
            centroids.append((float(sl[1].start) + mx, float(sl[0].start) + my))
            dx_c = lx - mx
            dy_c = ly - my
            cxx = float(np.sum(sub_w * dx_c * dx_c) / w_tot) + 1.0 / 12.0
            cyy = float(np.sum(sub_w * dy_c * dy_c) / w_tot) + 1.0 / 12.0
            cxy = float(np.sum(sub_w * dx_c * dy_c) / w_tot)
            tr = cxx + cyy
            det = max(cxx * cyy - cxy * cxy, 0.0)
            disc = float(np.sqrt(max(0.25 * tr * tr - det, 0.0)))
            lam1 = max(0.5 * tr + disc, 1e-6)
            lam2 = max(0.5 * tr - disc, 1e-6)
            ecc = float(np.sqrt(max(1.0 - lam2 / lam1, 0.0)))
            ecc_list.append(ecc)

    mean_ecc = float(np.mean(ecc_list)) if ecc_list else 0.0
    non_circ_frac = float(np.mean([e >= 0.62 for e in ecc_list])) if ecc_list else 0.0

    # 4. Two-point correlation power-law slope gamma of young cluster/H II centroids
    gamma_2pt = 0.0
    if len(centroids) >= 24:
        pts = np.asarray(centroids[:900], dtype=np.float64)
        diff = pts[:, None, :] - pts[None, :, :]
        dists = np.hypot(diff[:, :, 0], diff[:, :, 1])
        tri_d = dists[np.triu_indices(len(pts), k=1)]
        bins = np.geomspace(5.0, min(90.0, min(h, w) * 0.22), 7)
        counts, edges = np.histogram(tri_d, bins=bins)
        ann_area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
        pair_dens = counts.astype(np.float64) / np.maximum(ann_area, 1.0)
        valid = pair_dens > 0
        if int(np.count_nonzero(valid)) >= 3:
            r_mid = 0.5 * (edges[:-1][valid] + edges[1:][valid])
            slope = float(np.polyfit(np.log(r_mid), np.log(pair_dens[valid]), 1)[0])
            gamma_2pt = max(-slope, 0.0)

    # 5. Dust absorption filament global parallel-stripe coherence index (0 = isotropic/multi-angle web, 1 = parallel stripes!)
    dust_trough = np.maximum(gaussian_filter(lum, sigma=7.0) - gaussian_filter(lum, sigma=1.1), 0.0)
    gy_d, gx_d = np.gradient(dust_trough)
    d_mask = dust_trough > max(float(np.percentile(dust_trough, 75.0)), 1e-4)
    if int(np.count_nonzero(d_mask)) >= 64:
        j_xx = float(np.mean((gx_d[d_mask]) ** 2))
        j_yy = float(np.mean((gy_d[d_mask]) ** 2))
        j_xy = float(np.mean(gx_d[d_mask] * gy_d[d_mask]))
        denom_j = max(j_xx + j_yy, 1e-12)
        stripe_coherence = float(np.hypot(j_xx - j_yy, 2.0 * j_xy) / denom_j)
    else:
        stripe_coherence = 0.0

    return {
        "max_off_origin_autocorr": round(max_off_ac, 5),
        "structure_function_slope_zeta2": round(zeta2, 5),
        "mean_clump_eccentricity": round(mean_ecc, 5),
        "non_circular_clump_fraction": round(non_circ_frac, 5),
        "two_point_clustering_slope": round(gamma_2pt, 5),
        "dust_stripe_coherence": round(stripe_coherence, 5),
        "n_measured_clumps": len(ecc_list),
    }
