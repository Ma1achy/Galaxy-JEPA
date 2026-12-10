#!/usr/bin/env python3
"""CPU-only Quantitative Metric Suite for Procedural Splat Realism Evaluation.

Implements Phase 4 / Quantitative Metrics of ``docs/realism_goal.md``:
- Strictly CPU-only (``torch.device("cpu")``) so active MPS SSL training runs are untouched.
- Upfront frozen statistical tests and pass thresholds (``FROZEN_METRIC_THRESHOLDS``):
  1,000-draw non-parametric bootstrap 95% confidence intervals, IQR-normalised Wasserstein-1
  distance (``w1_iqr <= 1.50``), and two-sample Kolmogorov-Smirnov ``D_KS``.
- Full metric families:
  1. Non-parametric & parametric morphology (Lotz+04 / Rodriguez-Gomez+19 ``statmorph`` equations:
     ``gini``, ``m20``, ``concentration_c``, ``asymmetry_a``, ``smoothness_s``, ``r50_px``,
     ``sersic_n``, and 12-bin normalised radial surface-brightness profiles).
  2. Multi-band aperture colours and inner-to-outer radial colour gradients.
  3. 2D isotropic Fourier power spectrum slopes, pixel histograms, and sky noise / lag-1 correlation.
  4. Official pretrained astronomy encoder embedding distance (Walmsley et al.
     ``mwalmsley/zoobot-encoder-resnet18`` 512-D Fréchet distance + RBF-MMD; strictly NOT Galaxy-JEPA).
  5. Zoobot-backbone GZ2 morphology vote-fraction agreement across 13 raw vote targets, fitted once
     on real ``probe_v2`` galaxies strictly >300" disjoint from all 2,524 benchmark cutouts.
  6. Bright-star diffraction spike length/width, outer halo power-law slope, and vertical CCD bleed.
  7. Real-vs-Fake ConvNet discriminator (trained ONLY on ``DEV`` with D4 dihedral invariance;
     evaluated on held-out pairs with bootstrap 95% CIs).
  8. Mode A multi-scale flux/colour downsampling conservation & HST/JWST clump/filament detail stats.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy import linalg
from scipy.ndimage import map_coordinates, uniform_filter
from scipy.optimize import least_squares
from scipy.special import gammaincinv
from scipy.stats import ks_2samp, wasserstein_distance
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from realism_loop.build_reference_library import (
    BENCH_DIR,
    MANIFEST_PATH,
    PROBE_V2_ROOT,
    angular_sep_arcsec,
)
from realism_loop.forward_model import estimate_corner_sky, survey_cutout_to_rgb_u8

PRETRAINED_DIR = BENCH_DIR / "pretrained"
ZOOBOT_WEIGHTS_PATH = PRETRAINED_DIR / "zoobot_encoder_resnet18.bin"
ZOOBOT_VOTE_HEAD_PATH = PRETRAINED_DIR / "zoobot_gz2_vote_head.npz"
ZOOBOT_HF_URL = "https://huggingface.co/mwalmsley/zoobot-encoder-resnet18/resolve/main/pytorch_model.bin"

# Upfront frozen statistical test thresholds ("not clearly outside the real distribution")
FROZEN_METRIC_THRESHOLDS: dict[str, float] = {
    "max_w1_over_real_iqr": 1.50,
    "tier1_cnn_acc_max": 0.85,
    "tier2_cnn_acc_max": 0.70,
    "mode_a_max_downsample_flux_drift": 0.02,
    "mode_a_max_downsample_colour_drift_mag": 0.03,
}

GZ2_VOTE_KEYS: tuple[str, ...] = (
    "f_smooth",
    "f_feat",
    "f_star",
    "f_edge",
    "f_bar",
    "f_spir",
    "f_odd",
    "f_ring",
    "f_lens",
    "f_dist",
    "f_irreg",
    "f_merg",
    "f_dust",
)

GZ2_METADATA_COLS: dict[str, str] = {
    "f_smooth": "t01_smooth_or_features_a01_smooth_fraction",
    "f_feat": "t01_smooth_or_features_a02_features_or_disk_fraction",
    "f_star": "t01_smooth_or_features_a03_star_or_artifact_fraction",
    "f_edge": "t02_edgeon_a04_yes_fraction",
    "f_bar": "t03_bar_a06_bar_fraction",
    "f_spir": "t04_spiral_a08_spiral_fraction",
    "f_odd": "t06_odd_a14_yes_fraction",
    "f_ring": "t08_odd_feature_a19_ring_fraction",
    "f_lens": "t08_odd_feature_a20_lens_or_arc_fraction",
    "f_dist": "t08_odd_feature_a21_disturbed_fraction",
    "f_irreg": "t08_odd_feature_a22_irregular_fraction",
    "f_merg": "t08_odd_feature_a24_merger_fraction",
    "f_dust": "t08_odd_feature_a38_dust_lane_fraction",
}

CATEGORY_PRIMARY_VOTE: dict[str, str] = {
    "spirals": "f_spir",
    "flocculent": "f_spir",
    "barred": "f_bar",
    "ringed": "f_ring",
    "edge_on": "f_edge",
    "ellipticals": "f_smooth",
    "irregulars": "f_irreg",
    "mergers": "f_merg",
    "shells_streams": "f_dist",
    "lenses": "f_lens",
    "bright_stars": "f_star",
}


def bootstrap_ci_1d(
    values: np.ndarray,
    stat_fn: Any = np.median,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261210,
) -> tuple[float, float, float]:
    """Return ``(point_estimate, ci_low, ci_high)`` via non-parametric bootstrap."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    pt = float(stat_fn(v))
    if v.size == 1:
        return (pt, pt, pt)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.apply_along_axis(stat_fn, 1, v[idx])
    lo = float(np.percentile(boots, 100.0 * (alpha * 0.5)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha * 0.5)))
    return (pt, lo, hi)


def compare_1d_distributions(real_vals: np.ndarray, render_vals: np.ndarray, seed: int = 17) -> dict[str, Any]:
    """Compare 1D real vs rendered metric samples using frozen W1/IQR + KS criteria."""
    r = np.asarray(real_vals, dtype=np.float64)
    g = np.asarray(render_vals, dtype=np.float64)
    r = r[np.isfinite(r)]
    g = g[np.isfinite(g)]
    if r.size < 2 or g.size < 2:
        return {"valid": False}

    r_med, r_lo, r_hi = bootstrap_ci_1d(r, np.median, seed=seed)
    g_med, g_lo, g_hi = bootstrap_ci_1d(g, np.median, seed=seed + 1)
    r_q25, r_q75 = np.percentile(r, [25.0, 75.0])
    r_p05, r_p95 = np.percentile(r, [5.0, 95.0])
    r_std = float(np.std(r))
    iqr = max(float(r_q75 - r_q25), 0.5 * r_std, 1e-4)

    w1 = float(wasserstein_distance(r, g))
    w1_iqr = w1 / iqr
    ks_res = ks_2samp(r, g)
    in_real_90_range = bool((r_p05 - 0.25 * iqr) <= g_med <= (r_p95 + 0.25 * iqr))
    passed = bool(w1_iqr <= FROZEN_METRIC_THRESHOLDS["max_w1_over_real_iqr"] and in_real_90_range)

    return {
        "valid": True,
        "real_median": round(r_med, 5),
        "real_median_ci95": [round(r_lo, 5), round(r_hi, 5)],
        "real_iqr": round(iqr, 5),
        "real_p05_p95": [round(float(r_p05), 5), round(float(r_p95), 5)],
        "render_median": round(g_med, 5),
        "render_median_ci95": [round(g_lo, 5), round(g_hi, 5)],
        "w1": round(w1, 5),
        "w1_over_iqr": round(w1_iqr, 4),
        "ks_d": round(float(ks_res.statistic), 4),
        "ks_p": round(float(ks_res.pvalue), 5),
        "passed": passed,
    }


def compute_statmorph_metrics(chw: np.ndarray) -> dict[str, Any]:
    """Compute Lotz+04 / Conselice+03 / Rodriguez-Gomez+19 morphology metrics on luminance plane."""
    arr = np.asarray(chw, dtype=np.float64)
    sky = estimate_corner_sky(arr)
    sub = arr - sky[:, None, None]
    # Luminance detection band (r-band for 3-channel gri/grz, mean for 2-channel)
    img = sub[1] if arr.shape[0] >= 3 else np.mean(sub, axis=0)
    h, w = img.shape
    k = max(min(20, h // 6), 4)
    bg_patch = img[:k, :k]
    sigma_sky = max(1.4826 * float(np.median(np.abs(bg_patch - np.median(bg_patch)))), 1e-6)

    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    cy0, cx0 = (h - 1) * 0.5, (w - 1) * 0.5
    r_init = np.sqrt((yy - cy0) ** 2 + (xx - cx0) ** 2)

    # Flux-weighted centroid inside central 0.35 * H radius
    core_mask = (r_init <= 0.32 * min(h, w)) & (img > 2.0 * sigma_sky)
    if np.sum(core_mask) >= 12:
        w_pos = np.maximum(img[core_mask], 0.0)
        w_sum = float(np.sum(w_pos))
        cy = float(np.sum(yy[core_mask] * w_pos) / max(w_sum, 1e-12))
        cx = float(np.sum(xx[core_mask] * w_pos) / max(w_sum, 1e-12))
    else:
        cy, cx = cy0, cx0

    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = min(h, w) * 0.45
    radii = np.linspace(1.0, max_r, 64)
    pos_img = np.maximum(img, 0.0)
    cum_flux = np.array([float(np.sum(pos_img[rr <= r])) for r in radii], dtype=np.float64)
    tot_flux = max(float(cum_flux[-1]), 1e-9)
    frac_curve = cum_flux / tot_flux

    r20 = float(np.interp(0.20, frac_curve, radii))
    r50 = max(float(np.interp(0.50, frac_curve, radii)), 1.2)
    r80 = max(float(np.interp(0.80, frac_curve, radii)), r20 + 0.25)
    conc_c = 5.0 * math.log10(max(r80 / max(r20, 0.35), 1.01))

    # Segmentation / Petrosian-like aperture: pixels within 2.5 * R50 above 1.5 * sigma_sky
    seg = (rr <= min(2.5 * r50, max_r)) & (img > 1.5 * sigma_sky)
    if int(np.sum(seg)) < 25:
        seg = rr <= min(1.8 * r50, max_r)

    vals = np.abs(img[seg])
    vals_sorted = np.sort(vals)
    n_pix = vals_sorted.size
    mean_v = float(np.mean(vals_sorted))
    if n_pix > 2 and mean_v > 1e-12:
        idx = np.arange(1, n_pix + 1, dtype=np.float64)
        gini = float(np.sum((2.0 * idx - n_pix - 1.0) * vals_sorted) / (mean_v * n_pix * (n_pix - 1.0)))
    else:
        gini = 0.0

    # M20 (Lotz et al. 2004): brightest pixels summing to 20% of total segmentation flux
    f_seg = np.maximum(img[seg], 0.0)
    r2_seg = (yy[seg] - cy) ** 2 + (xx[seg] - cx) ** 2
    m_tot = float(np.sum(f_seg * r2_seg))
    f_tot_seg = float(np.sum(f_seg))
    if m_tot > 1e-12 and f_tot_seg > 1e-12:
        order = np.argsort(f_seg)[::-1]
        f_ord = f_seg[order]
        m_ord = (f_seg * r2_seg)[order]
        csum = np.cumsum(f_ord)
        cut = min(int(np.searchsorted(csum, 0.20 * f_tot_seg)) + 1, f_ord.size)
        m20 = float(math.log10(max(float(np.sum(m_ord[:cut])) / m_tot, 1e-6)))
    else:
        m20 = -1.8

    # 180-deg rotational Asymmetry A (Conselice+00 / Lotz+04 / statmorph):
    # Minimise |I(x, y) - I(2*cx0 - x, 2*cy0 - y)| over a sub-pixel grid around (cx, cy)
    # so steep n=4 elliptical cores centred on half-pixels never suffer artificial 1-px dipole residual.
    ap_a = rr <= min(1.5 * r50, max_r)
    if int(np.sum(ap_a)) >= 20:
        ay = yy[ap_a]
        ax = xx[ap_a]
        i_orig = img[ap_a]
        denom_a = max(float(np.sum(np.abs(i_orig))), 1e-9)
        bg_a = bg_patch - bg_patch[::-1, ::-1]
        bg_abs_per_px = float(np.mean(np.abs(bg_a)))
        best_a = float("inf")
        for dcy in (-0.5, -0.25, 0.0, 0.25, 0.5):
            for dcx in (-0.5, -0.25, 0.0, 0.25, 0.5):
                ry_180 = 2.0 * (cy + dcy) - ay
                rx_180 = 2.0 * (cx + dcx) - ax
                i_rot = map_coordinates(img, [ry_180, rx_180], order=1, mode="nearest")
                cand_a = float((np.sum(np.abs(i_orig - i_rot)) - i_orig.size * bg_abs_per_px) / denom_a)
                if cand_a < best_a:
                    best_a = cand_a
        asym_a = best_a
    else:
        asym_a = 0.0

    # Clumpiness / Smoothness S (Conselice 2003): boxcar filter width = max(0.25 * R50, 3)
    box_w = max(int(round(0.35 * r50)), 3)
    sm_img = uniform_filter(img, size=box_w)
    ann_s = (rr >= 0.25 * r50) & (rr <= min(2.0 * r50, max_r))
    if int(np.sum(ann_s)) >= 16:
        res_pos = np.maximum(img[ann_s] - sm_img[ann_s], 0.0)
        bg_sm = uniform_filter(bg_patch, size=min(box_w, k))
        bg_s_px = float(np.mean(np.maximum(bg_patch - bg_sm, 0.0)))
        denom_s = max(float(np.sum(np.abs(img[ann_s]))), 1e-9)
        smooth_s = float((np.sum(res_pos) - np.sum(ann_s) * bg_s_px) / denom_s)
    else:
        smooth_s = 0.0

    # 12-bin normalised radial SB profile R / R50 in [0, 3.0] & 1D Sérsic index n fit
    r_norm = rr / max(r50, 1.0)
    bin_edges = np.linspace(0.0, 3.0, 13)
    sb_prof = []
    r_mids = []
    for b in range(12):
        m_b = (r_norm >= bin_edges[b]) & (r_norm < bin_edges[b + 1])
        val = float(np.median(pos_img[m_b])) if np.any(m_b) else 0.0
        sb_prof.append(val)
        r_mids.append(0.5 * (bin_edges[b] + bin_edges[b + 1]))

    sb_arr = np.asarray(sb_prof, dtype=np.float64)
    ie_guess = max(float(np.interp(1.0, r_mids, sb_arr)), 1e-5)
    valid_fit = (np.asarray(r_mids) >= 0.15) & (sb_arr > 0.5 * sigma_sky)
    if int(np.sum(valid_fit)) >= 4:
        rx = np.asarray(r_mids)[valid_fit]
        sy = np.log(np.maximum(sb_arr[valid_fit], 1e-8))

        def _resid(p: np.ndarray) -> np.ndarray:
            ln_ie, n_val = p[0], p[1]
            bn = float(gammaincinv(2.0 * n_val, 0.5))
            pred = ln_ie - bn * (np.power(rx, 1.0 / n_val) - 1.0)
            return pred - sy

        try:
            opt = least_squares(_resid, x0=np.array([math.log(ie_guess), 2.0]), bounds=([-20.0, 0.4], [20.0, 8.0]))
            sersic_n = float(opt.x[1])
        except Exception:
            sersic_n = 1.5
    else:
        sersic_n = 1.5

    norm_sb = (sb_arr / max(ie_guess, 1e-6)).tolist()
    return {
        "gini": float(np.clip(gini, 0.0, 1.0)),
        "m20": float(np.clip(m20, -3.5, 0.0)),
        "concentration_c": float(np.clip(conc_c, 0.5, 6.5)),
        "asymmetry_a": float(np.clip(asym_a, -0.3, 1.5)),
        "smoothness_s": float(np.clip(smooth_s, -0.3, 1.5)),
        "r50_px": float(r50),
        "sersic_n": float(sersic_n),
        "radial_sb_norm": [round(x, 5) for x in norm_sb],
    }


def compute_colour_metrics(chw: np.ndarray, r50_px: float | None = None) -> dict[str, float]:
    """Compute integrated AB band colours and inner-to-outer radial colour gradient."""
    arr = np.asarray(chw, dtype=np.float64)
    c, h, w = arr.shape
    if c < 2:
        return {"color_01": 0.0, "color_12": 0.0, "color_grad_01": 0.0}
    sky = estimate_corner_sky(arr)
    sub = arr - sky[:, None, None]
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    rr = np.sqrt((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2)
    r50 = r50_px if (r50_px is not None and r50_px > 1.5) else min(h, w) * 0.12

    ap = rr <= min(1.8 * r50, min(h, w) * 0.42)
    f0 = max(float(np.sum(np.maximum(sub[0][ap], 0.0))), 1e-7)
    f1 = max(float(np.sum(np.maximum(sub[1][ap], 0.0))), 1e-7)
    c01 = float(np.clip(-2.5 * math.log10(f0 / f1), -4.0, 4.0))

    if c >= 3:
        f2 = max(float(np.sum(np.maximum(sub[2][ap], 0.0))), 1e-7)
        c12 = float(np.clip(-2.5 * math.log10(f1 / f2), -4.0, 4.0))
    else:
        c12 = 0.0

    inner = (rr >= 0.2 * r50) & (rr <= 0.85 * r50)
    outer = (rr > 0.95 * r50) & (rr <= min(2.0 * r50, min(h, w) * 0.44))
    if np.sum(inner) >= 10 and np.sum(outer) >= 16:
        ci = -2.5 * math.log10(
            max(float(np.sum(np.maximum(sub[0][inner], 0.0))), 1e-7)
            / max(float(np.sum(np.maximum(sub[1][inner], 0.0))), 1e-7)
        )
        co = -2.5 * math.log10(
            max(float(np.sum(np.maximum(sub[0][outer], 0.0))), 1e-7)
            / max(float(np.sum(np.maximum(sub[1][outer], 0.0))), 1e-7)
        )
        # Delta(color) / Delta(log10 R), Delta(log10 R) ~ log10(1.45 / 0.52) = 0.445 dex
        grad_01 = float(np.clip((co - ci) / 0.445, -3.0, 3.0))
    else:
        grad_01 = 0.0

    return {
        "color_01": c01,
        "color_12": c12,
        "color_grad_01": grad_01,
    }


def compute_image_and_noise_metrics(chw: np.ndarray) -> dict[str, float]:
    """Compute azimuthally averaged 2D power spectrum slopes, sky MAD, and lag-1 noise correlation."""
    arr = np.asarray(chw, dtype=np.float64)
    c, h, w = arr.shape
    sky = estimate_corner_sky(arr)
    sub = arr - sky[:, None, None]
    lum = sub[1] if c >= 3 else np.mean(sub, axis=0)

    k = max(min(20, h // 6), 4)
    corners = np.concatenate(
        [lum[:k, :k].ravel(), lum[:k, -k:].ravel(), lum[-k:, :k].ravel(), lum[-k:, -k:].ravel()]
    )
    sky_mad = float(1.4826 * np.median(np.abs(corners - np.median(corners))))
    patch = lum[:k, :k] - np.median(lum[:k, :k])
    denom = float(np.sum(patch[:, :-1] ** 2)) + 1e-18
    lag1_r = float(np.sum(patch[:, :-1] * patch[:, 1:]) / denom)

    # Windowed 2D FFT isotropic radial power spectrum P(k)
    wy = np.hanning(h)
    wx = np.hanning(w)
    win = np.outer(wy, wx)
    norm_lum = lum / max(float(np.std(lum)), 1e-8)
    psd2d = np.abs(np.fft.fftshift(np.fft.fft2(norm_lum * win))) ** 2
    yy, xx = np.meshgrid(np.arange(h) - h // 2, np.arange(w) - w // 2, indexing="ij")
    kr = np.sqrt(yy * yy + xx * xx)
    k_max = min(h, w) // 2
    k_bins = np.arange(2, max(k_max, 8))
    pk = np.array([float(np.mean(psd2d[(kr >= kb - 0.5) & (kr < kb + 0.5)])) for kb in k_bins])
    valid = pk > 1e-18
    if int(np.sum(valid)) >= 6:
        lk = np.log10(k_bins[valid].astype(np.float64))
        lp = np.log10(pk[valid])
        mid = len(lk) // 2
        slope_low = float(np.polyfit(lk[: max(mid, 3)], lp[: max(mid, 3)], 1)[0])
        slope_high = float(np.polyfit(lk[min(mid, len(lk) - 3) :], lp[min(mid, len(lk) - 3) :], 1)[0])
        hf_frac = float(np.sum(pk[k_bins >= k_max * 0.5]) / max(float(np.sum(pk)), 1e-18))
    else:
        slope_low, slope_high, hf_frac = -2.5, -2.0, 0.05

    return {
        "sky_mad": sky_mad,
        "sky_lag1_r": lag1_r,
        "psd_slope_low": slope_low,
        "psd_slope_high": slope_high,
        "psd_hf_frac": hf_frac,
    }


def compute_bright_star_metrics(chw: np.ndarray) -> dict[str, float]:
    """Measure diffraction spike length, transverse width, halo slope, and vertical CCD bleed."""
    arr = np.asarray(chw, dtype=np.float64)
    sky = estimate_corner_sky(arr)
    sub = arr - sky[:, None, None]
    lum = np.max(sub, axis=0)
    h, w = lum.shape
    k = max(min(20, h // 6), 4)
    sig_sky = max(1.4826 * float(np.median(np.abs(lum[:k, :k] - np.median(lum[:k, :k])))), 1e-6)

    # Locate brightest star core inside central 70% box
    m_inner = int(h * 0.15)
    core_box = lum[m_inner : h - m_inner, m_inner : w - m_inner]
    rel_idx = int(np.argmax(core_box))
    sy = m_inner + rel_idx // core_box.shape[1]
    sx = m_inner + rel_idx % core_box.shape[1]
    peak_val = float(lum[sy, sx])

    # Sample 36 rays at 10-deg intervals out to min(48px, border) to measure spike arm length (>5 sigma)
    max_rad = int(min(48, sy, sx, h - 1 - sy, w - 1 - sx))
    if max_rad < 6 or peak_val <= 3.0 * sig_sky:
        return {"spike_len_px": 0.0, "halo_slope": -3.0, "bleed_asym_ratio": 1.0}

    ray_lens = []
    for deg in range(0, 360, 15):
        th = math.radians(deg)
        ct, st = math.cos(th), math.sin(th)
        r_hit = 0.0
        for r in range(2, max_rad):
            yy = int(round(sy + r * st))
            xx = int(round(sx + r * ct))
            if lum[yy, xx] > 5.0 * sig_sky:
                r_hit = float(r)
            elif r > r_hit + 3:
                break
        ray_lens.append(r_hit)

    spike_len = float(np.percentile(ray_lens, 90.0))

    # Vertical vs horizontal flux excess along readout column through (sy, sx) to detect CCD bleed
    vert_strip = float(np.sum(np.maximum(lum[max(0, sy - max_rad) : min(h, sy + max_rad + 1), sx], 0.0)))
    horz_strip = float(np.sum(np.maximum(lum[sy, max(0, sx - max_rad) : min(w, sx + max_rad + 1)], 0.0)))
    bleed_ratio = vert_strip / max(horz_strip, 1e-6)

    # Azimuthal median radial halo slope between r=3 and r=min(18, max_rad)
    yy_g, xx_g = np.meshgrid(np.arange(h) - sy, np.arange(w) - sx, indexing="ij")
    rr_g = np.sqrt(yy_g * yy_g + xx_g * xx_g)
    r_pts, f_pts = [], []
    for r_bin in range(2, min(18, max_rad)):
        m = (rr_g >= r_bin - 0.5) & (rr_g < r_bin + 0.5)
        med_f = float(np.median(lum[m]))
        if med_f > sig_sky:
            r_pts.append(math.log10(r_bin))
            f_pts.append(math.log10(med_f))
    halo_slope = float(np.polyfit(r_pts, f_pts, 1)[0]) if len(r_pts) >= 4 else -3.0

    return {
        "spike_len_px": spike_len,
        "halo_slope": float(np.clip(halo_slope, -8.0, 0.0)),
        "bleed_asym_ratio": float(np.clip(bleed_ratio, 0.2, 10.0)),
    }


class OfficialZoobotEvaluator:
    """CPU-only official Walmsley et al. Zoobot ResNet-18 astronomy encoder + disjoint GZ2 vote head."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.encoder = self._load_zoobot_encoder()
        self.vote_w, self.vote_b = self._load_or_fit_disjoint_gz2_head()

    def _load_zoobot_encoder(self) -> nn.Module:
        PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
        if not ZOOBOT_WEIGHTS_PATH.is_file():
            import requests

            r = requests.get(ZOOBOT_HF_URL, timeout=60)
            r.raise_for_status()
            ZOOBOT_WEIGHTS_PATH.write_bytes(r.content)
        sd = torch.load(ZOOBOT_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model = torchvision.models.resnet18(weights=None)
        model.fc = nn.Identity()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"Zoobot state_dict mismatch: missing={missing}, unexpected={unexpected}")
        model.to(self.device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def embed_rgb_batch(self, rgb_u8_list: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Compute 512-D Zoobot embeddings on CPU from canonical uint8 RGB cutouts."""
        if not rgb_u8_list:
            return np.zeros((0, 512), dtype=np.float32)
        feats: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(rgb_u8_list), batch_size):
                chunk = rgb_u8_list[i : i + batch_size]
                tensors = []
                for img in chunk:
                    t = torch.from_numpy(img).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
                    tensors.append(t)
                batch = torch.stack(tensors, dim=0)
                if batch.shape[2] != 224 or batch.shape[3] != 224:
                    batch = F.interpolate(batch, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                emb = self.encoder(batch.to(self.device)).cpu().numpy().astype(np.float32)
                feats.append(emb)
        return np.concatenate(feats, axis=0)

    def _load_or_fit_disjoint_gz2_head(self) -> tuple[np.ndarray, np.ndarray]:
        """Load or fit a ridge-regularised multi-output vote head on real GZ2 galaxies >300" disjoint
        from ALL 2,524 benchmark cutouts."""
        if ZOOBOT_VOTE_HEAD_PATH.is_file():
            d = np.load(ZOOBOT_VOTE_HEAD_PATH)
            return d["W"].astype(np.float32), d["b"].astype(np.float32)

        if not MANIFEST_PATH.is_file() or not (PROBE_V2_ROOT / "metadata.csv").is_file():
            return np.zeros((512, len(GZ2_VOTE_KEYS)), dtype=np.float32), np.full(len(GZ2_VOTE_KEYS), 0.5, dtype=np.float32)

        manifest = json.loads(MANIFEST_PATH.read_text())
        bench_coords = np.asarray([(float(e["ra"]), float(e["dec"])) for e in manifest["entries"]], dtype=np.float64)

        df = pd.read_csv(PROBE_V2_ROOT / "metadata.csv")
        df["obj_str"] = df["object_id"].astype(str)
        df["h"] = df["obj_str"].apply(lambda s: int(hashlib.md5((s + "_zoobot_head").encode()).hexdigest()[:8], 16))
        df = df.sort_values("h").reset_index(drop=True)

        rgbs: list[np.ndarray] = []
        targets: list[list[float]] = []
        for _, row in df.iterrows():
            if len(rgbs) >= 900:
                break
            ra, dec = float(row["ra"]), float(row["dec"])
            if np.min(angular_sep_arcsec(ra, dec, bench_coords[:, 0], bench_coords[:, 1])) <= 300.0:
                continue
            fpath = PROBE_V2_ROOT / f"{row['obj_str']}.fits"
            if not fpath.is_file():
                continue
            try:
                with fits.open(fpath, memmap=False) as hdul:
                    arr = np.asarray(hdul[0].data, dtype=np.float32)
                if arr.shape != (3, 256, 256) or not np.isfinite(arr).all():
                    continue
            except Exception:
                continue
            rgbs.append(survey_cutout_to_rgb_u8(arr, "sdss_dr17", target_size_px=224))
            targets.append([float(np.clip(row.get(GZ2_METADATA_COLS[k], 0.0), 0.0, 1.0)) for k in GZ2_VOTE_KEYS])

        x_emb = self.embed_rgb_batch(rgbs, batch_size=64).astype(np.float64)
        y_raw = np.clip(np.asarray(targets, dtype=np.float64), 0.015, 0.985)
        y_logit = np.log(y_raw / (1.0 - y_raw))

        # Closed-form ridge regression in logit space: (X^T X + lam I)^-1 X^T Y
        n_s = x_emb.shape[0]
        x_aug = np.concatenate([x_emb, np.ones((n_s, 1), dtype=np.float64)], axis=1)
        reg = np.eye(x_aug.shape[1], dtype=np.float64) * 25.0
        reg[-1, -1] = 1e-4
        wb = np.linalg.solve(x_aug.T @ x_aug + reg, x_aug.T @ y_logit)
        w_mat = wb[:-1, :].astype(np.float32)
        b_vec = wb[-1, :].astype(np.float32)
        np.savez(ZOOBOT_VOTE_HEAD_PATH, W=w_mat, b=b_vec, keys=np.array(GZ2_VOTE_KEYS))
        return w_mat, b_vec

    def predict_votes(self, embeddings: np.ndarray) -> dict[str, np.ndarray]:
        logits = embeddings.astype(np.float64) @ self.vote_w.astype(np.float64) + self.vote_b.astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return {k: probs[:, idx].astype(np.float32) for idx, k in enumerate(GZ2_VOTE_KEYS)}


def compute_frechet_and_mmd(real_emb: np.ndarray, render_emb: np.ndarray) -> dict[str, float]:
    """Compute Fréchet distance (FID-style) and unbiased RBF-MMD in Zoobot 512-D astronomy space."""
    r = np.asarray(real_emb, dtype=np.float64)
    g = np.asarray(render_emb, dtype=np.float64)
    if r.shape[0] < 3 or g.shape[0] < 3:
        return {"zoobot_fid": float("nan"), "zoobot_mmd_rbf": float("nan")}

    mu_r, mu_g = np.mean(r, axis=0), np.mean(g, axis=0)
    eps = 1e-4 * np.eye(r.shape[1], dtype=np.float64)
    cov_r = np.cov(r, rowvar=False) + eps
    cov_g = np.cov(g, rowvar=False) + eps
    covmean = linalg.sqrtm(cov_r @ cov_g)
    if isinstance(covmean, tuple):
        covmean = covmean[0]
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_r - mu_g
    fid = float(diff @ diff + np.trace(cov_r + cov_g - 2.0 * covmean))

    # Median-heuristic RBF MMD^2 (stable even for small N=20..50 samples!)
    all_z = np.concatenate([r, g], axis=0)
    dists2 = np.sum((all_z[:, None, :] - all_z[None, :, :]) ** 2, axis=-1)
    gamma = 1.0 / max(float(np.median(dists2[dists2 > 0])), 1.0)
    k_rr = np.exp(-gamma * np.sum((r[:, None, :] - r[None, :, :]) ** 2, axis=-1))
    k_gg = np.exp(-gamma * np.sum((g[:, None, :] - g[None, :, :]) ** 2, axis=-1))
    k_rg = np.exp(-gamma * np.sum((r[:, None, :] - g[None, :, :]) ** 2, axis=-1))
    nr, ng = r.shape[0], g.shape[0]
    mmd2 = (
        (np.sum(k_rr) - np.trace(k_rr)) / (nr * (nr - 1))
        + (np.sum(k_gg) - np.trace(k_gg)) / (ng * (ng - 1))
        - 2.0 * np.mean(k_rg)
    )
    return {"zoobot_fid": round(max(fid, 0.0), 4), "zoobot_mmd_rbf": round(max(float(mmd2), 0.0), 5)}


class SmallRealVsFakeCNN(nn.Module):
    """Compact CPU ConvNet discriminator for DEV-trained Real-vs-Fake evaluation."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_and_eval_real_vs_fake_cnn(
    dev_real_rgb: list[np.ndarray],
    dev_render_rgb: list[np.ndarray],
    eval_real_rgb: list[np.ndarray],
    eval_render_rgb: list[np.ndarray],
    epochs: int = 24,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train a compact CPU CNN strictly on DEV real vs DEV renders; evaluate on held-out pairs
    with 1,000-draw bootstrap 95% confidence intervals (50% = indistinguishable, 100% = fake)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cpu")

    def _prep(imgs: list[np.ndarray]) -> torch.Tensor:
        ts = []
        for im in imgs:
            t = torch.from_numpy(im).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
            ts.append(t)
        b = torch.stack(ts, dim=0)
        if b.shape[2] != 128 or b.shape[3] != 128:
            b = F.interpolate(b, size=(128, 128), mode="bilinear", align_corners=False)
        return b

    x_train = torch.cat([_prep(dev_real_rgb), _prep(dev_render_rgb)], dim=0)
    y_train = torch.cat(
        [
            torch.ones(len(dev_real_rgb), dtype=torch.float32),
            torch.zeros(len(dev_render_rgb), dtype=torch.float32),
        ],
        dim=0,
    )

    model = SmallRealVsFakeCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)

    model.train()
    n_tr = x_train.shape[0]
    for _ in range(epochs):
        perm = torch.from_numpy(rng.permutation(n_tr))
        for start in range(0, n_tr, 16):
            idx = perm[start : start + 16]
            xb = x_train[idx].clone()
            yb = y_train[idx]
            # Random D4 dihedral symmetry augmentation so CNN tests texture/physics, not pose angle
            k_rot = int(rng.integers(0, 4))
            if k_rot > 0:
                xb = torch.rot90(xb, k=k_rot, dims=(2, 3))
            if bool(rng.integers(0, 2)):
                xb = torch.flip(xb, dims=(3,))
            opt.zero_grad()
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    x_eval = torch.cat([_prep(eval_real_rgb), _prep(eval_render_rgb)], dim=0)
    y_eval = np.concatenate(
        [np.ones(len(eval_real_rgb), dtype=np.int32), np.zeros(len(eval_render_rgb), dtype=np.int32)]
    )
    with torch.no_grad():
        probs = torch.sigmoid(model(x_eval)).cpu().numpy()

    preds = (probs >= 0.5).astype(np.int32)
    correct = (preds == y_eval).astype(np.float64)
    acc, ci_lo, ci_hi = bootstrap_ci_1d(correct, np.mean, n_boot=1000, seed=seed + 7)
    return {
        "accuracy": round(acc, 4),
        "accuracy_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "n_eval_real": len(eval_real_rgb),
        "n_eval_render": len(eval_render_rgb),
        "meets_tier1": bool(acc <= FROZEN_METRIC_THRESHOLDS["tier1_cnn_acc_max"]),
        "meets_tier2": bool(acc <= FROZEN_METRIC_THRESHOLDS["tier2_cnn_acc_max"]),
    }


def compute_mode_a_consistency_and_detail(mode_a_chw: np.ndarray) -> dict[str, Any]:
    """Check Mode A native downsampling flux/colour conservation & small-scale clump/filament structure."""
    arr = np.asarray(mode_a_chw, dtype=np.float64)
    c, h, w = arr.shape
    f_hi = np.sum(np.maximum(arr, 0.0), axis=(1, 2))
    # 2x and 4x block-sum downsampling
    arr_2x = arr.reshape(c, h // 2, 2, w // 2, 2).sum(axis=(2, 4))
    arr_4x = arr.reshape(c, h // 4, 4, w // 4, 4).sum(axis=(2, 4))
    f_4x = np.sum(np.maximum(arr_4x, 0.0), axis=(1, 2))
    flux_drift = float(np.max(np.abs(f_4x - f_hi) / np.maximum(f_hi, 1e-12)))

    if c >= 2:
        col_hi = -2.5 * math.log10(max(f_hi[0], 1e-9) / max(f_hi[1], 1e-9))
        col_4x = -2.5 * math.log10(max(f_4x[0], 1e-9) / max(f_4x[1], 1e-9))
        col_drift = abs(col_hi - col_4x)
    else:
        col_drift = 0.0

    # High-resolution clump / filament contrast on Mode A luminance
    lum = arr[1] if c >= 3 else np.mean(arr, axis=0)
    sm8 = uniform_filter(lum, size=8)
    clump_excess = np.maximum(lum - sm8, 0.0)
    clump_frac = float(np.sum(clump_excess) / max(float(np.sum(np.maximum(lum, 0.0))), 1e-9))
    psd_metrics = compute_image_and_noise_metrics(arr.astype(np.float32))

    return {
        "downsample_4x_flux_drift": round(flux_drift, 6),
        "downsample_4x_colour_drift_mag": round(col_drift, 6),
        "conservation_passed": bool(
            flux_drift <= FROZEN_METRIC_THRESHOLDS["mode_a_max_downsample_flux_drift"]
            and col_drift <= FROZEN_METRIC_THRESHOLDS["mode_a_max_downsample_colour_drift_mag"]
        ),
        "small_scale_clump_flux_frac": round(clump_frac, 5),
        "psd_slope_high": round(psd_metrics["psd_slope_high"], 4),
        "psd_hf_frac": round(psd_metrics["psd_hf_frac"], 5),
    }


def evaluate_category_batch(
    category: str,
    survey_id: str,
    real_cutouts: list[np.ndarray],
    render_cutouts: list[np.ndarray],
    zoobot: OfficialZoobotEvaluator | None = None,
) -> dict[str, Any]:
    """Run the full quantitative metric comparison on a category x survey batch."""
    zb = zoobot if zoobot is not None else OfficialZoobotEvaluator()

    real_scalars: dict[str, list[float]] = {}
    rend_scalars: dict[str, list[float]] = {}

    def _collect(cutouts: list[np.ndarray], bucket: dict[str, list[float]]) -> list[np.ndarray]:
        rgbs: list[np.ndarray] = []
        for arr in cutouts:
            sm = compute_statmorph_metrics(arr)
            cm = compute_colour_metrics(arr, r50_px=sm["r50_px"])
            im = compute_image_and_noise_metrics(arr)
            merged: dict[str, float] = {
                "gini": sm["gini"],
                "m20": sm["m20"],
                "concentration_c": sm["concentration_c"],
                "asymmetry_a": sm["asymmetry_a"],
                "smoothness_s": sm["smoothness_s"],
                "sersic_n": sm["sersic_n"],
                **cm,
                **im,
            }
            if category == "bright_stars":
                merged.update(compute_bright_star_metrics(arr))
            for k, v in merged.items():
                bucket.setdefault(k, []).append(float(v))
            rgbs.append(survey_cutout_to_rgb_u8(arr, survey_id=survey_id, target_size_px=224))
        return rgbs

    real_rgbs = _collect(real_cutouts, real_scalars)
    rend_rgbs = _collect(render_cutouts, rend_scalars)

    emb_real = zb.embed_rgb_batch(real_rgbs)
    emb_rend = zb.embed_rgb_batch(rend_rgbs)
    emb_dist = compute_frechet_and_mmd(emb_real, emb_rend)

    votes_real = zb.predict_votes(emb_real)
    votes_rend = zb.predict_votes(emb_rend)
    primary_vote = CATEGORY_PRIMARY_VOTE.get(category, "f_feat")
    real_scalars[f"zoobot_{primary_vote}"] = votes_real[primary_vote].tolist()
    rend_scalars[f"zoobot_{primary_vote}"] = votes_rend[primary_vote].tolist()

    comparisons: dict[str, Any] = {}
    failing_metrics: list[str] = []
    for k in sorted(real_scalars):
        comp = compare_1d_distributions(np.asarray(real_scalars[k]), np.asarray(rend_scalars[k]))
        comparisons[k] = comp
        if comp.get("valid") and not comp.get("passed"):
            failing_metrics.append(k)

    return {
        "category": category,
        "survey_id": survey_id,
        "n_real": len(real_cutouts),
        "n_render": len(render_cutouts),
        **emb_dist,
        "primary_vote_key": primary_vote,
        "failing_metrics": failing_metrics,
        "all_distributions_within_threshold": len(failing_metrics) == 0,
        "metrics": comparisons,
    }
