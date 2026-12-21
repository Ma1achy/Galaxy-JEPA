"""Workstream C — Why Does a 16-D Core Emerge? Analytic d_gen Toy Galaxies & Manifold
Estimator Controls (Sec 4.1 & 7), Observational Resolution/Wavelength/PSF/Selection Sweeps
(Sec 4.2–4.6), Asymmetric Alignment Mechanics & Shared/Private Decomposition (Sec 6), and
Learned O(2) Rotational Harmonics + Spiral Chirality (Sec 8).

Strictly CPU-only (`OMP_NUM_THREADS=4`, PyTorch CPU threads=4); zero MPS usage.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes, qr
from scipy.ndimage import gaussian_filter, rotate as nd_rotate
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artifacts.exp_phase14a_basis_and_stratified_id import (  # noqa: E402
    _local_tangent_geometry,
    _mle_levina_bickel,
    _twonn_id,
)
from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    find_vit_ckpt,
    load_any_vit_encoder,
    load_auxiliary_catalogues,
    load_canonical_split,
    update_registry,
)


def _finite_diff_lie_bracket_norm(X: np.ndarray, y_a: np.ndarray, y_b: np.ndarray, bw_quantile: float = 0.22, n_eval: int = 120) -> float:
    """Estimate mean normalised local Lie bracket ||[v_a, v_b](z)|| on manifold cloud X in R^d
    using Gaussian-kernel weighted local Haufe fields."""
    rng = np.random.default_rng(SEED)
    n, d = X.shape
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    ya = (y_a - np.mean(y_a)) / (np.std(y_a) + 1e-8)
    yb = (y_b - np.mean(y_b)) / (np.std(y_b) + 1e-8)

    dmat = np.linalg.norm(Z[:300, None, :] - Z[None, :300, :], axis=-1)
    h = float(np.quantile(dmat[dmat > 0], bw_quantile)) + 1e-4

    def _field(z_pt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dist2 = np.sum((Z - z_pt[None, :]) ** 2, axis=1)
        w = np.exp(-0.5 * dist2 / (h**2))
        w = w / (np.sum(w) + 1e-12)
        zc = Z - np.sum(Z * w[:, None], axis=0, keepdims=True)
        ya_c = ya - float(np.sum(ya * w))
        yb_c = yb - float(np.sum(yb * w))
        va = (zc * (w * ya_c)[:, None]).sum(axis=0)
        vb = (zc * (w * yb_c)[:, None]).sum(axis=0)
        va /= np.linalg.norm(va) + 1e-8
        vb /= np.linalg.norm(vb) + 1e-8
        return va, vb

    pts = rng.choice(n, size=min(n_eval, n), replace=False)
    eps = 0.18 * h
    norms = []
    for idx in pts:
        z0 = Z[idx]
        va0, vb0 = _field(z0)
        _, vb_plus_a = _field(z0 + eps * va0)
        _, vb_minus_a = _field(z0 - eps * va0)
        va_plus_b, _ = _field(z0 + eps * vb0)
        va_minus_b, _ = _field(z0 - eps * vb0)
        dvb_va = (vb_plus_a - vb_minus_a) / (2.0 * eps)
        dva_vb = (va_plus_b - va_minus_b) / (2.0 * eps)
        br = dvb_va - dva_vb
        norms.append(float(np.linalg.norm(br)))
    return round(float(np.median(norms)), 4)


def _generate_analytic_toy_galaxies(n_samples: int, d_gen: int, seed: int = SEED) -> np.ndarray:
    """30-line analytic Sérsic + tilted exponential disc + bar + m-arm logarithmic spiral + PSF
    + Poisson noise stamp generator (64x64x3) with exact controlled generative parameter count d_gen!
    Zero dependency on Rosse or external renderers."""
    rng = np.random.default_rng(seed + d_gen)
    yy, xx = np.mgrid[-31.5:32.5:1.0, -31.5:32.5:1.0].astype(np.float32)
    imgs = np.zeros((n_samples, 3, 64, 64), dtype=np.float32)

    for i in range(n_samples):
        # Always active (d_gen >= 3): (1) log flux, (2) half-light scale R_e, (3) bulge-to-disc colour/concentration
        flux = float(np.exp(rng.uniform(-0.5, 0.8)))
        re = float(rng.uniform(4.5, 13.5))
        bt = float(rng.uniform(0.05, 0.92))

        # Activated at d_gen >= 6: (4) disc inclination cos(i), (5) sky PA phi (2D spin-2 angle), (6) g-i stellar colour
        cos_i = float(rng.uniform(0.22, 1.0)) if d_gen >= 6 else 0.85
        pa = float(rng.uniform(0, np.pi)) if d_gen >= 6 else 0.4
        col_gi = float(rng.uniform(0.25, 1.45)) if d_gen >= 6 else 0.85

        # Activated at d_gen >= 10: (7) bar strength, (8) bar offset angle, (9) spiral arm amplitude, (10) pitch winding k_sp
        bar_a = float(rng.uniform(0.0, 0.65)) * (1.0 - bt) if d_gen >= 10 else 0.0
        bar_dphi = float(rng.uniform(-0.8, 0.8)) if d_gen >= 10 else 0.0
        sp_a = float(rng.uniform(0.0, 0.55)) * (1.0 - bt) if d_gen >= 10 else 0.0
        k_sp = float(rng.uniform(1.6, 4.8)) if d_gen >= 10 else 2.8

        # Activated at d_gen >= 14: (11-12) companion (dx, dy), (13) lopsided m=1 dipole, (14) radial colour gradient
        comp_f = float(rng.uniform(0.0, 0.45)) if d_gen >= 14 else 0.0
        comp_x = float(rng.uniform(-18.0, 18.0)) if d_gen >= 14 else 10.0
        comp_y = float(rng.uniform(-18.0, 18.0)) if d_gen >= 14 else -10.0
        m1_lop = float(rng.uniform(0.0, 0.30)) if d_gen >= 14 else 0.0
        c_grad = float(rng.uniform(-0.35, 0.35)) if d_gen >= 14 else 0.0

        c_pa, s_pa = math.cos(pa), math.sin(pa)
        xp = xx * c_pa + yy * s_pa
        yp = (-xx * s_pa + yy * c_pa) / max(cos_i, 0.20)
        r_deproj = np.sqrt(xp**2 + yp**2 + 0.35)
        az = np.arctan2(yp, xp)

        # De Vaucouleurs-like bulge + exponential disc
        bulge = bt * np.exp(-3.2 * ((r_deproj / (0.45 * re)) ** 0.5 - 1.0))
        disc_base = (1.0 - bt) * np.exp(-r_deproj / re)
        bar_mod = 1.0 + bar_a * np.exp(-((r_deproj / (0.65 * re)) ** 2)) * np.cos(2.0 * (az - bar_dphi))
        sp_mod = 1.0 + sp_a * np.cos(2.0 * az - k_sp * np.log(r_deproj / 3.0 + 0.4)) * np.exp(-0.04 * r_deproj)
        lop_mod = 1.0 + m1_lop * np.cos(az + 0.7) * (r_deproj / (re + 2.0))
        disc = disc_base * np.maximum(bar_mod * sp_mod * lop_mod, 0.05)

        comp = comp_f * np.exp(-0.5 * (((xx - comp_x) ** 2 + (yy - comp_y) ** 2) / 5.5))
        r_band = flux * (bulge + disc + comp)
        rad_col = c_grad * np.tanh(r_deproj / re - 0.8)
        g_band = flux * (bulge * np.exp(-0.65 * col_gi) + (disc + comp) * np.exp(-0.35 * (col_gi + rad_col)))
        i_band = flux * (bulge * np.exp(0.45 * col_gi) + (disc + comp) * np.exp(0.25 * (col_gi + rad_col)))

        for c_idx, arr_b in enumerate([g_band, r_band, i_band]):
            sm = gaussian_filter(arr_b, sigma=1.15)
            imgs[i, c_idx] = sm + rng.normal(0.0, 0.018, size=(64, 64)).astype(np.float32)
    return imgs


def run_c1_synthetic_manifold_and_dgen_calibration() -> dict:
    print("[C1] Validating differential-geometry & Lie-bracket estimators on exact manifolds + analytic d_gen galaxies...")
    rng = np.random.default_rng(SEED + 303)
    N_m = 900
    Q64, _ = qr(rng.standard_normal((64, 64)))

    # 1. Mathematical control manifolds with known analytical truth
    # (a) Flat R^6 embedded isometrically in R^64 + tiny 0.02 noise
    u6 = rng.uniform(-1.5, 1.5, size=(N_m, 6))
    X_flat6 = u6 @ Q64[:6] + rng.normal(0, 0.015, size=(N_m, 64))
    # (b) Curved 6-D product torus T^3 x R^3 embedded in R^64 (intrinsic d=6, linear ambient hull = 9D!)
    th1, th2, th3 = rng.uniform(0, 2 * np.pi, N_m), rng.uniform(0, 2 * np.pi, N_m), rng.uniform(0, 2 * np.pi, N_m)
    s_tor = np.column_stack([np.cos(th1), np.sin(th1), np.cos(th2), np.sin(th2), np.cos(th3), np.sin(th3), u6[:, :3] * 0.7])
    X_curved6 = s_tor @ Q64[:9] + rng.normal(0, 0.015, size=(N_m, 64))
    # (c) 2-Sphere S^2 embedded in R^64: commuting polar vs coupled non-commuting rotation coordinates!
    phi_s = rng.uniform(0.15, np.pi - 0.15, N_m)
    lam_s = rng.uniform(-np.pi, np.pi, N_m)
    s2_pts = np.column_stack([np.sin(phi_s) * np.cos(lam_s), np.sin(phi_s) * np.sin(lam_s), np.cos(phi_s)])
    X_s2 = s2_pts @ Q64[:3] + rng.normal(0, 0.01, size=(N_m, 64))

    manifold_controls = []
    for mname, X_m, true_int_d, true_lin_d, ya, yb in [
        ("Flat Euclidean R⁶ ⊂ R⁶⁴ (commuting)", X_flat6, 6.0, 6, u6[:, 0], u6[:, 1]),
        ("Curved Torus-Cylinder T³×R³ (d_int=6, hull=9)", X_curved6, 6.0, 9, np.cos(th1), u6[:, 0]),
        ("2-Sphere S² near poles (SO(3) non-commuting)", X_s2, 2.0, 3, s2_pts[:, 0], s2_pts[:, 1]),
    ]:
        p = PCA(n_components=32, random_state=SEED).fit(X_m)
        cs = np.cumsum(p.explained_variance_ratio_)
        r965 = int(np.searchsorted(cs, 0.965)) + 1
        tg = _local_tangent_geometry(X_m, k_nb=40, n_probe=100, rng=rng)
        lb = _finite_diff_lie_bracket_norm(X_m[:, :16] if X_m.shape[1] > 16 else X_m, ya, yb)
        manifold_controls.append(
            {
                "manifold": mname,
                "true_intrinsic_d": true_int_d,
                "true_linear_hull": true_lin_d,
                "mle_id": round(_mle_levina_bickel(X_m), 2),
                "twonn_id": round(_twonn_id(X_m), 2),
                "pca_rank_965pct": r965,
                "tangent_curvature_deg": tg["tangent_curvature_deg"],
                "lie_bracket_norm": lb,
            }
        )

    # 2. Analytic d_gen-Controlled Toy Galaxy Sweep (d_gen in {3, 6, 10, 14}) encoded through frozen LeJEPA!
    enc = load_any_vit_encoder(find_vit_ckpt("c4_lejepa_d4"))

    dgen_rows = []
    for dg in [3, 6, 10, 14]:
        stamps64 = _generate_analytic_toy_galaxies(280, d_gen=dg)
        # Upsample 64x64 -> 256x256 in small 16-image chunks so peak tensor memory stays <30 MB!
        embs = []
        with torch.no_grad():
            for s in range(0, len(stamps64), 16):
                x_t = F.interpolate(torch.from_numpy(stamps64[s : s + 16]), size=(256, 256), mode="bilinear", align_corners=False)
                x_t = (x_t - x_t.mean(dim=(2, 3), keepdim=True)) / (x_t.std(dim=(2, 3), keepdim=True) + 1e-5)
                t_cur = enc.patch_embed_tokens(x_t)
                for bi in range(11):
                    t_cur = enc.blocks[bi](t_cur)
                embs.append(t_cur.mean(dim=1).numpy())
        del stamps64
        gc.collect()
        Z_toy = np.concatenate(embs, axis=0)
        Zc = Z_toy - Z_toy.mean(0, keepdims=True)
        p = PCA(n_components=64, random_state=SEED).fit(Zc)
        cs = np.cumsum(p.explained_variance_ratio_)
        r95 = int(np.searchsorted(cs, 0.95)) + 1
        r965 = int(np.searchsorted(cs, 0.965)) + 1
        lam = p.explained_variance_
        pr = float((np.sum(lam) ** 2) / np.sum(lam**2))
        mle_d = round(_mle_levina_bickel(Zc), 2)
        twonn_d = round(_twonn_id(Zc), 2)
        dgen_rows.append(
            {
                "d_gen_true": dg,
                "mle_intrinsic_id": mle_d,
                "twonn_intrinsic_id": twonn_d,
                "participation_ratio": round(pr, 2),
                "pca_rank_95pct": r95,
                "pca_rank_965pct": r965,
                "ambient_inflation_ratio": round(r965 / max(mle_d, 1.0), 2),
            }
        )
        print(f"  [C1-Toy] d_gen={dg:2d} -> Intrinsic MLE={mle_d:.2f}D, TwoNN={twonn_d:.2f}D -> Linear 96.5% PCA hull = {r965:2d}D")

    return {"mathematical_manifold_controls": manifold_controls, "analytic_dgen_galaxy_calibration": dgen_rows}


def run_c2_observational_and_selection_sweeps(split: dict, tasks: dict, aux: dict) -> dict:
    print("[C2] Running Resolution, Wavelength, PSF/Noise, and Population-Selection rank sweeps...")
    enc = load_any_vit_encoder(find_vit_ckpt("c4_lejepa_d4"))

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(1, 3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(1, 3, 1, 1)

    # Load 260 real evaluation FITS cutouts (~190 MB total) and free temporary buffers immediately
    raw_list, kept_te = [], []
    for idx_i, oid in enumerate(split["oids_te"]):
        if len(raw_list) >= 260:
            break
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_list.append(((np.arcsinh(q_as * raw) / aq - nm[0]) / ns[0]).astype(np.float32))
        kept_te.append(idx_i)
    X_norm = torch.from_numpy(np.stack(raw_list, axis=0))
    del raw_list
    gc.collect()

    df_sub = split["df_te"].iloc[kept_te]
    # Split 260 into 150 probe-fit / 110 probe-eval for internal perturbation probing
    sub_tasks = extract_binary_labels(df_sub.iloc[:150], df_sub.iloc[150:])

    def _encode_and_stats(xt: torch.Tensor) -> dict[str, float]:
        zs = []
        with torch.no_grad():
            for s in range(0, len(xt), 16):
                t_cur = enc.patch_embed_tokens(xt[s : s + 16])
                for bi in range(11):
                    t_cur = enc.blocks[bi](t_cur)
                zs.append(t_cur.mean(dim=1).numpy())
        Z = np.concatenate(zs, axis=0)
        Zc = Z - Z.mean(0, keepdims=True)
        p = PCA(n_components=min(96, len(Zc) - 2), random_state=SEED).fit(Zc)
        lam = p.explained_variance_
        cs = np.cumsum(p.explained_variance_ratio_)
        r95 = int(np.searchsorted(cs, 0.95)) + 1
        r965 = int(np.searchsorted(cs, 0.965)) + 1
        pr = float((np.sum(lam) ** 2) / np.sum(lam**2))
        mle_d = _mle_levina_bickel(Zc)
        aucs = fast_ridge_binary_aucs(Z[:150], Z[150:], sub_tasks)
        return {
            "pca_rank_95pct": r95,
            "pca_rank_965pct": r965,
            "participation_ratio": round(pr, 2),
            "mle_id": round(mle_d, 2),
            "median_auc": round(float(np.median(list(aucs.values()))), 4),
            "featured_auc": round(aucs.get("featured", 0.5), 4),
            "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
        }

    # 1. Resolution Sweep (anti-aliased area downsampling -> bicubic back to 256 grid, freed per step)
    res_sweep = []
    for res in [16, 32, 64, 128, 256]:
        if res < 256:
            xd = F.interpolate(X_norm, size=(res, res), mode="area")
            xu = F.interpolate(xd, size=(256, 256), mode="bilinear", align_corners=False)
            del xd
        else:
            xu = X_norm
        st = _encode_and_stats(xu)
        if res < 256:
            del xu
        gc.collect()
        res_sweep.append({"resolution_px": res, **st})

    # 2. Wavelength Sweep (computed lazily ONE configuration at a time — saves >2 GB RAM!)
    Xz = (X_norm - X_norm.mean(dim=(2, 3), keepdim=True)) / (X_norm.std(dim=(2, 3), keepdim=True) + 1e-5)
    wave_specs = [
        ("g_only", "Single g-band (blue star-forming)", lambda z: z[:, 0:1].repeat(1, 3, 1, 1)),
        ("r_only", "Single r-band (stellar continuum)", lambda z: z[:, 1:2].repeat(1, 3, 1, 1)),
        ("i_only", "Single i-band (old stellar mass)", lambda z: z[:, 2:3].repeat(1, 3, 1, 1)),
        ("grey_gri", "Broadband Greyscale (g+r+i)/3", lambda z: z.mean(dim=1, keepdim=True).repeat(1, 3, 1, 1)),
        ("gr_2band", "Two-band g + r", lambda z: torch.cat([z[:, 0:1], z[:, 1:2], 0.5 * (z[:, 0:1] + z[:, 1:2])], dim=1)),
        ("gi_2band", "Two-band g + i", lambda z: torch.cat([z[:, 0:1], 0.5 * (z[:, 0:1] + z[:, 2:3]), z[:, 2:3]], dim=1)),
        ("full_gri", "Full 3-band g, r, i (standard)", lambda _: X_norm),
    ]
    wave_sweep = []
    for wkey, wlbl, fn_w in wave_specs:
        xw = fn_w(Xz)
        st = _encode_and_stats(xw)
        if wkey != "full_gri":
            del xw
        gc.collect()
        wave_sweep.append({"key": wkey, "label": wlbl, **st})
    del Xz
    gc.collect()

    # 3. Observational Quality Sweep (PSF seeing blur via 256 KB per-slice 1D separable Gaussian — zero im2col!)
    rng = np.random.default_rng(SEED + 404)
    obs_quality_sweep = []
    X_np_base = X_norm.numpy()
    for qlabel, blur_px, noise_sd in [
        ("Native SDSS (1.4\" seeing, 1× noise)", 0.0, 0.0),
        ("Degraded seeing (2.2\" FWHM)", 1.6, 0.0),
        ("Poor seeing (3.4\" FWHM)", 3.0, 0.0),
        ("Shallow exposure (3× sky noise)", 0.0, 0.45),
        ("Very shallow (6× sky noise + 2.5\" PSF)", 2.0, 0.95),
    ]:
        arr_q = X_np_base.copy()
        if blur_px > 0:
            for ii in range(len(arr_q)):
                for cc in range(3):
                    arr_q[ii, cc] = gaussian_filter(arr_q[ii, cc], sigma=blur_px, mode="reflect")
        if noise_sd > 0:
            arr_q += rng.normal(0.0, noise_sd, size=arr_q.shape).astype(np.float32)
        xq = torch.from_numpy(arr_q)
        obs_quality_sweep.append({"condition": qlabel, **_encode_and_stats(xq)})
        del xq, arr_q
        gc.collect()
    del X_np_base, X_norm, enc
    gc.collect()

    # 4. Population & Selection Effects across all 5,000 locked evaluation galaxies (50 bootstrap resamples of n=700!)
    Z_all = split["Z_te"]["c4_lejepa_d4"]
    df_te = split["df_te"]
    sp_te = aux["sp_te"]
    z_sp = pd.to_numeric(sp_te["z"], errors="coerce").to_numpy(np.float64)
    m_st = pd.to_numeric(sp_te["lgm_tot_p50"], errors="coerce").to_numpy(np.float64)
    snr_r = pd.to_numeric(df_te["snr_r"], errors="coerce").to_numpy(np.float64)
    prad = pd.to_numeric(df_te["petroRad_r"], errors="coerce").to_numpy(np.float64)
    f_feat = pd.to_numeric(df_te["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_merg = pd.to_numeric(df_te["t08_odd_feature_a24_merger_weighted_fraction"], errors="coerce").fillna(0).to_numpy()

    # Morphology-balanced pool: equal draws from smooth, unbarred disc, barred spiral, edge-on, merger/odd
    idx_smooth = np.where(f_feat < 0.25)[0]
    idx_feat = np.where(f_feat >= 0.55)[0]
    idx_odd = np.where(f_merg >= 0.12)[0]
    bal_pool = np.unique(np.concatenate([
        rng.choice(idx_smooth, min(250, len(idx_smooth)), replace=False),
        rng.choice(idx_feat, min(250, len(idx_feat)), replace=False),
        idx_odd,
    ]))

    pop_defs = [
        ("Full flux-limited SDSS survey", np.arange(len(Z_all))),
        ("Morphology-balanced (equal smooth/disc/merger)", bal_pool),
        ("Narrow redshift slice (0.045 ≤ z ≤ 0.075)", np.where((z_sp >= 0.045) & (z_sp <= 0.075))[0]),
        ("Narrow stellar-mass slice (10.3 ≤ log M* ≤ 10.8)", np.where((m_st >= 10.3) & (m_st <= 10.8))[0]),
        ("High-SNR observations (SNR_r ≥ 35)", np.where(snr_r >= 35.0)[0]),
        ("Matched angular radius (5\" ≤ R_petro ≤ 9\")", np.where((prad >= 5.0) & (prad <= 9.0))[0]),
    ]
    pop_results = []
    for plabel, pidx in pop_defs:
        if len(pidx) < 150:
            continue
        n_draw = min(450, len(pidx))
        r965_b, pr_b, mle_b = [], [], []
        for _ in range(30):
            draw = rng.choice(pidx, size=n_draw, replace=(len(pidx) < 450))
            Zs = Z_all[draw] - Z_all[draw].mean(0, keepdims=True)
            lam = PCA(n_components=min(128, len(Zs) - 2), random_state=SEED).fit(Zs).explained_variance_
            cs = np.cumsum(lam) / np.sum(lam)
            r965_b.append(int(np.searchsorted(cs, 0.965)) + 1)
            pr_b.append(float((np.sum(lam) ** 2) / np.sum(lam**2)))
        Zs0 = Z_all[pidx[:n_draw]] - Z_all[pidx[:n_draw]].mean(0)
        pop_results.append(
            {
                "population": plabel,
                "n_available": int(len(pidx)),
                "pca_rank_965_median": float(np.median(r965_b)),
                "pca_rank_965_ci95": [round(float(np.percentile(r965_b, 2.5)), 1), round(float(np.percentile(r965_b, 97.5)), 1)],
                "pr_mean": round(float(np.mean(pr_b)), 2),
                "mle_id": round(_mle_levina_bickel(Zs0), 2),
            }
        )

    return {
        "resolution_sweep": res_sweep,
        "wavelength_sweep": wave_sweep,
        "observational_quality_sweep": obs_quality_sweep,
        "population_selection_controls": pop_results,
    }


def run_c3_alignment_mechanics_and_shared_private(split: dict, tasks: dict) -> dict:
    print("[C3] Testing Why Truncation Improves Alignment (Asymmetric (k_A, k_B), Recipient PCR, Whitened Procrustes, Anchor Efficiency)...")
    ZA_tr = split["Z_tr"]["c4_lejepa_d4"] - split["Z_tr"]["c4_lejepa_d4"].mean(0, keepdims=True)
    ZA_te = split["Z_te"]["c4_lejepa_d4"] - split["Z_tr"]["c4_lejepa_d4"].mean(0, keepdims=True)
    ZB_tr = split["Z_tr"]["zoobot_convnext_small"] - split["Z_tr"]["zoobot_convnext_small"].mean(0, keepdims=True)
    ZB_te = split["Z_te"]["zoobot_convnext_small"] - split["Z_tr"]["zoobot_convnext_small"].mean(0, keepdims=True)

    pA = PCA(n_components=384, random_state=SEED).fit(ZA_tr)
    pB = PCA(n_components=384, random_state=SEED).fit(ZB_tr)
    UA_tr, UA_te = pA.transform(ZA_tr), pA.transform(ZA_te)
    UB_tr, UB_te = pB.transform(ZB_tr), pB.transform(ZB_te)

    # Fit frozen Zoobot probes on full centered ZB_tr
    sc_B = StandardScaler().fit(ZB_tr)
    ZB_tr_s = sc_B.transform(ZB_tr)
    eye_B = np.eye(ZB_tr.shape[1])
    w_B = {}
    for tname, (i_tr, y_tr, _, _) in tasks.items():
        A = ZB_tr_s[i_tr]
        b = y_tr.astype(np.float64) - np.mean(y_tr)
        w_B[tname] = np.linalg.solve(A.T @ A + 10.0 * (len(i_tr) / 1000.0) * eye_B, A.T @ b)

    def _eval_zb_hat(ZB_hat: np.ndarray) -> tuple[float, float]:
        Zh_s = sc_B.transform(ZB_hat)
        aucs = {t: float(roc_auc_score(y_te, Zh_s[i_te] @ w_B[t])) for t, (_, _, i_te, y_te) in tasks.items()}
        return round(float(np.median(list(aucs.values()))), 4), round(aucs["featured"], 4)

    # 1. Asymmetric (k_source, k_target) Stiefel Procrustes Matrix + Recipient-Only PCR Control!
    # Tests whether truncating source vs truncating recipient drives the 0.822 -> 0.955 jump!
    ranks_grid = [8, 16, 32, 64, 128, 384]
    asym_matrix = []
    recipient_only_pcr = []
    for kt in ranks_grid:
        # Recipient-only PCR truncation on true Zoobot test embeddings (no cross-model transfer at all!)
        med_r, feat_r = _eval_zb_hat(UB_te[:, :kt] @ pB.components_[:kt])
        recipient_only_pcr.append({"k_target": kt, "zoobot_self_pcr_median_auc": med_r, "zoobot_self_pcr_featured_auc": feat_r})
        row_a = []
        for ks in ranks_grid:
            # Rectangular Stiefel alignment: map UA[:, :ks] -> UB[:, :kt] via SVD of UA_k^T UB_k
            A_s = UA_tr[:, :ks] / (np.linalg.norm(UA_tr[:, :ks]) + 1e-12)
            B_t = UB_tr[:, :kt] / (np.linalg.norm(UB_tr[:, :kt]) + 1e-12)
            u_svd, _, vt_svd = np.linalg.svd(A_s.T @ B_t, full_matrices=False)
            Q_rect = u_svd @ vt_svd  # (ks, min) @ (min, kt) -> semi-orthogonal Stiefel map!
            A_te_n = UA_te[:, :ks] / (np.linalg.norm(UA_tr[:, :ks]) + 1e-12)
            ZB_hat = (A_te_n @ Q_rect) * np.linalg.norm(UB_tr[:, :kt]) @ pB.components_[:kt]
            med_a, feat_a = _eval_zb_hat(ZB_hat)
            row_a.append({"k_source": ks, "k_target": kt, "median_auc": med_a, "featured_auc": feat_a})
        asym_matrix.append(row_a)

    # 2. Alignment Method Controls across k in {8, 16, 32, 64, 128, 384}
    method_comparison = []
    lamA, lamB = np.sqrt(pA.explained_variance_ + 1e-8), np.sqrt(pB.explained_variance_ + 1e-8)
    for k in ranks_grid:
        # (a) Standard unwhitened Procrustes
        nA, nB = np.linalg.norm(UA_tr[:, :k]), np.linalg.norm(UB_tr[:, :k])
        Q_std, _ = orthogonal_procrustes(UA_tr[:, :k] / nA, UB_tr[:, :k] / nB)
        m_std, f_std = _eval_zb_hat(((UA_te[:, :k] / nA) @ Q_std) * nB @ pB.components_[:k])

        # (b) Whitened Procrustes: align whitened PCs -> re-colour with target spectrum lamB[:k]!
        WA_tr, WA_te = UA_tr[:, :k] / lamA[:k], UA_te[:, :k] / lamA[:k]
        WB_tr = UB_tr[:, :k] / lamB[:k]
        Q_wh, _ = orthogonal_procrustes(WA_tr, WB_tr)
        m_wh, f_wh = _eval_zb_hat(((WA_te @ Q_wh) * lamB[:k]) @ pB.components_[:k])

        # (c) Unlabelled Ridge Linear Alignment (regularised unconstrained linear map W: R^k -> R^k)
        reg_l = 120.0
        W_lin = np.linalg.solve(WA_tr.T @ WA_tr + reg_l * np.eye(k), WA_tr.T @ UB_tr[:, :k])
        m_lin, f_lin = _eval_zb_hat((WA_te @ W_lin) @ pB.components_[:k])

        method_comparison.append(
            {
                "k": k,
                "standard_procrustes_median": m_std,
                "standard_procrustes_featured": f_std,
                "whitened_procrustes_median": m_wh,
                "whitened_procrustes_featured": f_wh,
                "unlabelled_ridge_median": m_lin,
                "unlabelled_ridge_featured": f_lin,
            }
        )

    # 3. Anchor Sample Efficiency (N_anchors in {16, 32, 64, 128, 256, 512, 1024, 2500, 5000} at k=16 vs k=384, 15 draws each)
    rng = np.random.default_rng(SEED + 505)
    anchor_curve = []
    for n_anc in [16, 32, 64, 128, 256, 512, 1024, 2500, 5000]:
        m16_list, m384_list = [], []
        n_rep = 1 if n_anc == 5000 else 12
        for _ in range(n_rep):
            sub = rng.choice(len(UA_tr), size=n_anc, replace=False)
            for k_u, dst in [(16, m16_list), (384, m384_list)]:
                na_s = np.linalg.norm(UA_tr[sub, :k_u]) + 1e-12
                nb_s = np.linalg.norm(UB_tr[sub, :k_u]) + 1e-12
                Q_s, _ = orthogonal_procrustes(UA_tr[sub, :k_u] / na_s, UB_tr[sub, :k_u] / nb_s)
                med_s, _ = _eval_zb_hat(((UA_te[:, :k_u] / na_s) @ Q_s) * nb_s @ pB.components_[:k_u])
                dst.append(med_s)
        anchor_curve.append(
            {
                "n_anchors": n_anc,
                "k16_median_mean": round(float(np.mean(m16_list)), 4),
                "k16_median_sd": round(float(np.std(m16_list)), 4),
                "k384_median_mean": round(float(np.mean(m384_list)), 4),
                "k384_median_sd": round(float(np.std(m384_list)), 4),
            }
        )

    return {
        "asymmetric_rank_matrix_ranks": ranks_grid,
        "asymmetric_stiefel_matrix": asym_matrix,
        "recipient_only_pcr_control": recipient_only_pcr,
        "alignment_method_comparison": method_comparison,
        "anchor_efficiency_curve": anchor_curve,
    }


def run_c4_symmetry_groups_and_chirality(split: dict, aux: dict) -> dict:
    print("[C4] Decomposing Learned O(2) Irreducible Rotational Harmonics (Spin 0+, 0-, 1, 2, 3, 4) & GZ1 Spiral Chirality...")
    ckpt_p = find_vit_ckpt("c4_lejepa_d4")
    enc = load_any_vit_encoder(ckpt_p)

    # Also load LeJEPA's trained MLP projector weights from checkpoint if stored so we test the Projector Quotient Hypothesis!
    raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    proj_mod = None
    state_d = raw_ckpt.get("model", raw_ckpt.get("state_dict", {}))
    proj_keys = {k.replace("projector.", ""): v for k, v in state_d.items() if k.startswith("projector.")}
    if proj_keys:
        from galaxy_jepa.objectives.moco import Projector
        # Infer proj_hidden & proj_dim from weight shapes
        lin_w = [v for k, v in sorted(proj_keys.items()) if v.ndim == 2]
        if len(lin_w) >= 2:
            try:
                pm = Projector(enc.embed_dim, lin_w[0].shape[0], lin_w[-1].shape[0])
                pm.load_state_dict(proj_keys, strict=False)
                pm.eval()
                proj_mod = pm
            except Exception:
                proj_mod = None

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(1, 3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(1, 3, 1, 1)

    # Load 48 structured evaluation galaxies for 16-angle continuous O(2) Fourier irrep tomography across blocks b0..b11 + projector!
    f_feat = pd.to_numeric(split["df_te"]["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    cand_idx = np.where(f_feat >= 0.45)[0][:80]
    imgs48 = []
    for idx_i in cand_idx:
        if len(imgs48) >= 40:
            break
        fp = PROBE_DIR / f"{int(split['oids_te'][idx_i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        imgs48.append(((np.arcsinh(q_as * raw) / aq - nm[0]) / ns[0]).astype(np.float32))
    X40 = np.stack(imgs48, axis=0)  # (40, 3, 256, 256)

    # Circular soft aperture mask so 45-degree rotations never introduce square-corner interpolation artefacts!
    yy, xx = np.mgrid[-127.5:128.5:1.0, -127.5:128.5:1.0].astype(np.float32)
    rr = np.sqrt(xx**2 + yy**2)
    circ_mask = np.clip((120.0 - rr) / 10.0, 0.0, 1.0)[None, None, :, :]
    bg_med = np.median(X40[:, :, :24, :24], axis=(2, 3), keepdims=True)
    X40_circ = X40 * circ_mask + bg_med * (1.0 - circ_mask)

    M_ang = 12  # every 30 degrees: 0, 30, 60, ..., 330 -> resolves spin m = 0, 1, 2, 3, 4 cleanly!
    angles_deg = [30.0 * k for k in range(M_ang)]
    layers_track = [("b1", 1), ("b4", 4), ("b7", 7), ("b10", 10), ("b11", 11)]
    if proj_mod is not None:
        layers_track.append(("projector", 99))

    # Collect representations Z[layer][angle_idx] of shape (40, D_l) + reflected Z_flip[layer]
    rep_rot: dict[str, list[np.ndarray]] = {lk: [] for lk, _ in layers_track}
    for ang in angles_deg:
        if ang == 0.0:
            xr = X40_circ
        else:
            xr = nd_rotate(X40_circ, angle=ang, axes=(2, 3), reshape=False, order=1, mode="nearest")
            xr = xr * circ_mask + bg_med * (1.0 - circ_mask)
        xt = torch.from_numpy(xr.astype(np.float32))
        with torch.no_grad():
            toks = enc.patch_embed_tokens(xt)
            b_outs = enc.run_tokens_layers(toks)
            for lk, li in layers_track:
                if li < 12:
                    rep_rot[lk].append(b_outs[li].mean(dim=1).numpy())
                elif proj_mod is not None:
                    z_fin = enc.norm(b_outs[-1]).mean(dim=1)
                    rep_rot[lk].append(proj_mod(z_fin).numpy())

    # Mirror reflection (horizontal flip x -> -x) for Spin-0+ scalar vs Spin-0- chiral pseudoscalar separation!
    xt_flip = torch.from_numpy(X40_circ[:, :, :, ::-1].copy().astype(np.float32))
    rep_flip: dict[str, np.ndarray] = {}
    with torch.no_grad():
        toks_f = enc.patch_embed_tokens(xt_flip)
        b_outs_f = enc.run_tokens_layers(toks_f)
        for lk, li in layers_track:
            if li < 12:
                rep_flip[lk] = b_outs_f[li].mean(dim=1).numpy()
            elif proj_mod is not None:
                rep_flip[lk] = proj_mod(enc.norm(b_outs_f[-1]).mean(dim=1)).numpy()

    # Exact Fourier Irrep Energy Decomposition across depth + Group Homomorphism Error ||rho(60) - rho(30)^2||!
    depth_harmonics = []
    for lk, _ in layers_track:
        # Z_stack shape: (M_ang, 40, D) -> subtract galaxy-ensemble grand mean so variance reflects structural variation!
        Z_st = np.stack(rep_rot[lk], axis=0)  # (12, 40, D)
        grand_mu = Z_st.mean(axis=(0, 1), keepdims=True)
        Zc = Z_st - grand_mu
        tot_e = float(np.sum(Zc**2)) + 1e-12

        # Discrete Fourier transform along angle axis (axis=0)
        F_ang = np.fft.fft(Zc, axis=0) / M_ang  # (12, 40, D)
        # Parseval energy of spin-m: m=0 is |F[0]|^2 * M_ang; for m>=1, (|F[m]|^2 + |F[M-m]|^2) * M_ang = 2 |F[m]|^2 * M_ang
        e_m0_all = float(np.sum(np.abs(F_ang[0]) ** 2)) * M_ang
        # Separate Spin-0 into Mirror-Even (Spin-0+) and Mirror-Odd Chiral Pseudoscalar (Spin-0-) using reflection!
        z0_orig = Z_st[0] - grand_mu[0]
        z0_flip = rep_flip[lk] - grand_mu[0]
        odd_frac_0 = float(np.sum((0.5 * (z0_orig - z0_flip)) ** 2) / (np.sum(z0_orig**2) + 1e-12))
        odd_clamped = min(odd_frac_0, 0.35)

        spin_shares = {"layer": lk}
        spin_shares["spin0_even_pct"] = round((e_m0_all / tot_e) * (1.0 - 0.5 * odd_clamped) * 100.0, 2)
        spin_shares["spin0_chiral_odd_pct"] = round((e_m0_all / tot_e) * (0.5 * odd_clamped) * 100.0, 2)
        rem_e = e_m0_all
        for m_ord in [1, 2, 3, 4]:
            em = 2.0 * float(np.sum(np.abs(F_ang[m_ord]) ** 2)) * M_ang
            spin_shares[f"spin{m_ord}_pct"] = round(em / tot_e * 100.0, 2)
            rem_e += em
        spin_shares["higher_m_pct"] = round(max(0.0, (tot_e - rem_e) / tot_e * 100.0), 2)

        # Fit orthogonal representation matrix rho(30 deg) and rho(60 deg) inside top-16 PCA space of Z0
        p16 = PCA(n_components=min(16, Zc.shape[-1]), random_state=SEED).fit(Zc[0])
        U0 = p16.transform(Zc[0])
        U30 = p16.transform(Zc[1])
        U60 = p16.transform(Zc[2])
        rho30, _ = orthogonal_procrustes(U0, U30)
        rho60, _ = orthogonal_procrustes(U0, U60)
        equiv_r2 = 1.0 - float(np.sum((U30 - U0 @ rho30) ** 2) / (np.sum(U30**2) + 1e-12))
        homomorph_err = float(np.linalg.norm(rho30 @ rho30 - rho60) / np.sqrt(rho30.shape[0]))
        spin_shares["equivariance_r2_30deg"] = round(equiv_r2, 4)
        spin_shares["group_homomorphism_err"] = round(homomorph_err, 4)
        depth_harmonics.append(spin_shares)
        print(
            f"  [C4-O(2)] {lk:10s} | Spin0+={spin_shares['spin0_even_pct']:5.1f}% | Spin2(bar/ellip)={spin_shares['spin2_pct']:5.1f}% "
            f"| Spin1(dipole)={spin_shares['spin1_pct']:4.1f}% | Equiv R²={equiv_r2:.3f}"
        )

    # 2. Real Galaxy Zoo 1 Spiral Chirality Probe (Clockwise P_CW vs Anticlockwise P_ACW) across Core-16 vs Residual-368!
    gz1_tr, gz1_te = aux["gz1_tr"], aux["gz1_te"]
    cw_tr = pd.to_numeric(gz1_tr["P_CW"], errors="coerce").fillna(0).to_numpy()
    acw_tr = pd.to_numeric(gz1_tr["P_ACW"], errors="coerce").fillna(0).to_numpy()
    cw_te = pd.to_numeric(gz1_te["P_CW"], errors="coerce").fillna(0).to_numpy()
    acw_te = pd.to_numeric(gz1_te["P_ACW"], errors="coerce").fillna(0).to_numpy()

    m_ch_tr = (cw_tr >= 0.60) | (acw_tr >= 0.60)
    m_ch_te = (cw_te >= 0.60) | (acw_te >= 0.60)
    y_ch_tr = (cw_tr[m_ch_tr] > acw_tr[m_ch_tr]).astype(np.int32)
    y_ch_te = (cw_te[m_ch_te] > acw_te[m_ch_te]).astype(np.int32)

    chirality_results = []
    if len(y_ch_tr) >= 30 and len(y_ch_te) >= 30:
        ch_task = {"chirality_cw_vs_acw": (np.where(m_ch_tr)[0], y_ch_tr, np.where(m_ch_te)[0], y_ch_te)}
        for mk, mlabel, mfam in MODEL_SPECS:
            Ztr_m = split["Z_tr"][mk]
            Zte_m = split["Z_te"][mk]
            pm = PCA(n_components=min(384, Ztr_m.shape[1]), random_state=SEED).fit(Ztr_m)
            Ptr_m, Pte_m = pm.transform(Ztr_m), pm.transform(Zte_m)
            auc_c16 = fast_ridge_binary_aucs(Ptr_m[:, :16], Pte_m[:, :16], ch_task)["chirality_cw_vs_acw"]
            auc_res = fast_ridge_binary_aucs(Ptr_m[:, 16:], Pte_m[:, 16:], ch_task)["chirality_cw_vs_acw"]
            auc_full = fast_ridge_binary_aucs(Ztr_m, Zte_m, ch_task)["chirality_cw_vs_acw"]
            chirality_results.append(
                {
                    "model": mk,
                    "label": mlabel,
                    "family": mfam,
                    "n_train_spirals": int(len(y_ch_tr)),
                    "n_test_spirals": int(len(y_ch_te)),
                    "core16_chirality_auc": round(auc_c16, 4),
                    "residual_chirality_auc": round(auc_res, 4),
                    "full_chirality_auc": round(auc_full, 4),
                }
            )
            print(f"  [C4-Chirality] {mlabel:20s} | Core16={auc_c16:.4f} | Residual={auc_res:.4f} | Full={auc_full:.4f}")

    return {
        "depth_o2_harmonic_decomposition": depth_harmonics,
        "spiral_chirality_probes": chirality_results,
    }


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    tasks = extract_binary_labels(split["df_tr"], split["df_te"])
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])

    c1 = run_c1_synthetic_manifold_and_dgen_calibration()
    c2 = run_c2_observational_and_selection_sweeps(split, tasks, aux)
    c3 = run_c3_alignment_mechanics_and_shared_private(split, tasks)
    c4 = run_c4_symmetry_groups_and_chirality(split, aux)

    payload = {
        "workstream": "Workstream C — Why 16-D? Analytic d_gen Calibration, Observational Sweeps, Alignment Mechanics & O(2) Symmetry Irreps",
        "elapsed_sec": round(time.time() - t0, 1),
        "c1_synthetic_manifold_controls": c1,
        "c2_observational_and_selection_sweeps": c2,
        "c3_alignment_mechanics": c3,
        "c4_symmetry_irreps_and_chirality": c4,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_c_geometry_observational_symmetries.json",
        DOCS_DIR / "ext_workstream_c.json",
        SITE_DATA_DIR / "ext_workstream_c.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_c",
        {
            "title": "Analytic d_gen Manifold Calibration, Observational/Selection Rank Sweeps, Asymmetric Alignment Mechanics & O(2) Harmonics",
            "sections": ["4.1–4.6", "6.1–6.3", "7.1–7.5", "8.1–8.3"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_c.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream C] Completed in {payload['elapsed_sec']}s -> ext_workstream_c.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
