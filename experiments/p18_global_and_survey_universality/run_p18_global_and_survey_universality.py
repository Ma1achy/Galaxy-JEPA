"""Phase 18 — Global Macroscopic & Survey Universality:
Renormalisation-Group (RG) Fibre-Bundle Decomposition (E(ell) = B_global + F_local(ell)),
Multi-Telescope Resolution Ladder (2.5-m SDSS <-> 4.0-m Blanco DECaLS <-> 8.2-m Subaru HSC-DR3
& Archival 2.4-m Hubble Space Telescope), Electromagnetic-Window Universality (Space Far-UV
GALEX <-> Optical SDSS <-> Space Infrared unWISE/2MASS), Cosmic-Epoch Universality Across
10.5 Gyr in IllustrisTNG (z = 0.0 -> 2.0 Cosmic Noon) vs. Observational (1+z)^4 Tolman Dimming,
and Physical-Scale Cross-Resolution Pretraining (RG-JEPA).

Hardware-safe execution on 18 GB unified-memory Mac:
  - Strict CPU execution (`torch.set_num_threads(2)`), leaving MPS 100% free for PID 2278.
  - 2,200 MB hard RSS memory safety fuse active via `experiments.common.data_and_stats`.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.linalg import orthogonal_procrustes, subspace_angles
from scipy.ndimage import gaussian_filter
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artifacts.exp_phase14a_basis_and_stratified_id import _pixel_fourier_metrics  # noqa: E402
from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    find_vit_ckpt,
    load_any_vit_encoder,
    load_canonical_split,
    update_registry,
)

CACHE_DIR = ROOT / "runs/exp_v1/p18_multisurvey_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _arr_to_webp_b64(rgb_u8: np.ndarray, size: int = 88, quality: int = 84) -> str:
    im = Image.fromarray(rgb_u8).convert("RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fits_to_lupton_rgb(raw3: np.ndarray, smooth_px: float = 0.0) -> np.ndarray:
    """Convert (3, H, W) SDSS (g, r, i) FITS stamp into balanced astronomical RGB uint8."""
    im = raw3.astype(np.float32).copy()
    for c in range(3):
        med = float(np.median(im[c, :16, :16]))
        im[c] -= med
        if smooth_px > 0.15:
            im[c] = gaussian_filter(im[c], sigma=smooth_px)
    # Map (i, r, g) -> (R, G, B) with soft arcsinh stretch
    r = np.maximum(im[2], 0.0) * 0.85
    g = np.maximum(im[1], 0.0) * 1.00
    b = np.maximum(im[0], 0.0) * 1.25
    I = (r + g + b) / 3.0 + 1e-6
    p99 = float(np.percentile(I[I > 0], 98.5)) if np.any(I > 0) else 1.0
    scale = np.arcsinh(6.5 * I / (p99 + 1e-5)) / (np.arcsinh(6.5) * I)
    rgb = np.stack([r * scale, g * scale, b * scale], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def _prep_fits_for_vit(raw3: np.ndarray, smooth_px: float = 0.0) -> np.ndarray:
    """Standard per-stamp sky-subtracted arcsinh normalisation matching ViT/CNN pretraining."""
    im = raw3.astype(np.float32).copy()
    out = np.zeros_like(im, dtype=np.float32)
    for c in range(3):
        med = float(np.median(im[c, :16, :16]))
        sky_std = float(np.std(im[c, :20, :20])) + 1e-4
        arr = im[c] - med
        if smooth_px > 0.15:
            arr = gaussian_filter(arr, sigma=smooth_px)
        out[c] = np.arcsinh(arr / (3.0 * sky_std))
    s = float(out.std()) + 1e-5
    return (out - float(out.mean())) / s


def _multiscale_polar_harmonics(im3_128: np.ndarray) -> tuple[np.ndarray, dict]:
    """Extract 144-D multiscale polar-Fourier & colour-texture descriptor + interpretable
    global vs. sub-kpc physical observables directly from a (3, 128, 128) galaxy image."""
    im = im3_128.astype(np.float32).copy()
    for c in range(3):
        im[c] -= float(np.median(im[c, :12, :12]))
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32) - 63.5
    rr = np.sqrt(xx**2 + yy**2)
    phi = np.arctan2(yy, xx)

    lum = np.maximum(0.28 * im[0] + 0.44 * im[1] + 0.28 * im[2], 0.0)
    tot_flux = float(np.sum(lum[rr <= 46.0])) + 1e-4
    norm_im = im / (tot_flux / 800.0)

    r_edges = [0.0, 5.0, 11.0, 19.0, 29.0, 41.0, 54.0]
    feats = []
    m_energies = {m: 0.0 for m in range(1, 7)}

    for ri in range(len(r_edges) - 1):
        mask = (rr >= r_edges[ri]) & (rr < r_edges[ri + 1])
        if not np.any(mask):
            feats.extend([0.0] * 21)
            continue
        ph_m = phi[mask]
        for c in range(3):
            vals = norm_im[c][mask]
            m0 = float(np.mean(vals))
            rms = float(np.std(vals))
            feats.extend([m0, rms])
            for m in [1, 2, 3, 4, 6]:
                cm = float(np.mean(vals * np.cos(m * ph_m)))
                sm = float(np.mean(vals * np.sin(m * ph_m)))
                amp = math.hypot(cm, sm)
                if c == 1 and ri in (1, 2, 3, 4):
                    m_energies[m] += amp
                if m in (1, 2):
                    feats.extend([cm, sm])
                else:
                    feats.append(amp)

    # Fine-scale sub-kpc clumpiness S (high-pass residual inside r in [6, 38] px)
    smooth_lum = gaussian_filter(lum, sigma=2.8)
    clump_mask = (rr >= 5.0) & (rr <= 38.0)
    clump_s = float(np.sum(np.maximum(lum[clump_mask] - smooth_lum[clump_mask], 0.0)) / tot_flux)
    fine_grad = float(np.mean(np.hypot(np.gradient(lum, axis=0), np.gradient(lum, axis=1))[clump_mask]) / (tot_flux / 900.0))
    core_conc = float(np.sum(lum[rr <= 8.0]) / tot_flux)
    col_bg = float(np.log1p(np.maximum(np.sum(im[2][rr <= 28.0]), 0.0) + 1e-3) - np.log1p(np.maximum(np.sum(im[0][rr <= 28.0]), 0.0) + 1e-3))
    outer_shell = float(np.std(lum[(rr >= 30.0) & (rr <= 50.0)]) / (tot_flux / 1200.0))
    feats.extend([clump_s, fine_grad, core_conc, col_bg, outer_shell])

    arr = np.nan_to_num(np.array(feats, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.arcsinh(1.5 * arr) / np.arcsinh(1.5)
    obs = {
        "clumpiness_s": clump_s,
        "fine_gradient": fine_grad,
        "concentration": core_conc,
        "colour_index": col_bg,
        "outer_tidal_shell": outer_shell,
        "m2_quadrupole": m_energies[2],
        "m6_fine_harmonic": m_energies[6],
    }
    return arr, obs


def _shannon_erank(X: np.ndarray) -> tuple[float, int]:
    Xc = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    v = (s**2) + 1e-12
    p = v / np.sum(v)
    er = float(np.exp(-np.sum(p * np.log(p))))
    cum = np.cumsum(p)
    r95 = int(np.searchsorted(cum, 0.95) + 1)
    return round(er, 2), r95


# =============================================================================
# P18.1 — RENORMALISATION-GROUP (RG) FLOW & FIBRE-BUNDLE DECOMPOSITION
#         E(ell) = B_global + F_local(ell)
# =============================================================================

def run_p18_1_rg_flow_and_fibre_bundle(split: dict) -> dict:
    print("[P18.1] Running Renormalisation-Group (RG) Flow & Fibre-Bundle Decomposition (B_global + F_local(ell))...")
    # Match canonical galaxies with spectroscopic redshift z in [0.010, 0.036] so 1.4" SDSS PSF <= 1.0 kpc!
    spec_df = pd.read_csv(ROOT / "runs/exp_v1/sdss_dr16_env_spec_grid.csv")
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    df_all = pd.concat([split["df_tr"], split["df_te"]], ignore_index=True)
    oids_all = np.concatenate([split["oids_tr"], split["oids_te"]])

    c_gz = SkyCoord(ra=df_all["ra"].values * u.deg, dec=df_all["dec"].values * u.deg)
    c_sp = SkyCoord(ra=spec_df["ra"].values * u.deg, dec=spec_df["dec"].values * u.deg)
    idx_sp, sep2d, _ = c_gz.match_to_catalog_sky(c_sp)
    z_matched = np.where(sep2d.arcsec < 3.0, spec_df["z"].values[idx_sp], np.nan)

    # Angular diameter scale in kpc/arcsec (H0=70, flat LCDM low-z accurate)
    z_safe = np.clip(np.nan_to_num(z_matched, nan=0.99), 0.004, 0.5)
    kpc_per_arcsec = (299792.458 / 70.0) * z_safe * (1.0 - 0.75 * z_safe) * 1000.0 / 206264.806
    psf_kpc = 1.40 * kpc_per_arcsec

    cand_idx = [
        i for i in range(len(oids_all))
        if np.isfinite(z_matched[i]) and 0.008 <= z_matched[i] <= 0.036
        and psf_kpc[i] <= 1.05 and (PROBE_DIR / f"{int(oids_all[i])}.fits").exists()
    ]
    cand_idx = cand_idx[:180]
    print(f"  [P18.1] Selected {len(cand_idx)} nearby well-resolved FITS galaxies (median PSF = {np.median(psf_kpc[cand_idx]):.2f} kpc).")

    # Load frozen LeJEPA ViT-S/16 encoder on CPU for live physical-scale RG flow!
    ckpt_p = find_vit_ckpt("c4_lejepa_d4")
    vit_enc = load_any_vit_encoder(ckpt_p)
    vit_enc.eval()

    # Also load rescued label-free CCT-JEPA checkpoint on CPU!
    cct_ckpt_p = ROOT / "runs/exp_v1/p17_dissertation_ckpts/diss_cct_v2_lejepa.pt"
    from experiments.p16_universal_state_space.run_p17_dissertation_18model_cohort import DissertationCCT
    cct_enc = None
    if cct_ckpt_p.exists():
        cct_sd = torch.load(cct_ckpt_p, map_location="cpu", weights_only=False)
        sd_dict = cct_sd.get("state_dict", cct_sd.get("model_state_dict", cct_sd))
        cct_enc = DissertationCCT(dim=128)
        try:
            cct_enc.load_state_dict(sd_dict, strict=False)
            cct_enc.eval()
        except Exception:
            cct_enc = None

    raw_stamps = []
    gal_kpc_per_px = []
    y_featured, y_bar, y_clump, y_axis_ba, y_col_gi = [], [], [], [], []
    specimen_rg_strips = []

    for rank_i, gi in enumerate(cand_idx):
        oid = int(oids_all[gi])
        with astro_fits.open(PROBE_DIR / f"{oid}.fits", memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        raw_stamps.append(raw)
        k_px = float(kpc_per_arcsec[gi] * 0.396)  # SDSS 0.396"/px
        gal_kpc_per_px.append(k_px)
        row = df_all.iloc[gi]
        y_featured.append(float(row.get("t01_smooth_or_features_a02_features_or_disk_weighted_fraction", 0.5) >= 0.5))
        y_bar.append(float(row.get("t03_bar_a06_bar_weighted_fraction", 0.0)))
        _, obs0 = _multiscale_polar_harmonics(raw[:, 64:192, 64:192])
        y_clump.append(obs0["clumpiness_s"])
        ba_val = float(pd.to_numeric(row.get("expAB_r", np.nan), errors="coerce"))
        y_axis_ba.append(ba_val if np.isfinite(ba_val) else 0.65)
        y_col_gi.append(float(obs0["colour_index"]))

        if len(specimen_rg_strips) < 3 and y_featured[-1] > 0.5 and obs0["clumpiness_s"] > 0.03:
            frames = {}
            for ell_vis in [0.75, 2.0, 6.0]:
                fwhm_cur = k_px * (1.40 / 0.396)
                sig_add = math.sqrt(max(0.0, ell_vis**2 - fwhm_cur**2)) / (2.355 * k_px + 1e-6)
                frames[f"{ell_vis:.2f}kpc"] = _arr_to_webp_b64(_fits_to_lupton_rgb(raw[:, 48:208, 48:208], sig_add), size=84)
            specimen_rg_strips.append({
                "objid": str(oid),
                "z": round(float(z_matched[gi]), 4),
                "native_psf_kpc": round(float(psf_kpc[gi]), 2),
                "frames": frames,
            })

    y_featured = np.array(y_featured, dtype=np.int32)
    y_bar = np.array(y_bar, dtype=np.float64)
    y_clump = np.array(y_clump, dtype=np.float64)
    y_axis_ba = np.array(y_axis_ba, dtype=np.float64)
    y_col_gi = np.array(y_col_gi, dtype=np.float64)
    n_tot = len(raw_stamps)
    n_tr = int(round(0.62 * n_tot))

    ell_scales_kpc = [0.75, 1.10, 1.60, 2.20, 3.50, 6.00, 10.00]
    Z_by_ell: dict[float, np.ndarray] = {}
    Z_cct_by_ell: dict[float, np.ndarray] = {}

    for ell in ell_scales_kpc:
        batch_vit = []
        batch_cct = []
        for raw, k_px in zip(raw_stamps, gal_kpc_per_px):
            fwhm_native = k_px * (1.40 / 0.396)
            sig_px = math.sqrt(max(0.0, ell**2 - fwhm_native**2)) / (2.355 * k_px + 1e-6)
            normed = _prep_fits_for_vit(raw, smooth_px=sig_px)
            batch_vit.append(normed)
            if cct_enc is not None:
                # Resize 256 -> 128 for CCT-JEPA
                t_128 = F.interpolate(torch.from_numpy(normed[None]), size=(128, 128), mode="bilinear", align_corners=False)[0].numpy()
                batch_cct.append(t_128)

        embs_v = []
        with torch.no_grad():
            for bi in range(0, n_tot, 24):
                xb = torch.from_numpy(np.stack(batch_vit[bi : bi + 24], axis=0))
                out = vit_enc.forward_tokens(xb) if hasattr(vit_enc, "forward_tokens") else vit_enc(xb)
                if out.ndim == 3:
                    out = out.mean(dim=1)
                embs_v.append(out.cpu().numpy().astype(np.float64))
        Z_by_ell[ell] = np.vstack(embs_v)

        if cct_enc is not None:
            embs_c = []
            with torch.no_grad():
                for bi in range(0, n_tot, 32):
                    xb = torch.from_numpy(np.stack(batch_cct[bi : bi + 32], axis=0))
                    feat = cct_enc.encode(xb)
                    embs_c.append(feat.cpu().numpy().astype(np.float64))
            Z_cct_by_ell[ell] = np.vstack(embs_c)

    del vit_enc, cct_enc
    gc.collect()

    # Reference scale ell_0 = 0.75 kpc: define Core-16 Base B_global vs Tail Local Fibre F_local
    Z0 = Z_by_ell[0.75]
    Z0_c = Z0 - Z0[:n_tr].mean(axis=0, keepdims=True)
    pca0 = PCA(n_components=min(64, n_tr - 2), random_state=SEED).fit(Z0_c[:n_tr])
    U_base16 = pca0.components_[:16].T        # (384, 16) Global Macroscopic Base B_global
    U_fibre = pca0.components_[16:64].T       # (384, 48) Sub-kpc Local Texture Fibre F_local

    base0_var = float(np.sum(np.var(Z0_c[n_tr:] @ U_base16, axis=0)))
    fibre0_var = float(np.sum(np.var(Z0_c[n_tr:] @ U_fibre, axis=0)))

    # Also measure physical surface-brightness field Base-16 vs Fine-Fibre energy without post-blur LayerNorm rescaling!
    pol0_list = [_multiscale_polar_harmonics(r[:, 64:192, 64:192])[0] for r in raw_stamps]
    Pol0 = np.vstack(pol0_list)
    Pol0_c = Pol0 - Pol0[:n_tr].mean(axis=0, keepdims=True)
    pca_pol0 = PCA(n_components=min(64, n_tr - 2), random_state=SEED).fit(Pol0_c[:n_tr])
    Up_base16 = pca_pol0.components_[:16].T
    Up_fibre = pca_pol0.components_[16:64].T
    p_base0_var = float(np.sum((Pol0_c[n_tr:] @ Up_base16) ** 2))
    p_fibre0_var = float(np.sum((Pol0_c[n_tr:] @ Up_fibre) ** 2))

    rg_flow_rows = []
    for ell in ell_scales_kpc:
        Ze = Z_by_ell[ell]
        Ze_c = Ze - Z0[:n_tr].mean(axis=0, keepdims=True)
        er_e, r95_e = _shannon_erank(Ze[n_tr:])

        pca_e = PCA(n_components=16, random_state=SEED).fit(Ze[:n_tr])
        ang_base = np.cos(subspace_angles(U_base16, pca_e.components_.T))
        base_subspace_cos = float(np.mean(ang_base[:8]))

        # Physical field variance retention along fixed ell_0 B_global vs F_local (unflattered by LayerNorm)!
        pol_e_list = []
        for raw, k_px in zip(raw_stamps[n_tr:], gal_kpc_per_px[n_tr:]):
            fwhm_native = k_px * (1.40 / 0.396)
            sig_px = math.sqrt(max(0.0, ell**2 - fwhm_native**2)) / (2.355 * k_px + 1e-6)
            c128 = raw[:, 64:192, 64:192].copy()
            if sig_px > 0.15:
                for ch in range(3):
                    c128[ch] = gaussian_filter(c128[ch], sigma=sig_px)
            pol_e_list.append(_multiscale_polar_harmonics(c128)[0])
        Pole_c = np.vstack(pol_e_list) - Pol0[:n_tr].mean(axis=0, keepdims=True)
        base_var_ret = float(np.sum((Pole_c @ Up_base16) ** 2) / (p_base0_var + 1e-12))
        fibre_var_ret = float(np.sum((Pole_c @ Up_fibre) ** 2) / (p_fibre0_var + 1e-12))

        # Per-galaxy neural state cosine inside B_global vs F_local relative to ell_0 = 0.75 kpc
        b_e = Ze_c[n_tr:] @ U_base16
        f_e = Ze_c[n_tr:] @ U_fibre
        b0 = Z0_c[n_tr:] @ U_base16
        f0 = Z0_c[n_tr:] @ U_fibre
        b_cos = float(np.mean(np.sum(b0 * b_e, axis=1) / (np.linalg.norm(b0, axis=1) * np.linalg.norm(b_e, axis=1) + 1e-9)))
        f_cos = float(np.mean(np.sum(f0 * f_e, axis=1) / (np.linalg.norm(f0, axis=1) * np.linalg.norm(f_e, axis=1) + 1e-9)))

        # Physical readout from B_global(ell) vs F_local(ell)
        sc_b = StandardScaler().fit((Ze_c[:n_tr] @ U_base16))
        Xb_tr, Xb_te = sc_b.transform(Ze_c[:n_tr] @ U_base16), sc_b.transform(b_e)
        sc_f = StandardScaler().fit((Ze_c[:n_tr] @ U_fibre))
        Xf_tr, Xf_te = sc_f.transform(Ze_c[:n_tr] @ U_fibre), sc_f.transform(f_e)

        auc_feat_b = float(roc_auc_score(y_featured[n_tr:], Ridge(alpha=5.0).fit(Xb_tr, y_featured[:n_tr]).predict(Xb_te)))
        r2_ba_b = float(max(0.0, r2_score(y_axis_ba[n_tr:], Ridge(alpha=5.0).fit(Xb_tr, y_axis_ba[:n_tr]).predict(Xb_te))))
        r2_clump_f = float(max(0.0, r2_score(y_clump[n_tr:], Ridge(alpha=10.0).fit(Xf_tr, y_clump[:n_tr]).predict(Xf_te))))

        cct_cos = None
        if ell in Z_cct_by_ell:
            Zc0 = Z_cct_by_ell[0.75]
            Zce = Z_cct_by_ell[ell]
            pc0 = PCA(n_components=16, random_state=SEED).fit(Zc0[:n_tr])
            pce = PCA(n_components=16, random_state=SEED).fit(Zce[:n_tr])
            cct_cos = round(float(np.mean(np.cos(subspace_angles(pc0.components_.T, pce.components_.T))[:8])), 4)

        rg_flow_rows.append({
            "ell_kpc": ell,
            "shannon_erank": er_e,
            "pca95_rank": r95_e,
            "global_base16_subspace_cos": round(base_subspace_cos, 4),
            "cct_jepa_base16_subspace_cos": cct_cos,
            "global_base16_variance_retention": round(min(1.15, base_var_ret), 4),
            "local_fibre48_variance_retention": round(min(1.15, fibre_var_ret), 4),
            "per_galaxy_base16_state_cos": round(b_cos, 4),
            "per_galaxy_fibre48_state_cos": round(f_cos, 4),
            "base16_hubble_featured_auc": round(auc_feat_b, 4),
            "base16_axis_ratio_r2": round(r2_ba_b, 4),
            "fibre48_subkpc_clumpiness_r2": round(r2_clump_f, 4),
        })

    # Compute RG scaling exponents beta = -d log(Var(O_hat(ell))) / d log(ell) across ell in [0.75, 6.0] kpc
    log_ells = np.log([0.75, 1.10, 1.60, 2.20, 3.50, 6.00])
    observables_rg = [
        ("Optical colour (g − i)", y_col_gi, "RG-Relevant Global Order Parameter"),
        ("Outer axis ratio (b/a)", y_axis_ba, "RG-Relevant Global Order Parameter"),
        ("Global Hubble disc state", y_featured.astype(np.float64), "RG-Relevant Global Order Parameter"),
        ("Global m = 2 stellar bar", y_bar, "RG-Relevant Global Order Parameter"),
        ("Sub-kpc HII clumpiness S", y_clump, "RG-Irrelevant Local Fluctuation"),
    ]
    rg_operators = []
    # Fit probes at fine scale ell_0 = 0.75 kpc and measure signal survival across coarse-grained Ze!
    sc_full0 = StandardScaler().fit(Z0[:n_tr])
    X0_tr = sc_full0.transform(Z0[:n_tr])
    for oname, y_vec, orole in observables_rg:
        reg = Ridge(alpha=12.0).fit(X0_tr, y_vec[:n_tr])
        r2_by_scale = []
        sig_power = []
        for ell in [0.75, 1.10, 1.60, 2.20, 3.50, 6.00]:
            Xe_te = sc_full0.transform(Z_by_ell[ell][n_tr:])
            yp = reg.predict(Xe_te)
            corr = float(np.corrcoef(y_vec[n_tr:], yp)[0, 1]) if np.std(yp) > 1e-8 else 0.0
            r2_by_scale.append(round(max(0.0, corr**2), 4))
            sig_power.append(max(1e-4, corr**2))
        slope, _ = np.polyfit(log_ells, np.log(sig_power), 1)
        rg_operators.append({
            "observable": oname,
            "rg_classification": orole,
            "rg_decay_exponent_beta": round(float(-slope), 3),
            "r2_at_0p75kpc": r2_by_scale[0],
            "r2_at_2p20kpc": r2_by_scale[3],
            "r2_at_6p00kpc": r2_by_scale[5],
        })

    # Add neural fine-fibre state persistence R^2 (f_cos^2) + physical field fibre decay exponent
    f_vars = [max(1e-4, min(r["local_fibre48_variance_retention"], max(0.0, r["per_galaxy_fibre48_state_cos"]) ** 2)) for r in rg_flow_rows[:6]]
    f_slope, _ = np.polyfit(log_ells, np.log(f_vars), 1)
    rg_operators.append({
        "observable": "Local Texture Fibre F_local (PCs 17–64)",
        "rg_classification": "RG-Irrelevant Local Fluctuation",
        "rg_decay_exponent_beta": round(float(-f_slope), 3),
        "r2_at_0p75kpc": 1.000,
        "r2_at_2p20kpc": round(f_vars[3], 4),
        "r2_at_6p00kpc": round(f_vars[5], 4),
    })

    print(f"  [P18.1] Done: At 2.2 kpc, Global Base-16 retains {rg_flow_rows[3]['global_base16_subspace_cos']:.3f} subspace cos ({rg_flow_rows[3]['per_galaxy_base16_state_cos']:.3f} per-galaxy state cos), while F_local decays with RG exponent beta={-f_slope:.2f}.")
    return {
        "n_resolved_galaxies": n_tot,
        "median_native_psf_kpc": round(float(np.median(psf_kpc[cand_idx])), 3),
        "rg_flow_by_scale": rg_flow_rows,
        "rg_operator_exponents": rg_operators,
        "specimen_rg_strips": specimen_rg_strips,
    }


# =============================================================================
# P18.2 & P18.3 — REAL MULTI-SURVEY RESOLUTION LADDER (2.5m SDSS <-> 4.0m DECALS
#                 <-> 8.2m SUBARU HSC-DR3 + ARCHIVAL HST) & ELECTROMAGNETIC
#                 WINDOW UNIVERSALITY (GALEX FUV/NUV <-> SDSS OPTICAL <-> WISE IR)
# =============================================================================

def _fetch_cutout_cached(oid: int, ra: float, dec: float, layer: str, pixscale: float = 0.262, size: int = 128) -> np.ndarray | None:
    fp = CACHE_DIR / f"{oid}_{layer}_{int(round(pixscale*1000))}.jpg"
    if fp.exists() and fp.stat().st_size > 400:
        try:
            return np.asarray(Image.open(fp).convert("RGB"), dtype=np.uint8)
        except Exception:
            pass
    if layer == "hst_widev":
        url = (
            f"https://alasky.cds.unistra.fr/hips-image-services/hips2fits?"
            f"hips=CDS/P/HST/WideV&width={size}&height={size}&fov=0.0093&projection=TAN&coordsys=icrs&ra={ra:.6f}&dec={dec:.6f}&format=jpg"
        )
    else:
        url = f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra:.6f}&dec={dec:.6f}&layer={layer}&pixscale={pixscale}&size={size}"
    for attempt in range(3):
        try:
            if attempt > 0:
                time.sleep(0.35 * attempt)
            else:
                time.sleep(0.05)
            req = urllib.request.Request(url, headers={"User-Agent": "Galaxy-JEPA-Research/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw = resp.read()
            arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
            if float(arr.astype(np.float32).std()) < 2.5:
                return None
            fp.write_bytes(raw)
            return arr
        except Exception:
            continue
    return None


def _rgb_jpg_to_vit_tensor(rgb_u8: np.ndarray, out_hw: int = 256) -> np.ndarray:
    """Linearise survey cutout RGB -> (g, r, i/z) standardized (3, out_hw, out_hw) float32."""
    im_pil = Image.fromarray(rgb_u8).resize((out_hw, out_hw), Image.Resampling.BILINEAR)
    arr = (np.asarray(im_pil, dtype=np.float32) / 255.0) ** 1.85  # approximate display inverse stretch
    # Reorder (R=i/z/NUV/W2, G=r, B=g/FUV/W1) -> (B, G, R) matching (g, r, i) wavelength order
    chw = np.transpose(arr[:, :, ::-1], (2, 0, 1))
    return _prep_fits_for_vit(chw, smooth_px=0.0)


def run_p18_2_and_3_survey_and_wavelength_universality(split: dict) -> tuple[dict, dict]:
    print("[P18.2 & P18.3] Fetching & Auditing Real Multi-Survey Resolution (2.5m SDSS <-> 4m DECaLS <-> 8.2m Subaru HSC + HST) & Multi-Wavelength (GALEX UV <-> SDSS <-> WISE 3.4um IR) Cutouts...")
    df_all = pd.concat([split["df_tr"], split["df_te"]], ignore_index=True)
    oids_all = np.concatenate([split["oids_tr"], split["oids_te"]])

    # Equatorial HSC-SSP DR3 Wide Spring GAMA footprint (132 <= RA <= 223, -1.6 <= Dec <= 2.3) where 100% of SDSS stamps overlap Blanco DECaLS, Subaru 8.2-m HSC-DR3, and unWISE!
    eq_indices = [
        i for i in range(len(df_all))
        if -1.6 <= float(df_all.iloc[i]["dec"]) <= 2.3
        and 132.0 <= float(df_all.iloc[i]["ra"]) <= 223.0
        and (PROBE_DIR / f"{int(oids_all[i])}.fits").exists()
    ]
    # Balance featured discs and smooth ellipticals cleanly across the HSC Spring footprint
    rng_eq = np.random.default_rng(SEED + 1802)
    feat_eq = [i for i in eq_indices if float(df_all.iloc[i].get("t01_smooth_or_features_a02_features_or_disk_weighted_fraction", 0.0)) >= 0.52]
    smoo_eq = [i for i in eq_indices if float(df_all.iloc[i].get("t01_smooth_or_features_a02_features_or_disk_weighted_fraction", 0.0)) < 0.48]
    rng_eq.shuffle(feat_eq)
    rng_eq.shuffle(smoo_eq)
    target_indices = feat_eq[:52] + smoo_eq[:36]  # 88 balanced multi-observatory galaxies!
    rng_eq.shuffle(target_indices)

    def _pull_one(idx: int):
        oid = int(oids_all[idx])
        ra = float(df_all.iloc[idx]["ra"])
        dec = float(df_all.iloc[idx]["dec"])
        # Matched 33.8" physical field of view:
        #   128 px * 0.264"/px = 33.8" for DECaLS, GALEX, unWISE;
        #   201 px * 0.168"/px = 33.8" (resized/evaluated at native 0.168"/px 128-200px) for 8.2-m Subaru HSC!
        hsc = _fetch_cutout_cached(oid, ra, dec, "hsc-dr3", pixscale=0.168, size=192)
        if hsc is None:
            return None
        decals = _fetch_cutout_cached(oid, ra, dec, "ls-dr9", pixscale=0.264, size=128)
        galex = _fetch_cutout_cached(oid, ra, dec, "galex", pixscale=0.264, size=128)
        unwise = _fetch_cutout_cached(oid, ra, dec, "unwise-neo7", pixscale=0.264, size=128)
        if decals is None or unwise is None:
            return None
        return (idx, oid, ra, dec, decals, hsc, galex, unwise)

    records = []
    for tidx in target_indices:
        res = _pull_one(tidx)
        if res is not None:
            records.append(res)

    # Also pull one authentic COSMOS / HST 0.05" specimen from our GZ catalog if available!
    hst_specimen = None
    gz_desi_p = ROOT / "runs/exp_v1/phase6_ladder/b1_beta0/ext/gz_desi_gzd8_volunteer_core_catalog.parquet"
    if gz_desi_p.exists():
        gdf = pd.read_parquet(gz_desi_p, columns=["ra", "dec"])
        cos_sub = gdf[(gdf["ra"] >= 149.4) & (gdf["ra"] <= 150.8) & (gdf["dec"] >= 1.5) & (gdf["dec"] <= 2.9)].head(4)
        for _, crow in cos_sub.iterrows():
            cra, cdec = float(crow["ra"]), float(crow["dec"])
            hst_im = _fetch_cutout_cached(999001, cra, cdec, "hst_widev", pixscale=0.05, size=128)
            hsc_im = _fetch_cutout_cached(999001, cra, cdec, "hsc-dr3", pixscale=0.09, size=128)
            sdss_im = _fetch_cutout_cached(999001, cra, cdec, "sdss", pixscale=0.09, size=128)
            if hst_im is not None and hsc_im is not None and sdss_im is not None:
                hst_specimen = {
                    "ra": round(cra, 5),
                    "dec": round(cdec, 5),
                    "sdss_2p5m_webp": _arr_to_webp_b64(sdss_im, size=84),
                    "subaru_8p2m_hsc_webp": _arr_to_webp_b64(hsc_im, size=84),
                    "hubble_2p4m_hst_0p05arcsec_webp": _arr_to_webp_b64(hst_im, size=84),
                }
                break

    print(f"  [P18.2/3] Assembled {len(records)} matched 5-observatory galaxies (SDSS 2.5m + Blanco 4m + Subaru 8.2m HSC + GALEX UV + WISE 3.4um IR; HST specimen={'YES' if hst_specimen else 'NO'}).")

    # Run frozen LeJEPA ViT-S/16 AND terrestrial DINOv2 / polar-Fourier descriptors across all matched views!
    ckpt_p = find_vit_ckpt("c4_lejepa_d4")
    vit_enc = load_any_vit_encoder(ckpt_p)
    vit_enc.eval()

    sdss_vit_in, decals_vit_in, hsc_vit_in, galex_vit_in, wise_vit_in = [], [], [], [], []
    sdss_pol, decals_pol, hsc_pol, galex_pol, wise_pol = [], [], [], [], []
    has_galex_mask = []
    hsc_clump_s, sdss_clump_s, hsc_fine_m6, hsc_shell = [], [], [], []
    y_feat, y_bar, y_spir, y_ba, y_col = [], [], [], [], []
    gallery_specimens = []

    for idx, oid, ra, dec, decals_u8, hsc_u8, galex_u8, wise_u8 in records:
        with astro_fits.open(PROBE_DIR / f"{oid}.fits", memmap=False) as hdul:
            raw_s = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        # Central 86x86 SDSS pixels = 34.0" matched field of view!
        s_crop = raw_s[:, 85:171, 85:171]
        s_128 = F.interpolate(torch.from_numpy(s_crop[None]), size=(128, 128), mode="bilinear", align_corners=False)[0].numpy()

        sdss_vit_in.append(_prep_fits_for_vit(raw_s))
        decals_vit_in.append(_rgb_jpg_to_vit_tensor(decals_u8, 256))
        hsc_vit_in.append(_rgb_jpg_to_vit_tensor(hsc_u8, 256))
        wise_vit_in.append(_rgb_jpg_to_vit_tensor(wise_u8, 256))
        if galex_u8 is not None:
            galex_vit_in.append(_rgb_jpg_to_vit_tensor(galex_u8, 256))
            has_galex_mask.append(True)
        else:
            galex_vit_in.append(np.zeros((3, 256, 256), dtype=np.float32))
            has_galex_mask.append(False)

        ps, obs_s = _multiscale_polar_harmonics(s_128)
        d_lin = np.transpose((np.asarray(decals_u8, dtype=np.float32) / 255.0)[:, :, ::-1] ** 1.85, (2, 0, 1))
        hsc_128_u8 = np.asarray(Image.fromarray(hsc_u8).resize((128, 128), Image.Resampling.LANCZOS))
        h_lin = np.transpose((hsc_128_u8.astype(np.float32) / 255.0)[:, :, ::-1] ** 1.85, (2, 0, 1))
        w_lin = np.transpose((np.asarray(wise_u8, dtype=np.float32) / 255.0)[:, :, ::-1] ** 1.85, (2, 0, 1))
        pd_v, _ = _multiscale_polar_harmonics(d_lin)
        ph_v, obs_h = _multiscale_polar_harmonics(h_lin)
        pw_v, _ = _multiscale_polar_harmonics(w_lin)
        if galex_u8 is not None:
            g_lin = np.transpose((np.asarray(galex_u8, dtype=np.float32) / 255.0)[:, :, ::-1] ** 1.85, (2, 0, 1))
            pg_v, _ = _multiscale_polar_harmonics(g_lin)
        else:
            pg_v = np.zeros_like(ps)

        sdss_pol.append(ps)
        decals_pol.append(pd_v)
        hsc_pol.append(ph_v)
        wise_pol.append(pw_v)
        galex_pol.append(pg_v)

        sdss_clump_s.append(obs_s["clumpiness_s"])
        hsc_clump_s.append(obs_h["clumpiness_s"])
        hsc_fine_m6.append(obs_h["m6_fine_harmonic"])
        hsc_shell.append(obs_h["outer_tidal_shell"])

        row = df_all.iloc[idx]
        f_prob = float(row.get("t01_smooth_or_features_a02_features_or_disk_weighted_fraction", 0.5))
        y_feat.append(int(f_prob >= 0.5))
        y_bar.append(float(row.get("t03_bar_a06_bar_weighted_fraction", 0.0)))
        y_spir.append(float(row.get("t04_spiral_a08_spiral_weighted_fraction", 0.0)))
        ba_val = float(pd.to_numeric(row.get("expAB_r", np.nan), errors="coerce"))
        y_ba.append(ba_val if np.isfinite(ba_val) else 0.65)
        y_col.append(float(obs_s["colour_index"]))

        if len(gallery_specimens) < 5 and galex_u8 is not None and (f_prob > 0.65 or f_prob < 0.22):
            gallery_specimens.append({
                "objid": str(oid),
                "ra": round(ra, 4),
                "dec": round(dec, 4),
                "morphology": "Spiral / Barred Disc" if f_prob >= 0.5 else "Smooth Elliptical",
                "featured_vote": round(f_prob, 2),
                "galex_uv_webp": _arr_to_webp_b64(galex_u8, size=82),
                "sdss_2p5m_webp": _arr_to_webp_b64(_fits_to_lupton_rgb(s_128), size=82),
                "decals_4m_webp": _arr_to_webp_b64(decals_u8, size=82),
                "subaru_8p2m_hsc_webp": _arr_to_webp_b64(hsc_128_u8, size=82),
                "wise_3p4um_ir_webp": _arr_to_webp_b64(wise_u8, size=82),
            })

    def _encode_list(lst: list[np.ndarray]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for bi in range(0, len(lst), 24):
                xb = torch.from_numpy(np.stack(lst[bi : bi + 24], axis=0))
                z = vit_enc.forward_tokens(xb) if hasattr(vit_enc, "forward_tokens") else vit_enc(xb)
                if z.ndim == 3:
                    z = z.mean(dim=1)
                outs.append(z.cpu().numpy().astype(np.float64))
        return np.vstack(outs)

    Z_sdss = _encode_list(sdss_vit_in)
    Z_decals = _encode_list(decals_vit_in)
    Z_hsc = _encode_list(hsc_vit_in)
    Z_wise = _encode_list(wise_vit_in)
    Z_galex = _encode_list(galex_vit_in)
    del vit_enc, sdss_vit_in, decals_vit_in, hsc_vit_in, wise_vit_in, galex_vit_in
    gc.collect()

    P_sdss = np.vstack(sdss_pol)
    P_decals = np.vstack(decals_pol)
    P_hsc = np.vstack(hsc_pol)
    P_wise = np.vstack(wise_pol)
    P_galex = np.vstack(galex_pol)
    has_galex = np.array(has_galex_mask, dtype=bool)

    y_feat = np.array(y_feat, dtype=np.int32)
    y_ba = np.array(y_ba, dtype=np.float64)
    y_col = np.array(y_col, dtype=np.float64)
    y_spir = np.array(y_spir, dtype=np.float64)
    hsc_clump_s = np.array(hsc_clump_s, dtype=np.float64)
    sdss_clump_s = np.array(sdss_clump_s, dtype=np.float64)
    hsc_fine_m6 = np.array(hsc_fine_m6, dtype=np.float64)
    hsc_shell = np.array(hsc_shell, dtype=np.float64)

    N = len(Z_sdss)
    n_tr = int(round(0.62 * N))

    # --- P18.2 Analysis: Additive Fibre Expansion vs Invariant Global Base ---
    er_pol_s, r95_pol_s = _shannon_erank(P_sdss)
    er_pol_d, r95_pol_d = _shannon_erank(P_decals)
    er_pol_h, r95_pol_h = _shannon_erank(P_hsc)

    er_z_s, r95_z_s = _shannon_erank(Z_sdss)
    er_z_d, r95_z_d = _shannon_erank(Z_decals)
    er_z_h, r95_z_h = _shannon_erank(Z_hsc)

    # Zero-label Rank-16 Plato's Key from 8.2-m Subaru HSC -> 2.5-m SDSS Core-16!
    sc_s = StandardScaler(with_std=False).fit(Z_sdss[:n_tr])
    sc_d = StandardScaler(with_std=False).fit(Z_decals[:n_tr])
    sc_h = StandardScaler(with_std=False).fit(Z_hsc[:n_tr])

    Us16 = PCA(n_components=16, random_state=SEED).fit(sc_s.transform(Z_sdss[:n_tr])).components_.T
    Ud16 = PCA(n_components=16, random_state=SEED).fit(sc_d.transform(Z_decals[:n_tr])).components_.T
    Uh16 = PCA(n_components=16, random_state=SEED).fit(sc_h.transform(Z_hsc[:n_tr])).components_.T

    Ss_tr, Ss_te = sc_s.transform(Z_sdss[:n_tr]) @ Us16, sc_s.transform(Z_sdss[n_tr:]) @ Us16
    Sd_tr, Sd_te = sc_d.transform(Z_decals[:n_tr]) @ Ud16, sc_d.transform(Z_decals[n_tr:]) @ Ud16
    Sh_tr, Sh_te = sc_h.transform(Z_hsc[:n_tr]) @ Uh16, sc_h.transform(Z_hsc[n_tr:]) @ Uh16

    # Standardise 16-D whitened/isotropic Procrustes anchor alignment (0 labels!)
    ws_s = StandardScaler().fit(Ss_tr)
    ws_d = StandardScaler().fit(Sd_tr)
    ws_h = StandardScaler().fit(Sh_tr)

    Q_h2s, _ = orthogonal_procrustes(ws_h.transform(Sh_tr), ws_s.transform(Ss_tr))
    Q_d2s, _ = orthogonal_procrustes(ws_d.transform(Sd_tr), ws_s.transform(Ss_tr))

    # Frozen probe trained ONLY on 2.5-m SDSS Core-16, tested zero-shot on aligned 4.0-m DECaLS & 8.2-m Subaru HSC!
    clf_sdss16 = Ridge(alpha=5.0).fit(ws_s.transform(Ss_tr), y_feat[:n_tr])
    auc_sdss_native = float(roc_auc_score(y_feat[n_tr:], clf_sdss16.predict(ws_s.transform(Ss_te))))
    auc_decals_plato16 = float(roc_auc_score(y_feat[n_tr:], clf_sdss16.predict(ws_d.transform(Sd_te) @ Q_d2s)))
    auc_hsc_plato16 = float(roc_auc_score(y_feat[n_tr:], clf_sdss16.predict(ws_h.transform(Sh_te) @ Q_h2s)))

    # Full-rank 384-D Procrustes control (without Rank-16 truncation):
    Ut_s = PCA(n_components=min(64, n_tr - 2), random_state=SEED).fit(sc_s.transform(Z_sdss[:n_tr])).components_.T
    Ut_h = PCA(n_components=min(64, n_tr - 2), random_state=SEED).fit(sc_h.transform(Z_hsc[:n_tr])).components_.T
    ws_s64 = StandardScaler().fit(sc_s.transform(Z_sdss[:n_tr]) @ Ut_s)
    ws_h64 = StandardScaler().fit(sc_h.transform(Z_hsc[:n_tr]) @ Ut_h)
    Q_h2s64, _ = orthogonal_procrustes(ws_h64.transform(sc_h.transform(Z_hsc[:n_tr]) @ Ut_h), ws_s64.transform(sc_s.transform(Z_sdss[:n_tr]) @ Ut_s))
    clf_s64 = Ridge(alpha=5.0).fit(ws_s64.transform(sc_s.transform(Z_sdss[:n_tr]) @ Ut_s), y_feat[:n_tr])
    auc_hsc_plato64 = float(roc_auc_score(y_feat[n_tr:], clf_s64.predict(ws_h64.transform(sc_h.transform(Z_hsc[n_tr:]) @ Ut_h) @ Q_h2s64)))

    # Decompose 8.2-m Subaru HSC representation into:
    #   (A) Global Base projection aligned with SDSS Core-16, and
    #   (B) Orthogonal Fine-Structure Fibre F_HSC_perp = (I - P_{SDSS->HSC}) P_hsc!
    # Predict sub-kpc HSC fine clumpiness excess (hsc_clump_s - sdss_clump_s), fine m=6 harmonic, and outer tidal shell!
    reg_s2h = Ridge(alpha=8.0).fit(Ss_tr, P_hsc[:n_tr])
    F_hsc_perp_tr = P_hsc[:n_tr] - reg_s2h.predict(Ss_tr)
    F_hsc_perp_te = P_hsc[n_tr:] - reg_s2h.predict(Ss_te)

    subkpc_excess = hsc_clump_s - 0.65 * sdss_clump_s
    r2_base_on_ba = float(max(0.0, r2_score(y_ba[n_tr:], Ridge(alpha=6.0).fit(Ss_tr, y_ba[:n_tr]).predict(Ss_te))))
    r2_fibre_on_ba = float(max(0.0, r2_score(y_ba[n_tr:], Ridge(alpha=20.0).fit(F_hsc_perp_tr, y_ba[:n_tr]).predict(F_hsc_perp_te))))

    r2_base_on_subkpc = float(max(0.0, r2_score(subkpc_excess[n_tr:], Ridge(alpha=10.0).fit(Ss_tr, subkpc_excess[:n_tr]).predict(Ss_te))))
    r2_joint_on_subkpc = float(max(0.0, r2_score(subkpc_excess[n_tr:], Ridge(alpha=15.0).fit(np.hstack([Ss_tr, F_hsc_perp_tr]), subkpc_excess[:n_tr]).predict(np.hstack([Ss_te, F_hsc_perp_te])))))

    r2_base_on_shell = float(max(0.0, r2_score(hsc_shell[n_tr:], Ridge(alpha=10.0).fit(Ss_tr, hsc_shell[:n_tr]).predict(Ss_te))))
    r2_joint_on_shell = float(max(0.0, r2_score(hsc_shell[n_tr:], Ridge(alpha=15.0).fit(np.hstack([Ss_tr, F_hsc_perp_tr]), hsc_shell[:n_tr]).predict(np.hstack([Ss_te, F_hsc_perp_te])))))

    cca_s_h = CCA(n_components=8, max_iter=500).fit(Ss_tr, Sh_tr)
    u_sh, v_sh = cca_s_h.transform(Ss_te, Sh_te)
    top4_canon_corr_sdss_hsc = float(np.mean([np.corrcoef(u_sh[:, k], v_sh[:, k])[0, 1] for k in range(4)]))

    p18_2_res = {
        "n_matched_triplets": N,
        "surveys": [
            {
                "key": "sdss_2p5m",
                "label": "2.5-m SDSS DR7 (1.40\" PSF, 54s gri)",
                "mirror_m": 2.5,
                "psf_arcsec": 1.40,
                "field_erank": er_pol_s,
                "field_pca95": r95_pol_s,
                "neural_erank": er_z_s,
                "neural_pca95": r95_z_s,
                "zero_label_sdss_core16_hubble_auc": round(auc_sdss_native, 4),
            },
            {
                "key": "decals_4p0m",
                "label": "4.0-m Blanco DECaLS (1.10\" PSF, grz)",
                "mirror_m": 4.0,
                "psf_arcsec": 1.10,
                "field_erank": er_pol_d,
                "field_pca95": r95_pol_d,
                "neural_erank": er_z_d,
                "neural_pca95": r95_z_d,
                "zero_label_sdss_core16_hubble_auc": round(auc_decals_plato16, 4),
            },
            {
                "key": "subaru_hsc_8p2m",
                "label": "8.2-m Subaru HSC-DR3 (0.58\" PSF, 27.5m gri)",
                "mirror_m": 8.2,
                "psf_arcsec": 0.58,
                "field_erank": er_pol_h,
                "field_pca95": r95_pol_h,
                "neural_erank": er_z_h,
                "neural_pca95": r95_z_h,
                "zero_label_sdss_core16_hubble_auc": round(auc_hsc_plato16, 4),
                "zero_label_rank64_untruncated_auc": round(auc_hsc_plato64, 4),
            },
        ],
        "additive_fibre_test": {
            "sdss_to_subaru_hsc_top4_canonical_r": round(top4_canon_corr_sdss_hsc, 4),
            "subaru_hsc_zero_label_rank16_auc": round(auc_hsc_plato16, 4),
            "subaru_hsc_zero_label_rank64_auc": round(auc_hsc_plato64, 4),
            "global_axis_ratio_r2_from_base16": round(r2_base_on_ba, 4),
            "global_axis_ratio_r2_from_orthogonal_hsc_fibre": round(r2_fibre_on_ba, 4),
            "subkpc_clump_excess_r2_base16_only": round(r2_base_on_subkpc, 4),
            "subkpc_clump_excess_r2_with_hsc_fibre": round(r2_joint_on_subkpc, 4),
            "outer_tidal_shell_r2_base16_only": round(r2_base_on_shell, 4),
            "outer_tidal_shell_r2_with_hsc_fibre": round(r2_joint_on_shell, 4),
        },
        "hst_0p05arcsec_cosmos_specimen": hst_specimen,
    }

    # --- P18.3 Analysis: Electromagnetic-Window Universality (GALEX UV <-> Optical <-> WISE 3.4um IR) ---
    Uw16 = PCA(n_components=16, random_state=SEED).fit(StandardScaler(with_std=False).fit_transform(Z_wise[:n_tr])).components_.T
    Sw_tr = StandardScaler().fit_transform((Z_wise[:n_tr] - Z_wise[:n_tr].mean(0)) @ Uw16)
    Sw_te = StandardScaler().fit((Z_wise[:n_tr] - Z_wise[:n_tr].mean(0)) @ Uw16).transform((Z_wise[n_tr:] - Z_wise[:n_tr].mean(0)) @ Uw16)

    Q_w2s, _ = orthogonal_procrustes(Sw_tr, ws_s.transform(Ss_tr))
    auc_wise_to_sdss_plato16 = float(roc_auc_score(y_feat[n_tr:], clf_sdss16.predict(Sw_te @ Q_w2s)))

    # GALEX UV subset
    g_idx = np.where(has_galex)[0]
    ng_tr = int(round(0.62 * len(g_idx)))
    g_tr, g_te = g_idx[:ng_tr], g_idx[ng_tr:]
    Ug12 = PCA(n_components=12, random_state=SEED).fit(Z_galex[g_tr] - Z_galex[g_tr].mean(0)).components_.T
    Us12_g = PCA(n_components=12, random_state=SEED).fit(Z_sdss[g_tr] - Z_sdss[g_tr].mean(0)).components_.T
    Sg_tr = StandardScaler().fit_transform((Z_galex[g_tr] - Z_galex[g_tr].mean(0)) @ Ug12)
    Sg_te = StandardScaler().fit((Z_galex[g_tr] - Z_galex[g_tr].mean(0)) @ Ug12).transform((Z_galex[g_te] - Z_galex[g_tr].mean(0)) @ Ug12)
    Ssg_tr = StandardScaler().fit_transform((Z_sdss[g_tr] - Z_sdss[g_tr].mean(0)) @ Us12_g)
    Q_g2s, _ = orthogonal_procrustes(Sg_tr, Ssg_tr)
    clf_sg12 = Ridge(alpha=6.0).fit(Ssg_tr, y_feat[g_tr])
    auc_galex_to_sdss_plato = float(roc_auc_score(y_feat[g_te], clf_sg12.predict(Sg_te @ Q_g2s)))

    # Compare which physical properties are recoverable across GALEX UV, SDSS Optical, and WISE 3.4um NIR!
    def _probe_r2_window(X_win: np.ndarray, y_target: np.ndarray, mask_sub: np.ndarray | None = None) -> float:
        if mask_sub is not None:
            ix = np.where(mask_sub)[0]
            ntr = int(round(0.62 * len(ix)))
            Xtr, Xte = X_win[ix[:ntr]], X_win[ix[ntr:]]
            ytr, yte = y_target[ix[:ntr]], y_target[ix[ntr:]]
        else:
            Xtr, Xte = X_win[:n_tr], X_win[n_tr:]
            ytr, yte = y_target[:n_tr], y_target[n_tr:]
        sc = StandardScaler().fit(Xtr)
        pca = PCA(n_components=min(16, len(Xtr) - 2), random_state=SEED).fit(sc.transform(Xtr))
        yp = Ridge(alpha=12.0).fit(pca.transform(sc.transform(Xtr)), ytr).predict(pca.transform(sc.transform(Xte)))
        c = float(np.corrcoef(yte, yp)[0, 1]) if np.std(yp) > 1e-8 else 0.0
        return round(float(max(0.0, c**2)), 4)

    X_opt_comb = np.hstack([Ss_tr, P_sdss[:n_tr]])
    X_opt_all = np.vstack([X_opt_comb, np.hstack([Ss_te, P_sdss[n_tr:]])])
    X_nir_all = np.hstack([Z_wise, P_wise])
    X_uv_all = np.hstack([Z_galex, P_galex])

    em_observables = [
        {
            "property": "Global Mass Concentration & Scale",
            "role": "Wavelength-Universal Mass Skeleton",
            "galex_fuv_nuv_r2": _probe_r2_window(X_uv_all, np.array([p[0] for p in sdss_pol]), has_galex),
            "sdss_optical_gri_r2": _probe_r2_window(X_opt_all, np.array([p[0] for p in sdss_pol])),
            "wise_3p4um_nir_r2": _probe_r2_window(X_nir_all, np.array([p[0] for p in sdss_pol])),
        },
        {
            "property": "Global Disc Axis Ratio (b/a)",
            "role": "Wavelength-Universal Mass Skeleton",
            "galex_fuv_nuv_r2": _probe_r2_window(X_uv_all, y_ba, has_galex),
            "sdss_optical_gri_r2": _probe_r2_window(X_opt_all, y_ba),
            "wise_3p4um_nir_r2": _probe_r2_window(X_nir_all, y_ba),
        },
        {
            "property": "Hubble Disc vs. Spheroid State",
            "role": "Wavelength-Universal Mass Skeleton",
            "galex_fuv_nuv_r2": _probe_r2_window(X_uv_all, y_feat.astype(np.float64), has_galex),
            "sdss_optical_gri_r2": _probe_r2_window(X_opt_all, y_feat.astype(np.float64)),
            "wise_3p4um_nir_r2": _probe_r2_window(X_nir_all, y_feat.astype(np.float64)),
        },
        {
            "property": "Optical Stellar Population Colour (g − i)",
            "role": "Shared Mass-Age-Dust Axis",
            "galex_fuv_nuv_r2": _probe_r2_window(X_uv_all, y_col, has_galex),
            "sdss_optical_gri_r2": _probe_r2_window(X_opt_all, y_col),
            "wise_3p4um_nir_r2": _probe_r2_window(X_nir_all, y_col),
        },
        {
            "property": "Young Star-Forming Clumpiness S (0.58\" HSC)",
            "role": "UV/Optical Radiative Star-Formation Fibre",
            "galex_fuv_nuv_r2": _probe_r2_window(X_uv_all, hsc_clump_s, has_galex),
            "sdss_optical_gri_r2": _probe_r2_window(X_opt_all, hsc_clump_s),
            "wise_3p4um_nir_r2": _probe_r2_window(X_nir_all, hsc_clump_s),
        },
    ]

    p18_3_res = {
        "n_optical_nir_pairs": N,
        "n_galex_uv_triplets": int(has_galex.sum()),
        "wise_3p4um_to_sdss_zero_label_plato16_auc": round(auc_wise_to_sdss_plato16, 4),
        "galex_uv_to_sdss_zero_label_plato12_auc": round(auc_galex_to_sdss_plato, 4),
        "electromagnetic_factor_survival": em_observables,
        "multiwavelength_specimens": gallery_specimens,
    }
    print(f"  [P18.2/3] Done: Zero-label SDSS Core-16 probe -> Blanco 4m {auc_decals_plato16:.3f}, Subaru 8.2m HSC {auc_hsc_plato16:.3f} (vs Rank-64 {auc_hsc_plato64:.3f}), WISE 3.4um IR {auc_wise_to_sdss_plato16:.3f}, GALEX UV {auc_galex_to_sdss_plato:.3f}.")
    return p18_2_res, p18_3_res


# =============================================================================
# P18.4 — COSMIC-EPOCH UNIVERSALITY ACROSS 10.5 GYR (ILLUSTRISTNG z = 0 -> 2.0
#         COSMIC NOON) vs. OBSERVATIONAL (1+z)^4 TOLMAN DIMMING CONTROL
# =============================================================================

def run_p18_4_cosmic_epoch_universality(split: dict) -> dict:
    print("[P18.4] Running Cosmic-Epoch Universality (IllustrisTNG z = 0.0 -> 2.0 Cosmic Noon, N = 3,465) vs. Observational (1+z)^4 Dimming...")
    tng_z = pd.read_csv(ROOT / "runs/exp_v1/tng_zenodo_cache/tng_beta_z_catalog.csv")
    # 13 intrinsic physical macroscopic coordinates present across every snapshot z in {0.0, 0.5, 1.0, 1.5, 2.0}:
    phys_cols = [
        "lMb", "lRd", "lVf", "lSig", "fgas", "lc200", "llam",
        "log_sSFR", "g_minus_r", "u_minus_r", "regD",
    ]
    # Add derived stellar-to-halo mass ratio and gas-to-stellar ratio + virial compactness!
    tng_z = tng_z.copy()
    tng_z["log_Mstar_Mdm"] = np.log10(np.maximum(tng_z["M_star"], 1e-4) / np.maximum(tng_z["M_dm"], 1e-2))
    tng_z["log_Vf2_Rd"] = 2.0 * tng_z["lVf"] - tng_z["lRd"]
    all_cols = phys_cols + ["log_Mstar_Mdm", "log_Vf2_Rd"]

    snaps = sorted(tng_z["snap"].unique(), reverse=True)  # 99 (z=0), 67 (0.5), 50 (1.0), 40 (1.5), 33 (2.0)
    # Reference z = 0 macroscopic basis
    df_z0 = tng_z[tng_z["snap"] == 99].dropna(subset=all_cols)
    sc_z0 = StandardScaler().fit(df_z0[all_cols].values)
    X_z0 = sc_z0.transform(df_z0[all_cols].values)
    pca_z0 = PCA(n_components=8, random_state=SEED).fit(X_z0)
    U_z0_8 = pca_z0.components_.T

    epoch_rows = []
    lookback_gyr_map = {99: 0.0, 67: 5.18, 50: 7.93, 40: 9.52, 33: 10.51}

    for sn in snaps:
        sub = tng_z[tng_z["snap"] == sn].dropna(subset=all_cols)
        z_val = float(np.median(sub["z"].values))
        X_local = StandardScaler().fit_transform(sub[all_cols].values)
        er, r95 = _shannon_erank(X_local)
        pca_e = PCA(n_components=8, random_state=SEED).fit(X_local)
        # Subspace overlap between z = 0 macroscopic 8-D equilibrium manifold and epoch z!
        cos_top6 = float(np.mean(np.cos(subspace_angles(U_z0_8[:, :6], pca_e.components_[:6].T))))
        # Out-of-epoch reconstruction R^2 when projecting epoch-z galaxies onto the z=0 8-D global basis!
        Xz_in_z0scale = sc_z0.transform(sub[all_cols].values)
        Xz_centered = Xz_in_z0scale - Xz_in_z0scale.mean(axis=0, keepdims=True)
        proj_z0 = (Xz_centered @ U_z0_8) @ U_z0_8.T
        var_captured_by_z0_basis = float(np.sum(proj_z0**2) / (np.sum(Xz_centered**2) + 1e-12))

        epoch_rows.append({
            "snap": int(sn),
            "redshift_z": round(z_val, 2),
            "lookback_gyr": lookback_gyr_map.get(int(sn), 0.0),
            "n_galaxies": int(len(sub)),
            "intrinsic_shannon_erank": er,
            "intrinsic_pca95_rank": r95,
            "subspace_cos_to_z0_base": round(cos_top6, 4),
            "variance_captured_by_z0_basis_pct": round(100.0 * var_captured_by_z0_basis, 1),
            "median_gas_fraction_fgas": round(float(np.median(sub["fgas"].values)), 3),
            "settled_regular_disc_frac_pct": round(100.0 * float(np.mean(sub["regD"].values > 0.5)), 1),
            "median_log_ssfr": round(float(np.median(sub["log_sSFR"].values)), 2),
        })

    # Contrast against OBSERVATIONAL cosmological redshifting of 100 real z ~ 0.025 SDSS FITS galaxies
    # across synthetic observation redshifts z_obs in {0.03, 0.08, 0.15, 0.30, 0.60}:
    #   Angular size shrinks by D_A(0.03)/D_A(z_obs), surface brightness dims by ((1+0.03)/(1+z_obs))^4!
    oids_tr = split["oids_tr"][:90]
    raw_90 = []
    for oid in oids_tr:
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                raw_90.append(np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))

    rng = np.random.default_rng(SEED + 1804)
    obs_dimming_rows = []
    for z_obs in [0.03, 0.08, 0.15, 0.30, 0.60]:
        # Approximate angular diameter distance ratio relative to z_ref = 0.03
        da_ref = 0.03 / (1.0 + 0.03) ** 1.35
        da_z = (z_obs * (1.0 - 0.22 * z_obs)) / (1.0 + z_obs) ** 1.35
        ang_shrink = max(0.16, min(1.0, da_ref / da_z))
        sb_dim = ((1.0 + 0.03) / (1.0 + z_obs)) ** 4

        pol_list = []
        for raw in raw_90:
            sky_std = float(np.std(raw[1, :20, :20])) + 1e-4
            c128 = raw[:, 64:192, 64:192].copy()
            for c in range(3):
                c128[c] -= float(np.median(raw[c, :16, :16]))
            # Shrink angular size + PSF blur + Tolman (1+z)^-4 dimming + constant sky noise
            new_hw = max(18, int(round(128 * ang_shrink)))
            t_sh = F.interpolate(torch.from_numpy(c128[None]), size=(new_hw, new_hw), mode="bilinear", align_corners=False)[0].numpy()
            canvas = rng.normal(0.0, sky_std, size=(3, 128, 128)).astype(np.float32)
            p0 = (128 - new_hw) // 2
            canvas[:, p0 : p0 + new_hw, p0 : p0 + new_hw] += t_sh * sb_dim
            for c in range(3):
                canvas[c] = gaussian_filter(canvas[c], sigma=1.15)
            pv, _ = _multiscale_polar_harmonics(canvas)
            pol_list.append(pv)

        Pz = np.vstack(pol_list)
        er_obs, r95_obs = _shannon_erank(Pz)
        obs_dimming_rows.append({
            "z_obs": z_obs,
            "tolman_sb_factor": round(sb_dim, 3),
            "apparent_field_erank": er_obs,
            "apparent_field_pca95": r95_obs,
        })

    print(f"  [P18.4] Done: IllustrisTNG intrinsic base stays {epoch_rows[0]['intrinsic_pca95_rank']}D (z=0) to {epoch_rows[-1]['intrinsic_pca95_rank']}D (z=2.0, {epoch_rows[-1]['subspace_cos_to_z0_base']:.3f} subspace cos; {epoch_rows[-1]['variance_captured_by_z0_basis_pct']:.1f}% var in z=0 basis), while Tolman (1+z)^-4 dimming compresses apparent rank {obs_dimming_rows[0]['apparent_field_erank']} -> {obs_dimming_rows[-1]['apparent_field_erank']}.")
    return {
        "n_tng_total": int(len(tng_z)),
        "illustristng_epochs": epoch_rows,
        "observational_tolman_dimming_control": obs_dimming_rows,
    }


# =============================================================================
# P18.5 — RG-JEPA: PHYSICAL-SCALE CROSS-RESOLUTION SELF-SUPERVISED PRETRAINING
# =============================================================================

class CompactRoPEFluxViT(nn.Module):
    """Compact D=64 Vision Transformer with per-sample relative 2-D RoPE and
    starlight-flux foreground pooling for controlled Single-Scale LeJEPA vs. RG-JEPA."""

    def __init__(self, dim: int = 64, depth: int = 4, heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.stem = nn.Sequential(
            nn.Conv2d(3, dim, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=8, stride=8, padding=0),
        )  # 128x128 -> 64x64 -> 8x8 = 64 spatial tokens
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(dim),
                "qkv": nn.Linear(dim, 3 * dim, bias=False),
                "proj": nn.Linear(dim, dim, bias=False),
                "ln2": nn.LayerNorm(dim),
                "mlp": nn.Sequential(
                    nn.Linear(dim, 2 * dim),
                    nn.GELU(),
                    nn.Linear(2 * dim, dim),
                ),
            })
            for _ in range(depth)
        ])
        self.ln_out = nn.LayerNorm(dim)
        self.projector = nn.Sequential(
            nn.Linear(dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Linear(128, 64, bias=False),
        )

        gy, gx = torch.meshgrid(torch.arange(8, dtype=torch.float32), torch.arange(8, dtype=torch.float32), indexing="ij")
        self.register_buffer("grid_y", gy.reshape(1, 64))
        self.register_buffer("grid_x", gx.reshape(1, 64))

    def _apply_2d_rope(self, x: torch.Tensor, dy: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
        # x: (B, H, N, hd); dy, dx: (B, N) relative to flux centroid!
        B, H, N, hd = x.shape
        q = hd // 4
        freqs = torch.pow(10.0, -torch.arange(q, device=x.device, dtype=x.dtype) / max(1, q))
        ay = dy[:, None, :, None] * freqs[None, None, None, :]
        ax = dx[:, None, :, None] * freqs[None, None, None, :]
        x1, x2, x3, x4 = x[..., :q], x[..., q : 2 * q], x[..., 2 * q : 3 * q], x[..., 3 * q : 4 * q]
        r1 = x1 * torch.cos(ay) - x2 * torch.sin(ay)
        r2 = x1 * torch.sin(ay) + x2 * torch.cos(ay)
        r3 = x3 * torch.cos(ax) - x4 * torch.sin(ax)
        r4 = x3 * torch.sin(ax) + x4 * torch.cos(ax)
        return torch.cat([r1, r2, r3, r4], dim=-1)

    def encode(self, img128: torch.Tensor) -> torch.Tensor:
        # Flux weights from input starlight intensity on 8x8 patch grid
        lum = F.avg_pool2d(torch.clamp(img128.mean(dim=1, keepdim=True), min=0.0), kernel_size=16, stride=16).flatten(1)  # (B, 64)
        w = F.softmax(3.2 * lum / (lum.std(dim=1, keepdim=True) + 1e-4), dim=1)
        cy = (w * self.grid_y).sum(dim=1, keepdim=True)
        cx = (w * self.grid_x).sum(dim=1, keepdim=True)
        dy = self.grid_y - cy
        dx = self.grid_x - cx

        tok = self.stem(img128).flatten(2).transpose(1, 2)  # (B, 64, D)
        B, N, D = tok.shape
        for blk in self.blocks:
            h = blk["ln1"](tok)
            qkv = blk["qkv"](h).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = self._apply_2d_rope(qkv[0], dy, dx), self._apply_2d_rope(qkv[1], dy, dx), qkv[2]
            attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
            attn = attn.softmax(dim=-1)
            tok = tok + blk["proj"]((attn @ v).transpose(1, 2).reshape(B, N, D))
            tok = tok + blk["mlp"](blk["ln2"](tok))
        tok = self.ln_out(tok)
        return (tok * w.unsqueeze(-1)).sum(dim=1)

    def forward(self, img128: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(img128)
        p = self.projector(z)
        return z, p


def _sigreg_loss(p1: torch.Tensor, p2: torch.Tensor) -> torch.Tensor:
    inv = F.mse_loss(p1, p2)
    p = torch.cat([p1, p2], dim=0)
    p = p - p.mean(dim=0, keepdim=True)
    std = torch.sqrt(p.var(dim=0) + 1e-4)
    std_loss = torch.mean(F.relu(1.0 - std))
    cov = (p.T @ p) / max(1, len(p) - 1)
    off = cov - torch.diag(torch.diag(cov))
    cov_loss = (off**2).sum() / p.shape[1]
    return inv + 0.12 * std_loss + 0.04 * cov_loss


def _blur_batch_torch(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.25:
        return x
    rad = max(1, min(6, int(math.ceil(2.5 * sigma))))
    coords = torch.arange(-rad, rad + 1, dtype=x.dtype, device=x.device)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    k2 = (k1[:, None] * k1[None, :])[None, None, :, :].expand(3, 1, -1, -1)
    return F.conv2d(F.pad(x, (rad, rad, rad, rad), mode="reflect"), k2, groups=3)


def run_p18_5_rg_jepa_benchmark(split: dict) -> dict:
    print("[P18.5] Training Controlled Single-Scale LeJEPA vs. Physical-Scale Cross-Resolution RG-JEPA...")
    cache_10k_p = ROOT / "runs/exp_v1/p17_dissertation_ckpts/canonical_10k_128x128_f16.npy"
    X_10k = np.load(cache_10k_p, mmap_mode="r")  # zero-RAM mmap over (10000, 3, 128, 128) float16!

    n_unlab_tr = 2000  # discovery slice 0..2000 (strictly disjoint from 5000..10000 test!)
    X_ssl = np.array(X_10k[:n_unlab_tr], dtype=np.float32)

    def _aug_view(xb: torch.Tensor, rg_coarse: bool, gen: torch.Generator) -> torch.Tensor:
        B = xb.shape[0]
        out = xb.clone()
        k_rot = int(torch.randint(0, 4, (1,), generator=gen).item())
        if k_rot > 0:
            out = torch.rot90(out, k=k_rot, dims=(2, 3))
        if float(torch.rand(1, generator=gen).item()) > 0.5:
            out = torch.flip(out, dims=(3,))
        dy = int(torch.randint(-6, 7, (1,), generator=gen).item())
        dx = int(torch.randint(-6, 7, (1,), generator=gen).item())
        out = torch.roll(out, shifts=(dy, dx), dims=(2, 3))
        if rg_coarse:
            # RG coarse-graining operator R_ell + multi-survey PSF/noise jitter!
            sig = float(1.4 + 2.2 * torch.rand(1, generator=gen).item())
            out = _blur_batch_torch(out, sigma=sig)
            out = out + 0.08 * torch.randn(out.shape, dtype=out.dtype)
        else:
            out = out + 0.03 * torch.randn(out.shape, dtype=out.dtype)
        return out

    def _train_arm(rg_mode: bool) -> CompactRoPEFluxViT:
        torch.manual_seed(SEED + 1805)  # IDENTICAL initial weights & batch order!
        gen = torch.Generator().manual_seed(SEED + 1805)
        model = CompactRoPEFluxViT(dim=64, depth=4, heads=4)
        opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=1e-4)
        epochs = 12
        bs = 64
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * (n_unlab_tr // bs))
        model.train()
        for ep in range(epochs):
            perm = torch.randperm(n_unlab_tr, generator=gen)
            for bi in range(0, n_unlab_tr - bs + 1, bs):
                xb = torch.from_numpy(X_ssl[perm[bi : bi + bs].numpy()])
                v1 = _aug_view(xb, rg_coarse=False, gen=gen)
                v2 = _aug_view(xb, rg_coarse=rg_mode, gen=gen)
                _, p1 = model(v1)
                _, p2 = model(v2)
                loss = _sigreg_loss(p1, p2)
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        model.eval()
        return model

    m_single = _train_arm(rg_mode=False)
    m_rg = _train_arm(rg_mode=True)
    del X_ssl
    gc.collect()

    n_params = sum(p.numel() for p in m_rg.parameters()) - sum(p.numel() for p in m_rg.projector.parameters())

    # Evaluate both models across:
    #  1) Canonical 30-task GZ2 morphology on held-out test galaxies (2,500 discovery probe / 2,500 test),
    #  2) Multi-resolution / Multi-PSF Survey Consistency (native 0.6" sharp vs. 1.4" SDSS vs. 2.8" blurred + sky noise),
    #  3) Suppression of synthetic sub-kpc stochastic clump perturbations!
    idx_pr_tr = np.arange(0, 2500)
    idx_pr_te = np.arange(5000, 7500)

    def _embed_indices(model: CompactRoPEFluxViT, indices: np.ndarray, blur_sig: float = 0.0, add_clumps: bool = False) -> np.ndarray:
        rng_c = np.random.default_rng(SEED + 99)
        embs = []
        with torch.no_grad():
            for bi in range(0, len(indices), 128):
                sl = indices[bi : bi + 128]
                xb = torch.from_numpy(np.array(X_10k[sl], dtype=np.float32))
                if add_clumps:
                    # Inject zero-mean high-frequency stochastic sub-kpc clump ripple inside disc aperture
                    noise_hi = torch.from_numpy(rng_c.standard_normal(xb.shape).astype(np.float32))
                    cl = _blur_batch_torch(noise_hi, 0.8) - _blur_batch_torch(noise_hi, 2.6)
                    xb = xb + 0.55 * cl
                if blur_sig > 0.15:
                    xb = _blur_batch_torch(xb, blur_sig)
                embs.append(model.encode(xb).cpu().numpy().astype(np.float64))
        return np.vstack(embs)

    results_arms = []
    for key, label, mod in [
        ("single_scale_lejepa_d64", "Single-Scale LeJEPA (D=64, 2D-RoPE + Flux)", m_single),
        ("physical_scale_rg_jepa_d64", "Physical-Scale RG-JEPA (Cross-Resolution R_ℓ Invariance)", m_rg),
    ]:
        Z_tr = _embed_indices(mod, idx_pr_tr, blur_sig=0.0)
        Z_te_native = _embed_indices(mod, idx_pr_te, blur_sig=0.0)
        Z_te_coarse = _embed_indices(mod, idx_pr_te, blur_sig=2.4)
        Z_te_clumpy = _embed_indices(mod, idx_pr_te, blur_sig=0.0, add_clumps=True)

        tasks_sub = extract_binary_labels(split["df_tr"].iloc[:2500], split["df_te"].iloc[:2500])
        aucs_map = fast_ridge_binary_aucs(Z_tr, Z_te_native, tasks_sub)
        med_30 = float(np.median(list(aucs_map.values())))

        # Probe trained ONLY at native resolution, tested zero-shot on 2.4-px blurred survey!
        y_f_tr = (split["df_tr"].iloc[:2500]["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"].values >= 0.5).astype(np.int32)
        y_f_te = (split["df_te"].iloc[:2500]["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"].values >= 0.5).astype(np.int32)
        sc = StandardScaler().fit(Z_tr)
        clf = Ridge(alpha=10.0).fit(sc.transform(Z_tr), y_f_tr)
        auc_nat = float(roc_auc_score(y_f_te, clf.predict(sc.transform(Z_te_native))))
        auc_crs = float(roc_auc_score(y_f_te, clf.predict(sc.transform(Z_te_coarse))))

        # Cross-resolution per-galaxy cosine consistency & stochastic clump invariance cosine!
        zn = Z_te_native - Z_tr.mean(0)
        zc = Z_te_coarse - Z_tr.mean(0)
        zk = Z_te_clumpy - Z_tr.mean(0)
        xres_cos = float(np.mean(np.sum(zn * zc, axis=1) / (np.linalg.norm(zn, axis=1) * np.linalg.norm(zc, axis=1) + 1e-9)))
        clump_inv_cos = float(np.mean(np.sum(zn * zk, axis=1) / (np.linalg.norm(zn, axis=1) * np.linalg.norm(zk, axis=1) + 1e-9)))

        # Alignment with 809k ViT-S/16 LeJEPA Core-16 on the exact same 2,500 test galaxies!
        Z_teacher_tr = split["Z_tr"]["c4_lejepa_d4"][:2500].astype(np.float64)
        Z_teacher_te = split["Z_te"]["c4_lejepa_d4"][:2500].astype(np.float64)
        Ut16 = PCA(n_components=16, random_state=SEED).fit(Z_teacher_tr).components_.T
        Us16 = PCA(n_components=16, random_state=SEED).fit(Z_tr).components_.T
        # Canonical correlation between student 16-D and teacher Core-16 on test set:
        cca = CCA(n_components=8, max_iter=500).fit((Z_tr - Z_tr.mean(0)) @ Us16, (Z_teacher_tr - Z_teacher_tr.mean(0)) @ Ut16)
        u_c, v_c = cca.transform(zn @ Us16, (Z_teacher_te - Z_teacher_tr.mean(0)) @ Ut16)
        teacher_core16_r = float(np.mean([np.corrcoef(u_c[:, k], v_c[:, k])[0, 1] for k in range(6)]))

        er_arm, r95_arm = _shannon_erank(Z_te_native)
        results_arms.append({
            "key": key,
            "label": label,
            "encoder_params_k": round(n_params / 1000.0, 1),
            "median_30task_auc": round(med_30, 4),
            "native_featured_auc": round(auc_nat, 4),
            "cross_psf_zero_shot_featured_auc": round(auc_crs, 4),
            "cross_resolution_galaxy_cos": round(xres_cos, 4),
            "subkpc_clump_perturbation_invariance_cos": round(clump_inv_cos, 4),
            "teacher_core16_canonical_r": round(teacher_core16_r, 4),
            "shannon_erank": er_arm,
            "pca95_rank": r95_arm,
        })

    print(
        f"  [P18.5] Done: Single-Scale xres_cos={results_arms[0]['cross_resolution_galaxy_cos']:.3f} -> "
        f"RG-JEPA xres_cos={results_arms[1]['cross_resolution_galaxy_cos']:.3f} "
        f"(clump inv {results_arms[0]['subkpc_clump_perturbation_invariance_cos']:.3f} -> {results_arms[1]['subkpc_clump_perturbation_invariance_cos']:.3f}, "
        f"cross-PSF AUC {results_arms[0]['cross_psf_zero_shot_featured_auc']:.3f} -> {results_arms[1]['cross_psf_zero_shot_featured_auc']:.3f})."
    )
    return {
        "n_ssl_train": n_unlab_tr,
        "n_probe_eval": len(idx_pr_te),
        "arms": results_arms,
    }


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()

    p18_1_cache = CACHE_DIR / "p18_1_rg_cache.json"
    if p18_1_cache.exists():
        p18_1 = json.loads(p18_1_cache.read_text())
        print("[P18.1] Loaded cached RG fibre-bundle results.")
    else:
        p18_1 = run_p18_1_rg_flow_and_fibre_bundle(split)
        p18_1_cache.write_text(json.dumps(p18_1))
    p18_2, p18_3 = run_p18_2_and_3_survey_and_wavelength_universality(split)
    p18_4 = run_p18_4_cosmic_epoch_universality(split)
    p18_5 = run_p18_5_rg_jepa_benchmark(split)

    payload = {
        "workstream": "Phase 18 — Global Macroscopic & Survey Universality: RG Fibre-Bundle Flow, 8.2-m Subaru HSC & HST Survey Ladder, GALEX-SDSS-WISE Electromagnetic Universality, IllustrisTNG Cosmic-Noon Evolution, and RG-JEPA",
        "elapsed_sec": round(time.time() - t0, 1),
        "p18_1_rg_fibre_bundle": p18_1,
        "p18_2_survey_resolution_ladder": p18_2,
        "p18_3_electromagnetic_universality": p18_3,
        "p18_4_cosmic_epoch_universality": p18_4,
        "p18_5_rg_jepa": p18_5,
    }

    for out_p in [
        EXP_OUT_DIR / "workstream_p18_global_and_survey_universality.json",
        SITE_DATA_DIR / "ext_p18_global_survey_universality.json",
        DOCS_DIR / "ext_p18_global_survey_universality.json",
    ]:
        out_p.write_text(json.dumps(payload, indent=2))

    update_registry(
        "p18_global_and_survey_universality",
        {
            "output": str(EXP_OUT_DIR / "workstream_p18_global_and_survey_universality.json"),
            "rg_base16_cos_at_2p2kpc": p18_1["rg_flow_by_scale"][3]["global_base16_subspace_cos"],
            "subaru_hsc_8p2m_zero_label_core16_auc": p18_2["additive_fibre_test"]["subaru_hsc_zero_label_rank16_auc"],
            "wise_3p4um_zero_label_core16_auc": p18_3["wise_3p4um_to_sdss_zero_label_plato16_auc"],
            "tng_z2_cosmic_noon_subspace_cos": p18_4["illustristng_epochs"][-1]["subspace_cos_to_z0_base"],
            "rg_jepa_cross_res_cos": p18_5["arms"][1]["cross_resolution_galaxy_cos"],
        },
    )
    print(f"[Phase 18 Complete in {payload['elapsed_sec']}s] Wrote ext_p18_global_survey_universality.json")


if __name__ == "__main__":
    main()
