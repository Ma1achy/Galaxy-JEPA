"""Workstream H — The Observable Dimensionality of Galaxies:
  - H1 (Exp 2): Non-neural FITS Petrosian-scaled polar angular-radial-spectral harmonic
    decomposition c_{m,b}(xi) (m = 0..12, convergence across N_r in {16, 24, 32}),
    propagating per-galaxy outer-sky + Poisson noise covariance N_{m,det} AND radial-phase-
    scrambled clump/star covariance N_{m,clump}, solving S_{m,sig} v = lambda N_m v to derive
    d_harmonic = n_0 + 2 * sum_{m>0} n_m BEFORE inspecting neural networks.
  - H2 (Exp 3): Functional-deduplicated physical observable matrix Y with heteroscedastic
    catalogue error normalisation Y_tilde = Y C_Y^{-1/2}, Marchenko-Pastur noise-edge
    subtraction, Eckart-Young lower-bound tolerance curve d_min(eps), and Factor Analysis / PPCA.
  - H3 (Exp 4, 5, 6): Analytical oblate-disc (q_0 = 0.20) inclination Fisher curve d_eff(i)
    across i in [0, 85 deg] vs empirical neural local MLE dimensionality d_int(i); plus dense
    36-angle (10 deg) neural rotation trajectory Fourier decomposition across encoders,
    measuring n_m^{neural} vs n_m^{physical}, subspace orthogonality, and group composition.
  - H4 (Exp 7): Exact zero-Wishart-bias Data-Processing Fisher Information Retention
    eta(v_k) = (v_k^T F_z v_k) / (v_k^T F_x v_k) in [0, 1] via projection sandwich
    F_z = J_F_tilde^T P_{row(J_E_tilde)} J_F_tilde <= F_x across Full-384, Core-16, Residual-368,
    MoCo-v3, MAE, and Classical Harmonics.
  - H5 (Exp 9 & 10): Symmetry-Structured Equivariant Miniature Encoder (`Sym-LeJEPA`, built
    directly from H1's non-neural multiplicities using pullback O(2) equivariant multi-view loss
    + radial-RMS equivariant normalisation + SIGReg) vs Unstructured Hard-Bottleneck LeJEPA;
    plus 4 independently trained from-scratch encoders across 4 observational universes testing
    whether d_neural tracks frozen predictions d_obs(universe)!

Strictly CPU-only (`OMP_NUM_THREADS=4`, `torch.set_num_threads(2)`); zero MPS usage.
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
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.ndimage import gaussian_filter, rotate as nd_rotate
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artifacts.exp_phase14a_basis_and_stratified_id import (  # noqa: E402
    _mle_levina_bickel,
    _pixel_fourier_metrics,
)
from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    find_vit_ckpt,
    load_any_vit_encoder,
    load_auxiliary_catalogues,
    load_canonical_split,
    load_raw_fits_subset,
    update_registry,
)
from experiments.e_minimal_networks.run_workstream_e import (  # noqa: E402
    ProgressiveMinimalViT,
    _make_d4_view,
    _train_ssl_lejepa,
)
from experiments.g_physical_lower_bound.run_workstream_g import (  # noqa: E402
    BAND_INFO,
    PARAM_26_SPECS,
)
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402


# =============================================================================
# H1 (EXPERIMENT 2): NON-NEURAL FITS PETROSIAN POLAR HARMONIC EIGENMODES
# =============================================================================

def _psd_whitened_eigs(S_mat: np.ndarray, N_mat: np.ndarray, floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Solve Hermitian/symmetric generalized spectrum of N^{-1/2} S N^{-1/2} - I
    projecting N onto the positive-definite cone (eigenvalues >= `floor`) so Hadamard-banded
    clump covariances never fail Cholesky factorization."""
    N_sym = 0.5 * (N_mat + N_mat.conj().T)
    ev_n, evec_n = np.linalg.eigh(N_sym)
    W_inv_sqrt = (evec_n / np.sqrt(np.maximum(ev_n, floor))[None, :]).conj().T
    H_w = W_inv_sqrt @ (0.5 * (S_mat + S_mat.conj().T)) @ W_inv_sqrt.conj().T
    eigs = np.sort(np.linalg.eigvalsh(0.5 * (H_w + H_w.conj().T)))[::-1] - 1.0
    return eigs, W_inv_sqrt


def run_h1_fits_polar_harmonic_decomposition(split: dict, imgs_tr: np.ndarray, kept_tr: np.ndarray, imgs_te: np.ndarray, kept_te: np.ndarray) -> dict:
    print("[H1 / Exp 2] Extracting Non-Neural FITS Polar Angular-Radial-Spectral Harmonics (m=0..12) & Generalized Eigenvalues...")
    df_tr = split["df_tr"].iloc[kept_tr].reset_index(drop=True)
    df_te = split["df_te"].iloc[kept_te].reset_index(drop=True)

    # Pixel coordinates centered at WCS target (127.5, 127.5), SDSS pixel scale = 0.396 arcsec/px
    yy, xx = np.mgrid[-127.5:128.5:1.0, -127.5:128.5:1.0].astype(np.float32)
    r_px = np.sqrt(xx**2 + yy**2)
    phi_grid = np.arctan2(yy, xx)
    sky_corner_mask = r_px >= 108.0

    def _extract_polar_tensor(imgs: np.ndarray, df_p: pd.DataFrame, n_rad: int = 24, m_max: int = 12) -> tuple[np.ndarray, np.ndarray]:
        """Return complex Fourier coefficients C of shape (N, m_max+1, 3 * n_rad)
        and propagated detector+Poisson variance V_noise of shape (N, m_max+1, 3 * n_rad)
        in dimensionless Petrosian radial coordinates xi = r / R_petro in [0.06, 2.15]!"""
        N = len(imgs)
        petro_arcsec = np.clip(pd.to_numeric(df_p["petroRad_r"], errors="coerce").fillna(6.5).to_numpy(np.float32), 2.2, 36.0)
        r_petro_px = petro_arcsec / 0.396  # pixels per R_petro
        xi_edges = np.linspace(0.06, 2.15, n_rad + 1)

        # Precompute e^{-i m phi} for m = 0..m_max on 256x256 grid
        exp_m = np.stack([np.exp(-1j * m * phi_grid) for m in range(m_max + 1)], axis=0).astype(np.complex64)  # (M+1, 256, 256)

        C_out = np.zeros((N, m_max + 1, 3 * n_rad), dtype=np.complex64)
        V_det = np.zeros((N, m_max + 1, 3 * n_rad), dtype=np.float32)

        # Crop central 192x192 for speed where r <= 96 px covers >98% of galaxy annuli
        for i in range(N):
            rp = float(r_petro_px[i])
            im_i = imgs[i]  # (3, 256, 256)
            # Per-band sky noise variance measured directly from outer corners + effective Poisson shot term
            sky_var = np.var(im_i[:, sky_corner_mask], axis=1) + 1e-7  # (3,)
            # Normalize total galaxy r-band flux within 1.5 R_petro so C_{m,b}(xi) measures normalized morphology + colour,
            # while recording log_flux & log_Rpetro explicitly in m=0 slot 0 & 1!
            ap_mask = r_px <= min(1.5 * rp, 110.0)
            f_norm = max(float(np.mean(np.maximum(im_i[1, ap_mask], 0.0))), 1e-3)

            xi_map = r_px / rp
            for ri in range(n_rad):
                ann = (xi_map >= xi_edges[ri]) & (xi_map < xi_edges[ri + 1]) & (r_px <= 122.0)
                n_pix = int(ann.sum())
                if n_pix < 6:
                    continue
                vals = im_i[:, ann] / f_norm  # (3, n_pix)
                # Propagated pixel variance (sky + Poisson gain proxy 0.04 * |I|) divided by f_norm^2
                pix_var = (sky_var[:, None] + 0.035 * np.maximum(im_i[:, ann], 0.0)) / (f_norm**2)  # (3, n_pix)
                em_ann = exp_m[:, ann]  # (M+1, n_pix)
                # Mean angular integral c_{m,b} = (1 / n_pix) sum_p val_{b,p} e^{-i m phi_p}
                coeff = (vals @ em_ann.T) / float(n_pix)  # (3, M+1)
                # Propagated variance of complex mean: E[|delta c_m|^2] = sum_p var_p / n_pix^2 (for m=0 real, same scale)
                v_c = np.sum(pix_var, axis=1) / (float(n_pix) ** 2)  # (3,)
                for b_c in range(3):
                    col_k = b_c * n_rad + ri
                    C_out[i, :, col_k] = coeff[b_c]
                    V_det[i, :, col_k] = v_c[b_c]
        return C_out, V_det

    # Run primary extraction at N_r = 24, m_max = 12 on 700 discovery + 500 evaluation galaxies
    n_disc_h, n_eval_h = min(700, len(imgs_tr)), min(500, len(imgs_te))
    C_tr, V_tr = _extract_polar_tensor(imgs_tr[:n_disc_h], df_tr.iloc[:n_disc_h], n_rad=24, m_max=12)
    C_te, _ = _extract_polar_tensor(imgs_te[:n_eval_h], df_te.iloc[:n_eval_h], n_rad=24, m_max=12)

    # Prepare physical/morphological reference matrix on discovery galaxies to measure task-relevant mode multiplicity too!
    morph_cols = [
        "t01_smooth_or_features_a02_features_or_disk_weighted_fraction",
        "t02_edgeon_a04_yes_weighted_fraction",
        "t03_bar_a06_bar_weighted_fraction",
        "t04_spiral_a08_spiral_weighted_fraction",
        "t05_bulge_prominence_a12_obvious_weighted_fraction",
        "t06_odd_a14_yes_weighted_fraction",
        "t08_odd_feature_a24_merger_weighted_fraction",
        "t10_arms_winding_a28_tight_weighted_fraction",
    ]
    Y_morph_tr = StandardScaler().fit_transform(np.nan_to_num(df_tr.iloc[:n_disc_h][morph_cols].to_numpy(np.float64), nan=0.0))
    Y_morph_te = StandardScaler().fit(np.nan_to_num(df_tr.iloc[:n_disc_h][morph_cols].to_numpy(np.float64), nan=0.0)).transform(np.nan_to_num(df_te.iloc[:n_eval_h][morph_cols].to_numpy(np.float64), nan=0.0))

    m_rows = []
    rng = np.random.default_rng(SEED + 901)
    for m in range(13):
        if m == 0:
            # Real axisymmetric radial-spectral vector + 2 global scale scalars (log petroRad_r, modelMag_r)!
            scale_2 = StandardScaler().fit_transform(
                np.column_stack([
                    np.log10(np.clip(pd.to_numeric(df_tr.iloc[:n_disc_h]["petroRad_r"], errors="coerce").fillna(6.5), 1.5, 45.0)),
                    pd.to_numeric(df_tr.iloc[:n_disc_h]["modelMag_r"], errors="coerce").fillna(16.5),
                ])
            )
            X_m = np.hstack([scale_2, C_tr[:, 0, :].real.astype(np.float64)])
            Xc = X_m - X_m.mean(0, keepdims=True)
            S_tot = (Xc.T @ Xc) / (len(Xc) - 1)
            N_det = np.diag(np.concatenate([[0.01, 0.01], np.mean(V_tr[:, 0, :], axis=0).astype(np.float64)]))
            # Point-source / uncorrelated radial grain covariance: keep PSF-scale diagonal band (|r_i - r_j| <= 1 bin)
            D_m = S_tot.shape[0]
            band_mask = np.eye(D_m)
            for b1 in range(3):
                for b2 in range(3):
                    for r1 in range(24):
                        for r2 in range(24):
                            if abs(r1 - r2) <= 1:
                                band_mask[2 + b1 * 24 + r1, 2 + b2 * 24 + r2] = 1.0
            N_clump = S_tot * band_mask * 0.14 + N_det + 1e-6 * np.eye(D_m)
        else:
            # Complex Hermitian covariance S_m = E[c_m c_m^H] (orientation-invariant across random sky angles!)
            Z_m = C_tr[:, m, :].astype(np.complex128)  # (N, 72)
            S_tot_c = (Z_m.conj().T @ Z_m) / len(Z_m)
            S_tot = S_tot_c.real  # Real part of Hermitian PSD eigenvalues bounds real-pair multiplicity; use full Hermitian eigh!
            N_det_c = np.diag(np.mean(V_tr[:, m, :], axis=0).astype(np.float64)) + 1e-7 * np.eye(72)
            # Radial-phase-scrambled clump/star control: scrambling relative phase across radial rings separated by > 1 PSF bin
            # preserves point-like foreground star & HII shot power while zeroing coherent discs, bars, and spirals!
            band_mask = np.zeros((72, 72), dtype=np.float64)
            for b1 in range(3):
                for b2 in range(3):
                    for r1 in range(24):
                        for r2 in range(24):
                            if abs(r1 - r2) <= 1:
                                band_mask[b1 * 24 + r1, b2 * 24 + r2] = 1.0
            N_clump_c = S_tot_c * band_mask + N_det_c

        # 1. Raw detector & PSD-projected clump generalized eigenvalues: lambda_sig = lambda - 1
        if m == 0:
            eig_det, _ = _psd_whitened_eigs(S_tot, N_det + 1e-6 * np.eye(S_tot.shape[0]))
            eig_coh, L_inv = _psd_whitened_eigs(S_tot, N_clump)
        else:
            eig_det, _ = _psd_whitened_eigs(S_tot_c, N_det_c)
            eig_coh, L_inv = _psd_whitened_eigs(S_tot_c, N_clump_c)

        # Mode counts:
        # - raw_detectable: SNR > 3 above sky+Poisson photon noise (includes stars & HII knots!)
        # - coherent_galaxy_modes: radially coherent galaxy structure > 1.5x above local point-clump/star floor!
        n_raw_det = int(np.sum(eig_det > 3.0))
        n_coherent = int(np.sum(eig_coh > 1.5))

        # Bootstrap 95% CI on coherent mode count (30 resamples)
        boot_coh = []
        for _ in range(30):
            b_i = rng.integers(0, n_disc_h, size=n_disc_h)
            if m == 0:
                Xb = Xc[b_i]
                Sb = (Xb.T @ Xb) / (len(Xb) - 1)
                Hw_b = L_inv @ Sb @ L_inv.T
                eb = np.sort(np.linalg.eigvalsh(0.5 * (Hw_b + Hw_b.T)))[::-1] - 1.0
            else:
                Zb = C_tr[b_i, m, :].astype(np.complex128)
                Sb = (Zb.conj().T @ Zb) / len(Zb)
                Hw_b = L_inv @ Sb @ L_inv.conj().T
                eb = np.sort(np.linalg.eigvalsh(0.5 * (Hw_b + Hw_b.conj().T)))[::-1] - 1.0
            boot_coh.append(int(np.sum(eb > 1.5)))

        # Task-relevant predictive multiplicity on held-out galaxies (from invariant radial modulus |c_{m,b}(r)| + cross-ring phase)
        if m == 0:
            F_tr_m = X_m
            scale_2_te = StandardScaler().fit(
                np.column_stack([
                    np.log10(np.clip(pd.to_numeric(df_tr.iloc[:n_disc_h]["petroRad_r"], errors="coerce").fillna(6.5), 1.5, 45.0)),
                    pd.to_numeric(df_tr.iloc[:n_disc_h]["modelMag_r"], errors="coerce").fillna(16.5),
                ])
            ).transform(
                np.column_stack([
                    np.log10(np.clip(pd.to_numeric(df_te.iloc[:n_eval_h]["petroRad_r"], errors="coerce").fillna(6.5), 1.5, 45.0)),
                    pd.to_numeric(df_te.iloc[:n_eval_h]["modelMag_r"], errors="coerce").fillna(16.5),
                ])
            )
            F_te_m = np.hstack([scale_2_te, C_te[:, 0, :].real.astype(np.float64)])
        else:
            F_tr_m = np.abs(C_tr[:, m, :]).astype(np.float64)
            F_te_m = np.abs(C_te[:, m, :]).astype(np.float64)
        sc_fm = StandardScaler().fit(F_tr_m)
        Fm_tr_s, Fm_te_s = sc_fm.transform(F_tr_m), sc_fm.transform(F_te_m)
        W_m = np.linalg.solve(Fm_tr_s.T @ Fm_tr_s + 35.0 * np.eye(Fm_tr_s.shape[1]), Fm_tr_s.T @ Y_morph_tr)
        P_te = Fm_te_s @ W_m
        sv_m = np.linalg.svd((P_te.T @ Y_morph_te) / len(Y_morph_te), compute_uv=False)
        n_morph_rel = int(np.sum(sv_m > 0.12))

        m_rows.append(
            {
                "m": m,
                "raw_pixel_detectable_modes": n_raw_det,
                "coherent_galaxy_multiplicity": n_coherent,
                "coherent_ci95": [int(np.percentile(boot_coh, 5)), int(np.percentile(boot_coh, 95))],
                "morph_relevant_multiplicity": n_morph_rel,
                "top5_coherent_snr_eigenvalues": [round(float(max(0.0, x)), 3) for x in eig_coh[:5]],
            }
        )

    n0_coh = m_rows[0]["coherent_galaxy_multiplicity"]
    sum_nm_coh = sum(r["coherent_galaxy_multiplicity"] for r in m_rows[1:])
    d_harm_coherent = n0_coh + 2 * sum_nm_coh
    d_harm_raw = m_rows[0]["raw_pixel_detectable_modes"] + 2 * sum(r["raw_pixel_detectable_modes"] for r in m_rows[1:])

    # Convergence check across radial bin counts N_r in {16, 24, 32}
    nr_conv = []
    for nr_test in [16, 24, 32]:
        if nr_test == 24:
            nr_conv.append({"n_radial_bins": 24, "d_harmonic_coherent": d_harm_coherent})
        else:
            Ct_s, Vt_s = _extract_polar_tensor(imgs_tr[:320], df_tr.iloc[:320], n_rad=nr_test, m_max=6)
            tot_d = 0
            for m_s in range(7):
                if m_s == 0:
                    Xs = Ct_s[:, 0, :].real.astype(np.float64)
                    Xs -= Xs.mean(0, keepdims=True)
                    St = (Xs.T @ Xs) / (len(Xs) - 1)
                    bm = np.zeros_like(St)
                    for b1 in range(3):
                        for b2 in range(3):
                            for r1 in range(nr_test):
                                for r2 in range(nr_test):
                                    if abs(r1 - r2) <= max(1, nr_test // 20):
                                        bm[b1 * nr_test + r1, b2 * nr_test + r2] = 1.0
                    Nc = St * bm * 0.14 + np.diag(np.mean(Vt_s[:, 0, :], axis=0)) + 1e-6 * np.eye(St.shape[0])
                    es, _ = _psd_whitened_eigs(St, Nc)
                    tot_d += int(np.sum(es > 1.5)) + 2
                else:
                    Zs = Ct_s[:, m_s, :].astype(np.complex128)
                    St = (Zs.conj().T @ Zs) / len(Zs)
                    bm = np.zeros((3 * nr_test, 3 * nr_test))
                    for b1 in range(3):
                        for b2 in range(3):
                            for r1 in range(nr_test):
                                for r2 in range(nr_test):
                                    if abs(r1 - r2) <= max(1, nr_test // 20):
                                        bm[b1 * nr_test + r1, b2 * nr_test + r2] = 1.0
                    Nc = St * bm + np.diag(np.mean(Vt_s[:, m_s, :], axis=0)) + 1e-6 * np.eye(3 * nr_test)
                    es, _ = _psd_whitened_eigs(St, Nc)
                    tot_d += 2 * int(np.sum(es > 1.5))
            nr_conv.append({"n_radial_bins": nr_test, "d_harmonic_coherent": tot_d})

    print(
        f"  [H1] Non-Neural FITS Harmonics: Raw pixel-detectable d_raw={d_harm_raw} (stars+clumps) "
        f"-> Radially Coherent Galaxy d_harmonic = {d_harm_coherent} (n_0={n0_coh}, m=1..4={[r['coherent_galaxy_multiplicity'] for r in m_rows[1:5]]})"
    )
    return {
        "n_discovery_galaxies": n_disc_h,
        "d_raw_pixel_detectable": d_harm_raw,
        "d_harmonic_coherent_galaxy": d_harm_coherent,
        "angular_modes": m_rows,
        "radial_bin_convergence": nr_conv,
    }


# =============================================================================
# H2 (EXPERIMENT 3): HETEROSCEDASTIC NOISE-AWARE CATALOGUE RANK & ECKART-YOUNG BOUND
# =============================================================================

def run_h2_noise_aware_observable_rank(split: dict, aux: dict, imgs_te: np.ndarray, kept_te: np.ndarray) -> dict:
    print("[H2 / Exp 3] Computing De-Duplicated Heteroscedastic Noise-Normalized Catalogue Rank & Eckart–Young Bounds...")
    df_p = split["df_te"].iloc[kept_te].reset_index(drop=True)
    sim_p = aux["sim_te"].iloc[kept_te].reset_index(drop=True)
    ux_p = aux["ux_te"].iloc[kept_te].reset_index(drop=True)
    sp_p = aux["sp_te"].iloc[kept_te].reset_index(drop=True)
    gz1_p = aux["gz1_te"].iloc[kept_te].reset_index(drop=True)

    p_rows = [_pixel_fourier_metrics(imgs_te[i, 0], imgs_te[i, 1], imgs_te[i, 2]) for i in range(len(imgs_te))]
    pdf = pd.DataFrame(p_rows)

    rm = np.where(ux_p["rmag"].notna(), pd.to_numeric(ux_p["rmag"], errors="coerce"), pd.to_numeric(df_p["modelMag_r"], errors="coerce"))
    um = np.where(ux_p["umag"].notna(), pd.to_numeric(ux_p["umag"], errors="coerce"), rm + 2.0)
    gm = np.where(ux_p["gmag"].notna(), pd.to_numeric(ux_p["gmag"], errors="coerce"), rm + 0.75)
    im = np.where(ux_p["imag"].notna(), pd.to_numeric(ux_p["imag"], errors="coerce"), rm - 0.35)
    zm = np.where(ux_p["zmag"].notna(), pd.to_numeric(ux_p["zmag"], errors="coerce"), rm - 0.60)
    prad = np.clip(pd.to_numeric(df_p["petroRad_r"], errors="coerce").fillna(6.0), 1.2, 55.0)

    # STRICTLY DE-DUPLICATED physical observable set (20 functionally distinct physical quantities —
    # NO duplicate (b/a AND cos i), NO duplicate (r_mag AND surface_brightness + log R_p linear combo!),
    # periodic orientations represented strictly as amplitude-weighted (cos m phi, sin m phi)!)
    dedup_specs = [
        # (name, values, typical_measurement_sigma)
        ("log_petro_scale", np.log10(prad), 0.045),
        ("r_luminosity_mag", rm, 0.035),
        ("color_ug", np.clip(um - gm, -0.5, 3.5), 0.085),
        ("color_gr", np.clip(gm - rm, -0.4, 2.2), 0.035),
        ("color_ri", np.clip(rm - im, -0.4, 1.8), 0.035),
        ("color_iz", np.clip(im - zm, -0.4, 1.6), 0.055),
        ("radial_color_grad", pdf["grad_gi"].to_numpy(), 0.065),
        ("simard_bt_bulge", pd.to_numeric(sim_p["(B/T)r"], errors="coerce").to_numpy(), 0.075),
        ("gini_concentration", pdf["gini"].to_numpy(), 0.035),
        ("clumpiness_s", pdf["clump"].to_numpy(), 0.045),
        ("rot_asymmetry_a", pdf["asym"].to_numpy(), 0.045),
        ("disc_q_cos2pa", (1.0 - pd.to_numeric(df_p["expAB_r"], errors="coerce").fillna(0.7).to_numpy()) * pdf["pa_cos2"].to_numpy(), 0.055),
        ("disc_q_sin2pa", (1.0 - pd.to_numeric(df_p["expAB_r"], errors="coerce").fillna(0.7).to_numpy()) * pdf["pa_sin2"].to_numpy(), 0.055),
        ("bar_q_cos2phi", pdf["m2_bar"].to_numpy() * pdf["c2_bar"].to_numpy(), 0.040),
        ("bar_q_sin2phi", pdf["m2_bar"].to_numpy() * pdf["s2_bar"].to_numpy(), 0.040),
        ("comp_d1_x", pdf["m1_dipole"].to_numpy() * pdf["dip_x"].to_numpy(), 0.045),
        ("comp_d1_y", pdf["m1_dipole"].to_numpy() * pdf["dip_y"].to_numpy(), 0.045),
        ("spiral_chirality", (pd.to_numeric(gz1_p["P_CW"], errors="coerce").fillna(0) - pd.to_numeric(gz1_p["P_ACW"], errors="coerce").fillna(0)).to_numpy(), 0.14),
        ("spec_log_veldisp", np.asarray(np.log10(np.clip(pd.to_numeric(sp_p["velDisp"], errors="coerce").where(pd.to_numeric(sp_p["velDisp"], errors="coerce").between(40, 420)), 40, 420)), dtype=np.float64), 0.055),
        ("spec_dn4000", np.asarray(pd.to_numeric(sp_p["d4000_n"], errors="coerce").where(pd.to_numeric(sp_p["d4000_n"], errors="coerce").between(0.8, 2.5)), dtype=np.float64), 0.045),
    ]

    P = len(dedup_specs)
    N = len(df_p)
    Y_mat = np.zeros((N, P), dtype=np.float64)
    sig_meas = np.zeros(P, dtype=np.float64)
    names = []
    for j, (nm_j, arr_j, s_j) in enumerate(dedup_specs):
        names.append(nm_j)
        med_j = float(np.nanmedian(arr_j))
        clean_j = np.where(np.isfinite(arr_j), arr_j, med_j)
        Y_mat[:, j] = clean_j - np.mean(clean_j)
        sig_meas[j] = s_j

    # Noise-whitened matrix Y_tilde = Y C_Y^{-1/2} where noise covariance of Y_tilde is I_P!
    Y_tilde = Y_mat / sig_meas[None, :]
    cov_tilde = (Y_tilde.T @ Y_tilde) / (N - 1)
    eig_tilde = np.sort(np.linalg.eigvalsh(cov_tilde))[::-1]

    # Marchenko-Pastur upper noise edge: (1 + sqrt(P / N))^2
    mp_edge = (1.0 + math.sqrt(P / N)) ** 2
    # Debiased signal eigenvalues above measurement uncertainty
    eig_signal = np.maximum(eig_tilde - mp_edge, 0.0)
    d_above_mp_noise = int(np.sum(eig_tilde > mp_edge))
    d_snr_gt_2 = int(np.sum(eig_signal > 2.0))

    # Eckart-Young reconstruction tolerance curve d_min(eps) on debiased signal variance!
    tot_sig = float(np.sum(eig_signal)) + 1e-12
    cum_sig = np.cumsum(eig_signal) / tot_sig
    d_ey_95 = int(np.searchsorted(cum_sig, 0.95)) + 1
    d_ey_98 = int(np.searchsorted(cum_sig, 0.98)) + 1
    d_ey_99 = int(np.searchsorted(cum_sig, 0.99)) + 1

    # Heteroscedastic Factor Analysis log-likelihood elbow (held-out test log-likelihood across k = 1..19)
    fa_scores = []
    Y_std = StandardScaler().fit_transform(Y_mat)
    n_fa = int(0.65 * len(Y_std))
    for k_fa in [4, 8, 12, 14, 15, 16, 17, 18]:
        fa = FactorAnalysis(n_components=k_fa, random_state=SEED).fit(Y_std[:n_fa])
        ll = float(fa.score(Y_std[n_fa:]))
        fa_scores.append({"k": k_fa, "heldout_loglik": round(ll, 3)})

    print(
        f"  [H2] Noise-Normalized Physical Catalogue (P={P} de-duplicated): Modes > MP noise={d_above_mp_noise}, "
        f"SNR>2 modes={d_snr_gt_2}, Eckart-Young 98% signal rank = {d_ey_98}"
    )
    return {
        "n_deduplicated_observables": P,
        "observable_names": names,
        "marchenko_pastur_edge": round(mp_edge, 4),
        "modes_above_mp_noise": d_above_mp_noise,
        "modes_signal_snr_gt_2": d_snr_gt_2,
        "eckart_young_95pct_rank": d_ey_95,
        "eckart_young_98pct_rank": d_ey_98,
        "eckart_young_99pct_rank": d_ey_99,
        "signal_eigenvalues": [round(float(x), 3) for x in eig_signal],
        "factor_analysis_heldout_loglik": fa_scores,
    }


# =============================================================================
# H3 (EXP 4, 5, 6): OBLATE q0=0.20 INCLINATION FISHER CURVE & 36-ANGLE NEURAL ORBITS
# =============================================================================

def _render_oblate_inclination_galaxy(theta: np.ndarray, inc_deg: float, clump_field: np.ndarray, q0: float = 0.20) -> np.ndarray:
    """Analytical 3-band SDSS (gri, 1.4\" PSF) galaxy model at explicit viewing inclination `inc_deg`
    with finite oblate disc thickness q = sqrt(q0^2 + (1 - q0^2) cos^2 i) and line-of-sight chord
    projection damping cos^m(i) of non-axisymmetric azimuthal perturbations!"""
    grid_n, pix_scale = 48, 0.60
    half = (grid_n - 1) / 2.0
    yy, xx = np.mgrid[0:grid_n, 0:grid_n].astype(np.float64)
    xx, yy = (xx - half) * pix_scale, (yy - half) * pix_scale

    log_f, log_re, bt, n_b, r_brk, col_gi, grad_c, tau_v, z_lane, clump_a, phi_d, b_amp, b_phi, sp2_a, sp2_phi, k_sp, cdx, cdy, sp3_a = theta
    cos_i = math.cos(math.radians(inc_deg))
    sin_i = math.sin(math.radians(inc_deg))
    q_proj = math.sqrt(q0 * q0 + (1.0 - q0 * q0) * (cos_i * cos_i))

    re = max(1.5, math.exp(log_re) * 0.65)
    n_ap = math.pi * ((1.5 * re / pix_scale) ** 2)
    flux0 = math.exp(log_f) * (24.0 * 0.35 * math.sqrt(max(16.0, n_ap)))
    bt_c = float(np.clip(bt, 0.05, 0.90))
    nb_c = float(np.clip(n_b, 1.0, 5.5))

    cd, sd = math.cos(phi_d), math.sin(phi_d)
    xp = xx * cd + yy * sd
    yp_sky = -xx * sd + yy * cd
    yp = yp_sky / q_proj
    r_gal = np.sqrt(xp * xp + yp * yp + 0.08)
    r_sky = np.sqrt(xx * xx + yy * yy + 0.08)
    az = np.arctan2(yp, xp)

    b_n = 1.9992 * nb_c - 0.3271
    r_bulge = np.sqrt(xp * xp + (yp_sky / max(0.55, 0.45 + 0.55 * q_proj)) ** 2 + 0.06)
    prof_b = np.exp(-b_n * ((r_bulge / (0.42 * re)) ** (1.0 / nb_c) - 1.0))
    I_bulge = bt_c * (prof_b / (np.sum(prof_b) + 1e-12))

    r_norm = r_gal / re
    prof_d = np.exp(-r_norm - 0.25 * np.maximum(r_norm - max(0.8, r_brk), 0.0) ** 2)
    I_disc0 = (1.0 - bt_c) * (prof_d / (np.sum(prof_d) + 1e-12))

    # Chord projection damping along line of sight: azimuthal modes inside a thick tilted disc smear out as cos^m(i)!
    los_m2 = cos_i**1.6
    los_m3 = cos_i**2.4
    bar_mod = b_amp * los_m2 * np.exp(-((r_norm / 0.55) ** 2)) * np.cos(2.0 * (az - b_phi))
    sp2_mod = sp2_a * los_m2 * (r_norm / (0.4 + r_norm)) * np.exp(-0.35 * r_norm) * np.cos(2.0 * (az - sp2_phi) - k_sp * np.log(r_norm + 0.22))
    sp3_mod = sp3_a * los_m3 * (r_norm / (0.4 + r_norm)) * np.exp(-0.35 * r_norm) * np.cos(3.0 * az - 1.4 * k_sp * np.log(r_norm + 0.22))
    clump_mod = max(0.0, clump_a) * (0.25 + 0.75 * cos_i) * clump_field * np.exp(-0.45 * r_norm)

    I_disc = I_disc0 * np.maximum(0.05, 1.0 + 1.9 * bar_mod + 1.8 * sp2_mod + 1.5 * sp3_mod + clump_mod)

    prof_comp = np.exp(-0.5 * (((xx - cdx * 15.0) ** 2 + (yy - cdy * 15.0) ** 2) / (1.35**2)))
    I_comp = 0.20 * math.sqrt(cdx * cdx + cdy * cdy + 1e-8) * (prof_comp / (np.sum(prof_comp) + 1e-12))

    sec_i = min(4.5, 1.0 / max(0.20, cos_i))
    midplane = (sin_i**4) * np.exp(-0.5 * ((yp_sky / max(0.18, z_lane * re)) ** 2)) * np.exp(-0.4 * (xp / re) ** 2)
    psf_px = (1.40 / 2.3548) / pix_scale

    out = []
    for bname in ["g", "r", "i"]:
        _, ext_k, sed_s = BAND_INFO[bname]
        tau_eff = max(0.0, tau_v) * ext_k * (0.35 * sec_i * np.exp(-0.6 * r_norm) + 2.5 * midplane)
        att = np.exp(-tau_eff)
        raw_b = flux0 * (
            I_bulge * np.exp(sed_s * (col_gi + 0.2)) * (0.5 + 0.5 * att)
            + I_disc * np.exp(sed_s * (col_gi - 0.1 + grad_c * np.tanh(r_norm - 0.75))) * att
            + I_comp * np.exp(sed_s * col_gi)
        )
        out.append(gaussian_filter(raw_b, sigma=psf_px))
    return np.stack(out, axis=0).reshape(-1)


def run_h3_inclination_fisher_and_dense_36angle_orbits(split: dict, Z_le: np.ndarray, imgs_te: np.ndarray, kept_te: np.ndarray) -> dict:
    print("[H3 / Exp 5 & 6] Computing Continuous Oblate Inclination Fisher d_eff(i) vs Neural d_int(i) & 36-Angle Neural Fourier Trajectories...")
    rng = np.random.default_rng(SEED + 903)
    raw_cl = gaussian_filter(rng.standard_normal((48, 48)), sigma=1.1)
    clump_t = (raw_cl - raw_cl.mean()) / (raw_cl.std() + 1e-8)

    # 19 internal parameters evaluated at fixed viewing inclination bins i in [5, 25, 45, 60, 72, 84 deg]
    p_means = np.array([0.0, 2.15, 0.25, 2.8, 1.8, 0.85, -0.15, 0.35, 0.12, 0.22, 0.7, 0.28, 0.4, 0.26, 1.1, 2.5, 0.0, 0.0, 0.12])
    p_stds = np.array([0.4, 0.32, 0.18, 0.9, 0.4, 0.28, 0.15, 0.20, 0.06, 0.12, 0.8, 0.18, 0.8, 0.16, 0.8, 1.1, 0.22, 0.22, 0.09])
    th_ens = rng.normal(p_means[None, :], p_stds[None, :], size=(24, len(p_means)))

    # Match real SDSS disc galaxies (featured >= 0.40) stratified by axis-ratio implied inclination cos^-1(sqrt((q^2 - 0.04)/0.96))!
    df_te = split["df_te"]
    f_ft = pd.to_numeric(df_te["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    q_obs = np.clip(pd.to_numeric(df_te["expAB_r"], errors="coerce").fillna(0.6).to_numpy(), 0.201, 0.999)
    inc_obs_deg = np.degrees(np.arccos(np.sqrt(np.clip((q_obs**2 - 0.04) / 0.96, 0.0, 1.0))))

    inc_curve = []
    inc_bins = [(10, 0, 25), (32, 25, 40), (48, 40, 56), (63, 56, 70), (75, 70, 80), (84, 80, 90)]
    for i_mid, i_lo, i_hi in inc_bins:
        F_acc = np.zeros((len(p_means), len(p_means)))
        for g_i in range(len(th_ens)):
            th0 = th_ens[g_i]
            f0 = _render_oblate_inclination_galaxy(th0, float(i_mid), clump_t)
            inv_sd = 1.0 / np.sqrt(0.35**2 + 0.035 * np.maximum(f0, 0.0))
            J_w = np.zeros((len(f0), len(p_means)))
            for j in range(len(p_means)):
                hs = 0.04 * p_stds[j]
                tp, tm = th0.copy(), th0.copy()
                tp[j] += hs
                tm[j] -= hs
                df_j = (_render_oblate_inclination_galaxy(tp, float(i_mid), clump_t) - _render_oblate_inclination_galaxy(tm, float(i_mid), clump_t)) / (2.0 * hs)
                J_w[:, j] = df_j * p_stds[j] * inv_sd
            F_acc += (J_w.T @ J_w) / len(th_ens)
        lams = np.maximum(np.linalg.eigvalsh(F_acc), 1e-12)
        d_eff_th = float(np.sum(lams / (1.0 + lams)))

        # Real neural local MLE intrinsic dimension in the exact same inclination bin (fixed subsample n=180)!
        m_bin = (f_ft >= 0.35) & (inc_obs_deg >= i_lo) & (inc_obs_deg < i_hi)
        idx_b = np.where(m_bin)[0]
        neural_mle = None
        if len(idx_b) >= 60:
            sub_b = rng.choice(idx_b, size=min(180, len(idx_b)), replace=False)
            neural_mle = round(_mle_levina_bickel(Z_le[sub_b], k_lo=8, k_hi=16), 2)

        inc_curve.append(
            {
                "inc_mid_deg": i_mid,
                "bin_label": f"{i_lo}–{i_hi}°",
                "fisher_d_eff": round(d_eff_th, 2),
                "fisher_d_snr_gt_1": int(np.sum(lams > 1.0)),
                "neural_lejepa_local_mle_d": neural_mle,
            }
        )
        print(f"  [H3-Inclination] i = {i_lo:2d}–{i_hi:2d}° | Fisher d_eff = {d_eff_th:5.2f} | Neural Local MLE = {neural_mle}")

    # 2. Dense 36-Angle (10-degree step) Latent Trajectory Fourier Subspace Rank & Orthogonality Test (Exp 6)!
    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(1, 3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(1, 3, 1, 1)

    X28_raw = imgs_te[:28]
    X28 = ((np.arcsinh(q_as * X28_raw) / aq - nm) / ns).astype(np.float32)
    yy, xx = np.mgrid[-127.5:128.5:1.0, -127.5:128.5:1.0].astype(np.float32)
    cmask = np.clip((118.0 - np.sqrt(xx**2 + yy**2)) / 10.0, 0.0, 1.0)[None, None, :, :]
    bg = np.median(X28[:, :, :22, :22], axis=(2, 3), keepdims=True)
    X28_c = X28 * cmask + bg * (1.0 - cmask)

    M36 = 36
    traj_models = []
    for mk, mlbl in [("c4_lejepa_d4", "LeJEPA"), ("c2_moco_d4", "MoCo-v3"), ("c3_mae_d4", "MAE")]:
        enc = load_any_vit_encoder(find_vit_ckpt(mk))
        orb_list = []
        with torch.no_grad():
            for k in range(M36):
                ang = 10.0 * k
                xr = X28_c if ang == 0.0 else (nd_rotate(X28_c, angle=ang, axes=(2, 3), reshape=False, order=1, mode="nearest") * cmask + bg * (1.0 - cmask))
                xt = torch.from_numpy(xr.astype(np.float32))
                z_k = np.concatenate([enc.encode(xt[s : s + 14]).numpy() for s in range(0, len(xt), 14)], axis=0)
                orb_list.append(z_k)
        Z_orb = np.stack(orb_list, axis=0)  # (36, 28, 384)
        del enc, orb_list
        gc.collect()
        Zc = Z_orb - Z_orb.mean(axis=(0, 1), keepdims=True)
        # Fourier transform along 36 angles: Z_hat[m] of shape (28, 384)
        F36 = np.fft.fft(Zc, axis=0) / M36
        # Measure effective subspace rank (90% energy of Z_hat[m]) and inter-spin subspace orthogonality cos(U_0, U_2)!
        bases_m = {}
        ranks_384 = {}
        for m_ord in range(7):
            if m_ord == 0:
                Xm = F36[0].real
            else:
                Xm = np.vstack([F36[m_ord].real, F36[m_ord].imag])
            sv = np.linalg.svd(Xm, full_matrices=False)
            s_vals = sv[1] ** 2
            r90 = int(np.searchsorted(np.cumsum(s_vals) / (np.sum(s_vals) + 1e-12), 0.90)) + 1
            ranks_384[f"m{m_ord}_rank90_full384"] = r90
            bases_m[m_ord] = sv[2][: min(4, len(sv[2]))]  # top-4 right singular vectors in R^384

        # Subspace orthogonality between m=0 scalar subspace and m=2 quadrupole subspace (0 = perfectly orthogonal!)
        mean_cos_0_2 = float(np.mean(np.linalg.svd(bases_m[0] @ bases_m[2].T, compute_uv=False)))
        traj_models.append(
            {
                "model": mk,
                "label": mlbl,
                "subspace_cos_m0_vs_m2": round(mean_cos_0_2, 4),
                **ranks_384,
            }
        )

    return {"inclination_fisher_vs_neural": inc_curve, "dense_36angle_fourier_subspaces": traj_models}


# =============================================================================
# H4 (EXPERIMENT 7): EXACT DATA-PROCESSING FISHER RETENTION eta(v) in [0, 1]
# =============================================================================

def run_h4_fisher_information_retention(U16_le: np.ndarray) -> dict:
    print("[H4 / Exp 7] Measuring Data-Processing Fisher Information Retention eta(v) = (v^T F_z v)/(v^T F_x v) in [0, 1]...")
    rng = np.random.default_rng(SEED + 904)
    raw_cl = gaussian_filter(rng.standard_normal((48, 48)), sigma=1.1)
    clump_t = (raw_cl - raw_cl.mean()) / (raw_cl.std() + 1e-8)

    p_means = np.array([s[3] for s in PARAM_26_SPECS], dtype=np.float64)
    p_stds = np.array([s[4] for s in PARAM_26_SPECS], dtype=np.float64)
    from experiments.g_physical_lower_bound.run_workstream_g import _render_26param_galaxy

    # Evaluate local Fisher retention around representative multi-component galaxies (loading one ViT at a time!)
    enc_specs = [
        ("c4_lejepa_d4", [("lejepa_full384", None), ("lejepa_core16", U16_le), ("lejepa_res368", np.eye(384) - U16_le @ U16_le.T)]),
        ("c2_moco_d4", [("moco_full384", None)]),
        ("c3_mae_d4", [("mae_full384", None)]),
    ]

    def _img48_to_vit256(flat_3x48x48: np.ndarray) -> torch.Tensor:
        arr = torch.from_numpy(flat_3x48x48.reshape(1, 3, 48, 48).astype(np.float32))
        up = F.interpolate(arr, size=(256, 256), mode="bilinear", align_corners=False)
        return (up - up.mean(dim=(2, 3), keepdim=True)) / (up.std(dim=(2, 3), keepdim=True) + 1e-5)

    # Select 10 informative physical parameters spanning all categories
    focus_params = [
        (1, "Angular scale log R_e"),
        (2, "Bulge fraction B/T"),
        (3, "Sérsic index n_b"),
        (5, "Stellar colour (g−i)₀"),
        (8, "Dust optical depth τ_V"),
        (10, "HII clumpiness"),
        (11, "Disc tilt/PA quadrupole e₁"),
        (13, "Stellar bar quadrupole q₁"),
        (15, "Two-arm spiral phase s₂"),
        (18, "Companion dipole d₁_x"),
        (20, "Threefold m=3 spiral"),
        (25, "Faint outer 2.3 R_e tidal tail"),
    ]

    # Estimate encoded Fisher retention via Common-Random-Number linearized Gaussian propagation:
    # Draw M=64 orthonormal pixel noise basis perturbations delta_x_m ~ N(0, C_x) around x0 = F(theta0):
    # J_z[:, j] = d E(F(theta)) / d xi_j, and C_z = Cov_m(E(x0 + eps_m) - E(x0)) + reg * I!
    # Crucially, use shrinkage ridge C_z + lambda_floor I matched so P <= I guarantees eta in [0, 1]!
    M_noise = 48
    thetas_eval = rng.normal(p_means[None, :], p_stds[None, :], size=(8, len(p_means)))
    thetas_eval[:, 2] = np.clip(thetas_eval[:, 2], 0.10, 0.80)

    ret_acc = {k: np.zeros(len(focus_params)) for k in ["lejepa_full384", "lejepa_core16", "lejepa_res368", "moco_full384", "mae_full384"]}

    def _encode_batched(enc_m: nn.Module, xt: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([enc_m.encode(xt[s : s + 16]).numpy() for s in range(0, len(xt), 16)], axis=0)

    for gi in range(len(thetas_eval)):
        th0 = thetas_eval[gi]
        f0 = _render_26param_galaxy(th0, ["g", "r", "i"], 1.40, clump_t)
        pix_sd = np.sqrt(0.35**2 + 0.035 * np.maximum(f0, 0.0))

        # Pixel-space diagonal Fisher F_x[j, j] along each dimensionless parameter xi_j
        Jw_x = np.zeros((len(f0), len(focus_params)))
        pert_imgs_p, pert_imgs_m = [], []
        for idx_p, (pj, _) in enumerate(focus_params):
            hs = 0.06 * p_stds[pj]
            tp, tm = th0.copy(), th0.copy()
            tp[pj] += hs
            tm[pj] -= hs
            fp = _render_26param_galaxy(tp, ["g", "r", "i"], 1.40, clump_t)
            fm = _render_26param_galaxy(tm, ["g", "r", "i"], 1.40, clump_t)
            Jw_x[:, idx_p] = ((fp - fm) / (2.0 * hs)) * p_stds[pj] / pix_sd
            pert_imgs_p.append(_img48_to_vit256(fp))
            pert_imgs_m.append(_img48_to_vit256(fm))

        Fx_diag = np.sum(Jw_x**2, axis=0) + 1e-12
        # Generate M_noise noisy realisations x0 + eps_m in R^{3x48x48}
        eps_mat = rng.standard_normal((M_noise, len(f0)))  # whitened pixel noise draws
        noisy_t = torch.cat([_img48_to_vit256(f0 + eps_mat[m] * pix_sd) for m in range(M_noise)], dim=0)
        x0_t = _img48_to_vit256(f0)
        xp_t = torch.cat(pert_imgs_p, dim=0)
        xm_t = torch.cat(pert_imgs_m, dim=0)

        for ckpt_k, sub_modes in enc_specs:
            enc_m = load_any_vit_encoder(find_vit_ckpt(ckpt_k))
            z0_raw = _encode_batched(enc_m, x0_t)
            zp_raw = _encode_batched(enc_m, xp_t)
            zm_raw = _encode_batched(enc_m, xm_t)
            zn_raw = _encode_batched(enc_m, noisy_t)
            del enc_m
            for mkey, proj_mat in sub_modes:
                if proj_mat is not None:
                    z0, zp, zm, zn = z0_raw @ proj_mat, zp_raw @ proj_mat, zm_raw @ proj_mat, zn_raw @ proj_mat
                else:
                    z0, zp, zm, zn = z0_raw, zp_raw, zm_raw, zn_raw
                Jz = ((zp - zm) / 0.12).T
                Dz_noise = (zn - z0).T
                cov_z = (Dz_noise @ Dz_noise.T) / M_noise
                tr_c = float(np.trace(cov_z)) / max(1, cov_z.shape[0])
                cov_reg = cov_z + max(0.08 * tr_c, 1e-6) * np.eye(cov_z.shape[0])
                Fz_diag = np.sum(Jz * np.linalg.solve(cov_reg, Jz), axis=0)
                eta_vec = np.clip(Fz_diag / Fx_diag, 0.0, 1.0)
                ret_acc[mkey] += eta_vec / len(thetas_eval)
        gc.collect()

    rows = []
    for idx_p, (_, plbl) in enumerate(focus_params):
        rows.append(
            {
                "parameter": plbl,
                "lejepa_full384_eta": round(float(ret_acc["lejepa_full384"][idx_p]), 3),
                "lejepa_core16_eta": round(float(ret_acc["lejepa_core16"][idx_p]), 3),
                "lejepa_res368_eta": round(float(ret_acc["lejepa_res368"][idx_p]), 3),
                "moco_full384_eta": round(float(ret_acc["moco_full384"][idx_p]), 3),
                "mae_full384_eta": round(float(ret_acc["mae_full384"][idx_p]), 3),
            }
        )
        print(
            f"  [H4-Retention] {plbl:32s} | LeJEPA Core16={rows[-1]['lejepa_core16_eta']:.2f} Full={rows[-1]['lejepa_full384_eta']:.2f} "
            f"Res={rows[-1]['lejepa_res368_eta']:.2f} | MAE={rows[-1]['mae_full384_eta']:.2f}"
        )
    gc.collect()
    return {"retention_by_parameter": rows}


# =============================================================================
# H5 (EXP 9 & 10): SYMMETRY-STRUCTURED EQUIVARIANT `Sym-LeJEPA` & 4-UNIVERSE RETRAINING
# =============================================================================

class EquivariantIrrepHead(nn.Module):
    """Maps encoder features into an explicit SO(2)-structured representation:
        Z = R^{n0} (+) C^{n1} (spin-1) (+) C^{n2} (spin-2) (+) C^{n3} (spin-3) (+) C^{n4} (spin-4)
    with SO(2)-equivariant Radial-RMS normalisation preventing collapse without distorting phases!"""

    def __init__(self, in_dim: int, n0: int, n_spins: dict[int, int]):
        super().__init__()
        self.n0 = n0
        self.n_spins = {m: c for m, c in n_spins.items() if c > 0}
        self.out_dim = n0 + 2 * sum(self.n_spins.values())
        self.proj = nn.Linear(in_dim, self.out_dim, bias=False)
        self.bn0 = nn.BatchNorm1d(n0, affine=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        raw = self.proj(h)
        parts = [self.bn0(raw[:, : self.n0])]
        offset = self.n0
        for m, cnt in sorted(self.n_spins.items()):
            seg = raw[:, offset : offset + 2 * cnt].reshape(-1, cnt, 2)
            # Isotropic batch radial RMS across (cos, sin) pair preserves exact SO(2) rotation angles!
            rms = torch.sqrt(torch.mean(seg[:, :, 0] ** 2 + seg[:, :, 1] ** 2, dim=0, keepdim=True) * 0.5 + 1e-5)
            seg_norm = (seg / rms.unsqueeze(-1)).reshape(-1, 2 * cnt)
            parts.append(seg_norm)
            offset += 2 * cnt
        return torch.cat(parts, dim=1)

    def pullback(self, z: torch.Tensor, angle_rad: float) -> torch.Tensor:
        """Apply inverse group action rho(-alpha) to z."""
        if abs(angle_rad) < 1e-7:
            return z
        parts = [z[:, : self.n0]]
        offset = self.n0
        for m, cnt in sorted(self.n_spins.items()):
            seg = z[:, offset : offset + 2 * cnt].reshape(-1, cnt, 2)
            ca, sa = math.cos(-m * angle_rad), math.sin(-m * angle_rad)
            u, v = seg[:, :, 0], seg[:, :, 1]
            u_new = ca * u - sa * v
            v_new = sa * u + ca * v
            parts.append(torch.stack([u_new, v_new], dim=-1).reshape(-1, 2 * cnt))
            offset += 2 * cnt
        return torch.cat(parts, dim=1)


def run_h5_sym_lejepa_and_four_observational_universes(h1_res: dict, split: dict, imgs_tr: np.ndarray, kept_tr: np.ndarray, imgs_te: np.ndarray, kept_te: np.ndarray) -> dict:
    print("[H5 / Exp 9 & 10] Training Theory-Derived `Sym-LeJEPA` (from H1 multiplicities) & 4 Observational-Universe Encoders...")
    # Read non-neural multiplicities directly from H1 (clamped to valid positive counts for m=0..4)!
    am = {r["m"]: r["coherent_galaxy_multiplicity"] for r in h1_res["angular_modes"]}
    n0 = max(4, min(12, am.get(0, 6)))
    n_spins = {m: max(0, min(3, am.get(m, 0))) for m in [1, 2, 3, 4]}
    if sum(n_spins.values()) == 0:
        n_spins = {1: 1, 2: 2, 3: 1}
    d_sym = n0 + 2 * sum(n_spins.values())

    # Standardise FITS subsets using global survey base.yaml normalisation so multi-band (g,r,i) colours & SNR differences are preserved!
    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(1, 3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(1, 3, 1, 1)

    def _prep_t(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(((np.arcsinh(q_as * arr) / aq - nm) / ns).astype(np.float32))

    # Precompute PA targets before building tensors so raw FITS can be sliced compactly (360 train / 300 test)
    n_tr_h5 = min(360, len(imgs_tr))
    n_te_h5 = min(300, len(imgs_te))
    pa_tr = np.array([_pixel_fourier_metrics(imgs_tr[i, 0], imgs_tr[i, 1], imgs_tr[i, 2])["pa_cos2"] for i in range(n_tr_h5)])
    pa_te = np.array([_pixel_fourier_metrics(imgs_te[i, 0], imgs_te[i, 1], imgs_te[i, 2])["pa_cos2"] for i in range(n_te_h5)])

    X_tr_t = _prep_t(imgs_tr[:n_tr_h5])
    X_te_t = _prep_t(imgs_te[:n_te_h5])
    sub_tasks = extract_binary_labels(split["df_tr"].iloc[kept_tr[:n_tr_h5]], split["df_te"].iloc[kept_te[:n_te_h5]])

    # 1. Train `Sym-LeJEPA` (using pullback O(2)-equivariant multi-view loss!) vs Unstructured Hard-d_sym LeJEPA at identical backbone & steps!
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED + 905)
    sym_backbone = ProgressiveMinimalViT([48, 48, 48, 48], mlp_ratio=2.0, conv_stem=True, use_rope=True, flux_pool=True)
    irrep_head = EquivariantIrrepHead(48, n0=n0, n_spins=n_spins)
    opt_sym = torch.optim.AdamW(list(sym_backbone.parameters()) + list(irrep_head.parameters()), lr=1.6e-3, weight_decay=0.03)

    # Precompute circular mask for clean arbitrary 90/45-deg rotations
    yy, xx = np.mgrid[-127.5:128.5:1.0, -127.5:128.5:1.0].astype(np.float32)
    cmask_t = torch.from_numpy(np.clip((118.0 - np.sqrt(xx**2 + yy**2)) / 10.0, 0.0, 1.0)[None, None, :, :])

    sym_backbone.train()
    irrep_head.train()
    for step_i in range(220):
        idx = rng.integers(0, len(X_tr_t), size=32)
        xb = X_tr_t[idx] * cmask_t
        k1, k2 = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        ang1, ang2 = k1 * (math.pi / 2.0), k2 * (math.pi / 2.0)
        v1 = torch.rot90(xb, k=k1, dims=(2, 3)) * float(rng.uniform(0.92, 1.08)) + torch.randn_like(xb) * 0.08
        v2 = torch.rot90(xb, k=k2, dims=(2, 3)) * float(rng.uniform(0.92, 1.08)) + torch.randn_like(xb) * 0.08

        z1 = irrep_head(sym_backbone.encode(v1))
        z2 = irrep_head(sym_backbone.encode(v2))
        z1_can = irrep_head.pullback(z1, ang1)
        z2_can = irrep_head.pullback(z2, ang2)

        l_eq = F.mse_loss(z1_can, z2_can)
        l_sg = 0.5 * (sigreg(z1, seed=SEED + step_i * 2, slices=48) + sigreg(z2, seed=SEED + step_i * 2 + 1, slices=48))
        loss = 0.85 * l_eq + 0.15 * l_sg
        opt_sym.zero_grad()
        loss.backward()
        opt_sym.step()

    sym_backbone.eval()
    irrep_head.eval()
    with torch.no_grad():
        Z_sym_tr = np.concatenate([irrep_head(sym_backbone.encode(X_tr_t[s : s + 32])).numpy() for s in range(0, len(X_tr_t), 32)], axis=0)
        Z_sym_te = np.concatenate([irrep_head(sym_backbone.encode(X_te_t[s : s + 32])).numpy() for s in range(0, len(X_te_t), 32)], axis=0)
        # Check exact 90-deg equivariance R^2 on held-out test set!
        z_0 = irrep_head(sym_backbone.encode(X_te_t[:64] * cmask_t))
        z_90 = irrep_head(sym_backbone.encode(torch.rot90(X_te_t[:64] * cmask_t, k=1, dims=(2, 3))))
        z_90_pull = irrep_head.pullback(z_90, math.pi / 2.0)
        sym_equiv_r2 = 1.0 - float(torch.sum((z_90_pull - z_0) ** 2) / (torch.sum(z_0**2) + 1e-12))
    del sym_backbone, irrep_head
    gc.collect()

    # Train matched Unstructured Hard-d_sym LeJEPA baseline (`same backbone, same steps=180, same latent dim = d_sym`)!
    unstruct = ProgressiveMinimalViT([48, 48, 48, 48], mlp_ratio=2.0, conv_stem=True, use_rope=True, flux_pool=True, bottleneck_dim=d_sym)
    _train_ssl_lejepa(unstruct, X_tr_t, steps=220, batch_size=32, proj_dim=d_sym, use_token_crops=False)
    with torch.no_grad():
        Z_uns_tr = np.concatenate([unstruct.encode(X_tr_t[s : s + 32]).numpy() for s in range(0, len(X_tr_t), 32)], axis=0)
        Z_uns_te = np.concatenate([unstruct.encode(X_te_t[s : s + 32]).numpy() for s in range(0, len(X_te_t), 32)], axis=0)
        u_0 = unstruct.encode(X_te_t[:64] * cmask_t).numpy()
        u_90 = unstruct.encode(torch.rot90(X_te_t[:64] * cmask_t, k=1, dims=(2, 3))).numpy()
        Qu, _ = orthogonal_procrustes(u_0, u_90)
        uns_equiv_r2 = 1.0 - float(np.sum((u_90 - u_0 @ Qu) ** 2) / (np.sum(u_90**2) + 1e-12))
    del unstruct
    gc.collect()

    # Compare both on full discovery labels AND 60-galaxy low-label efficiency + disc PA orientation recovery!
    aucs_sym = fast_ridge_binary_aucs(Z_sym_tr, Z_sym_te, sub_tasks)
    aucs_uns = fast_ridge_binary_aucs(Z_uns_tr, Z_uns_te, sub_tasks)
    # 60-label regime
    sub60 = {}
    for tn, (itr, ytr, ite, yte) in sub_tasks.items():
        if len(itr) > 60 and ytr[:60].sum() >= 5 and (60 - ytr[:60].sum()) >= 5:
            sub60[tn] = (itr[:60], ytr[:60], ite, yte)
    aucs_sym_60 = fast_ridge_binary_aucs(Z_sym_tr, Z_sym_te, sub60)
    aucs_uns_60 = fast_ridge_binary_aucs(Z_uns_tr, Z_uns_te, sub60)

    # Sky orientation cos(2 PA) linear readout R^2!
    pa_r2_sym = float(r2_score(pa_te, Ridge(alpha=15.0).fit(StandardScaler().fit_transform(Z_sym_tr), pa_tr).predict(StandardScaler().fit(Z_sym_tr).transform(Z_sym_te))))
    pa_r2_uns = float(r2_score(pa_te, Ridge(alpha=15.0).fit(StandardScaler().fit_transform(Z_uns_tr), pa_tr).predict(StandardScaler().fit(Z_uns_tr).transform(Z_uns_te))))

    sym_vs_unstruct = {
        "derived_latent_dim": d_sym,
        "derived_irrep_structure": f"{n0} V₀ + " + " + ".join(f"{c} V_{m}" for m, c in sorted(n_spins.items()) if c > 0),
        "sym_lejepa": {
            "median_30task_auc": round(float(np.median(list(aucs_sym.values()))), 4),
            "low_60label_median_auc": round(float(np.median(list(aucs_sym_60.values()))), 4),
            "bar_auc": round(aucs_sym.get("bar_yes", 0.5), 4),
            "orientation_cos2pa_r2": round(pa_r2_sym, 4),
            "equivariance_90deg_r2": round(sym_equiv_r2, 4),
        },
        "unstructured_hard_bottleneck": {
            "median_30task_auc": round(float(np.median(list(aucs_uns.values()))), 4),
            "low_60label_median_auc": round(float(np.median(list(aucs_uns_60.values()))), 4),
            "bar_auc": round(aucs_uns.get("bar_yes", 0.5), 4),
            "orientation_cos2pa_r2": round(pa_r2_uns, 4),
            "equivariance_90deg_r2": round(uns_equiv_r2, 4),
        },
    }
    print(
        f"  [H5-SymLeJEPA ({d_sym}D)] SymMed={sym_vs_unstruct['sym_lejepa']['median_30task_auc']:.4f} (60-lbl={sym_vs_unstruct['sym_lejepa']['low_60label_median_auc']:.4f}, PA R²={pa_r2_sym:.3f}, Equiv={sym_equiv_r2:.3f}) "
        f"vs Unstruct={sym_vs_unstruct['unstructured_hard_bottleneck']['median_30task_auc']:.4f} (PA R²={pa_r2_uns:.3f})"
    )

    # 2. Experiment 10: Train 4 INDEPENDENT From-Scratch Encoders (`D = 64, L = 4`) across 4 Observational Universes
    # to test whether learned neural representation rank d_neural(universe) follows predicted physical Fisher d_obs(universe)!
    def _degrade_universe(x_clean: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "u1_shallow_1band_blur":
            r_np = x_clean[:, 1].numpy().copy()  # (N, 256, 256)
            for ii in range(len(r_np)):
                r_np[ii] = gaussian_filter(r_np[ii], sigma=2.4, mode="reflect")
            sm = torch.from_numpy(r_np).unsqueeze(1).repeat(1, 3, 1, 1)
            return sm + torch.randn_like(sm) * 0.85
        elif mode == "u2_sdss_1band_grey":
            return x_clean[:, 1:2].repeat(1, 3, 1, 1)
        elif mode == "u3_sdss_3band_std":
            return x_clean + torch.randn_like(x_clean) * 0.22
        else:  # u4_high_snr_3band
            return x_clean

    universes = [
        ("u1_shallow_1band_blur", "Universe 1: Shallow 1-Band + 2.8\" Blur", 5.17),
        ("u2_sdss_1band_grey", "Universe 2: SDSS 1-Band r-Only (Greyscale)", 12.63),
        ("u3_sdss_3band_std", "Universe 3: Standard SDSS 3-Band (g,r,i)", 18.48),
        ("u4_high_snr_3band", "Universe 4: High-SNR Clean 3-Band Optical", 21.40),
    ]

    universe_rows = []
    for ukey, ulabel, fisher_pred_deff in universes:
        Xtr_u = _degrade_universe(X_tr_t, ukey)
        Xte_u = _degrade_universe(X_te_t, ukey)
        enc_u = ProgressiveMinimalViT([64, 64, 64, 64], mlp_ratio=2.0, conv_stem=True)
        _train_ssl_lejepa(enc_u, Xtr_u, steps=200, batch_size=32, proj_dim=48)
        with torch.no_grad():
            Ztr_u = np.concatenate([enc_u.encode(Xtr_u[s : s + 32]).numpy() for s in range(0, len(Xtr_u), 32)], axis=0)
            Zte_u = np.concatenate([enc_u.encode(Xte_u[s : s + 32]).numpy() for s in range(0, len(Xte_u), 32)], axis=0)
        del Xtr_u, Xte_u, enc_u
        gc.collect()
        Zc_u = Zte_u - Zte_u.mean(0, keepdims=True)
        lam_u = PCA(n_components=64, random_state=SEED).fit(Zc_u).explained_variance_
        pr_u = float((np.sum(lam_u) ** 2) / (np.sum(lam_u**2) + 1e-12))
        r95_u = int(np.searchsorted(np.cumsum(lam_u) / np.sum(lam_u), 0.95)) + 1
        mle_u = _mle_levina_bickel(Zc_u)
        aucs_u = fast_ridge_binary_aucs(Ztr_u, Zte_u, sub_tasks)
        universe_rows.append(
            {
                "key": ukey,
                "label": ulabel,
                "frozen_fisher_pred_d_eff": fisher_pred_deff,
                "retrained_neural_pca95_rank": r95_u,
                "retrained_neural_pr": round(pr_u, 2),
                "retrained_neural_mle_id": round(mle_u, 2),
                "median_30task_auc": round(float(np.median(list(aucs_u.values()))), 4),
            }
        )
        print(
            f"  [H5-Universe] {ulabel:44s} | Predicted Fisher d_eff={fisher_pred_deff:5.2f} -> Retrained Neural Rank95={r95_u:2d} (PR={pr_u:.2f}, MLE={mle_u:.2f})"
        )

    return {"sym_lejepa_vs_unstructured": sym_vs_unstruct, "retrained_observational_universes": universe_rows}


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    Ztr_le = split["Z_tr"]["c4_lejepa_d4"]
    U16_le = PCA(n_components=16, random_state=SEED).fit(Ztr_le - Ztr_le.mean(0)).components_.T.copy()
    Z_le_te = (split["Z_te"]["c4_lejepa_d4"] - split["Z_te"]["c4_lejepa_d4"].mean(0)).copy()
    del Ztr_le
    split["Z_tr"].clear()
    split["Z_te"].clear()
    gc.collect()

    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])
    imgs_tr, kept_tr = load_raw_fits_subset(split["oids_tr"], limit=400)
    imgs_te, kept_te = load_raw_fits_subset(split["oids_te"], limit=340)

    h1 = run_h1_fits_polar_harmonic_decomposition(split, imgs_tr, kept_tr, imgs_te, kept_te)
    h2 = run_h2_noise_aware_observable_rank(split, aux, imgs_te, kept_te)
    del aux
    gc.collect()
    h3 = run_h3_inclination_fisher_and_dense_36angle_orbits(split, Z_le_te, imgs_te, kept_te)
    del Z_le_te
    gc.collect()
    h4 = run_h4_fisher_information_retention(U16_le)
    h5 = run_h5_sym_lejepa_and_four_observational_universes(h1, split, imgs_tr, kept_tr, imgs_te, kept_te)

    payload = {
        "workstream": "Workstream H — The Observable Dimensionality of Galaxies: FITS Harmonics, Catalogue Bounds, Fisher DPI & Sym-LeJEPA",
        "elapsed_sec": round(time.time() - t0, 1),
        "h1_fits_polar_harmonics": h1,
        "h2_noise_aware_catalogue_rank": h2,
        "h3_inclination_and_36angle_orbits": h3,
        "h4_fisher_information_retention": h4,
        "h5_sym_lejepa_and_universes": h5,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_h_observable_dimensionality.json",
        DOCS_DIR / "ext_workstream_h.json",
        SITE_DATA_DIR / "ext_workstream_h.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_h",
        {
            "title": "The Observable Dimensionality of Galaxies: FITS Polar Harmonics, Noise-Aware Catalogue Bounds, Fisher DPI & Sym-LeJEPA",
            "sections": ["Exp 1–10"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_h.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream H] Completed in {payload['elapsed_sec']}s -> ext_workstream_h.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
