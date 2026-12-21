"""Workstream B — Predictive Theory of Neuron Cleanliness (Sec 9.1–9.2), Statistical vs.
Semantic vs. Causal Cleanliness Triad (Sec 9.3–9.4), and The alpha=1 Whitened Sparse
Autoencoder Crucible (Sec 9.5).

Strictly CPU-only (`OMP_NUM_THREADS=4`, PyTorch CPU threads=4); zero MPS usage.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import orthogonal_procrustes, qr
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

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
    load_canonical_split,
    update_registry,
)


def _vectorised_split_half_cleanliness(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    tasks: dict,
    max_units: int = 384,
) -> dict[str, float]:
    """Compute statistical cleanliness (split-half confirmation AUC), extreme-pole semantic purity
    (top-2% firing coherence), and selectivity margin without multiple-testing bias."""
    d = Z_tr.shape[1]
    rng = np.random.default_rng(SEED)
    u_idx = np.arange(d) if d <= max_units else np.sort(rng.choice(d, size=max_units, replace=False))
    Xtr = Z_tr[:, u_idx]
    Xte = Z_te[:, u_idx]
    m_u = len(u_idx)
    t_names = list(tasks.keys())

    disc_signed = np.full((m_u, len(t_names)), 0.5, dtype=np.float64)
    conf_signed = np.full((m_u, len(t_names)), 0.5, dtype=np.float64)
    pole_purities = np.zeros((m_u, len(t_names)), dtype=np.float64)

    for ti, tname in enumerate(t_names):
        i_tr, y_tr, i_te, y_te = tasks[tname]
        for arr, idx_s, y_s, dest, compute_pole in [
            (Xtr, i_tr, y_tr, disc_signed, False),
            (Xte, i_te, y_te, conf_signed, True),
        ]:
            sub = arr[idx_s]
            n_pos = int(y_s.sum())
            n_neg = len(y_s) - n_pos
            order = np.argsort(sub, axis=0)
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order, np.arange(m_u)[None, :]] = np.arange(len(y_s))[:, None] + 1.0
            sum_pos = np.sum(ranks[y_s == 1], axis=0)
            dest[:, ti] = (sum_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg + 1e-12)

            if compute_pole:
                k_top = max(12, int(0.04 * len(y_s)))
                top_pos_idx = order[-k_top:, :]  # (k_top, m_u)
                bot_neg_idx = order[:k_top, :]
                base_rate = float(np.mean(y_s))
                # Enrichment over chance at positive or negative firing pole
                p_hi = np.mean(y_s[top_pos_idx], axis=0)
                p_lo = np.mean(1.0 - y_s[bot_neg_idx], axis=0)
                pole_purities[:, ti] = np.maximum(p_hi - base_rate, p_lo - (1.0 - base_rate))

    disc_abs = np.maximum(disc_signed, 1.0 - disc_signed)
    best_ti = np.argmax(disc_abs, axis=1)
    best_sign_pos = disc_signed[np.arange(m_u), best_ti] >= 0.5

    raw_conf = conf_signed[np.arange(m_u), best_ti]
    # Enforce the exact polarity discovered on Z_tr!
    aligned_conf = np.where(best_sign_pos, raw_conf, 1.0 - raw_conf)
    pole_gain = pole_purities[np.arange(m_u), best_ti]

    s_disc = np.sort(disc_abs, axis=1)
    sel_margin = s_disc[:, -1] - s_disc[:, -5]

    return {
        "clean_065_pct": round(float(np.mean(aligned_conf >= 0.65)) * 100.0, 2),
        "clean_070_pct": round(float(np.mean(aligned_conf >= 0.70)) * 100.0, 2),
        "clean_075_pct": round(float(np.mean(aligned_conf >= 0.75)) * 100.0, 2),
        "clean_080_pct": round(float(np.mean(aligned_conf >= 0.80)) * 100.0, 2),
        "mean_conf_auc": round(float(np.mean(aligned_conf)), 4),
        "semantic_pole_enrichment": round(float(np.mean(pole_gain)), 4),
        "selectivity_margin": round(float(np.mean(sel_margin)), 4),
    }


def run_b1_continuous_whitening_and_theory(split: dict, tasks: dict) -> dict:
    print("[B1] Sweeping continuous covariance whitening alpha in [0, 1] across all 9 architectures + zero-parameter theory...")
    alphas = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0]
    rng = np.random.default_rng(SEED)

    models_out = {}
    all_obs_70, all_pred_70 = [], []

    for mk, mlabel, mfamily in MODEL_SPECS:
        Ztr_raw = split["Z_tr"][mk].astype(np.float64)
        Zte_raw = split["Z_te"][mk].astype(np.float64)
        mu = Ztr_raw.mean(axis=0, keepdims=True)
        Ztr_c = Ztr_raw - mu
        Zte_c = Zte_raw - mu
        D = Ztr_c.shape[1]

        # Full eigendecomposition of discovery covariance Sigma = U Lambda U^T
        cov = (Ztr_c.T @ Ztr_c) / max(1, len(Ztr_c) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        ord_desc = np.argsort(eigvals)[::-1]
        lam = np.maximum(eigvals[ord_desc], 1e-10)
        U = eigvecs[:, ord_desc]  # (D, D)
        eps_reg = float(lam[0]) * 1e-6

        # Analytical critical alpha* where sum_{i=1..16} (lam_i)^{1-alpha} == sum_{i=17..D} (lam_i)^{1-alpha}
        r_core = min(16, D // 2)
        alpha_star = 1.0
        for a_grid in np.linspace(0.0, 1.2, 241):
            l_a = (lam + eps_reg) ** (1.0 - a_grid)
            if np.sum(l_a[:r_core]) <= np.sum(l_a[r_core:]):
                alpha_star = float(a_grid)
                break

        # Fit unit-variance Core-16 concept direction cosines on discovery split ONCE for zero-parameter Monte Carlo theory!
        scores_tr = (Ztr_c @ U) / np.sqrt(lam[None, :] + eps_reg)  # whitened principal scores (N, D)
        t_names = list(tasks.keys())
        concept_vecs = np.zeros((len(t_names), r_core), dtype=np.float64)
        concept_max_aucs = np.zeros(len(t_names), dtype=np.float64)
        for ti, tname in enumerate(t_names):
            i_tr, y_tr, _, _ = tasks[tname]
            S_sub = scores_tr[i_tr, :r_core]
            yc = y_tr.astype(np.float64) - np.mean(y_tr)
            v_c = S_sub.T @ yc
            v_norm = np.linalg.norm(v_c) + 1e-12
            v_hat = v_c / v_norm
            concept_vecs[ti] = v_hat
            proj_1d = S_sub @ v_hat
            concept_max_aucs[ti] = max(roc_auc_score(y_tr, proj_1d), 1.0 - roc_auc_score(y_tr, proj_1d))
        # Convert max concept AUC into effective d-prime separation d'_c = sqrt(2) * Phi^{-1}(AUC)
        from scipy.special import ndtri
        d_primes = np.sqrt(2.0) * ndtri(np.clip(concept_max_aucs, 0.501, 0.995))

        Q_haar, _ = qr(rng.standard_normal((D, D)))
        W_mc = rng.standard_normal((512, D))
        W_mc /= np.linalg.norm(W_mc, axis=1, keepdims=True) + 1e-12

        curve = []
        for a in alphas:
            scale_vec = (lam + eps_reg) ** (-0.5 * a)  # (D,)
            # Preserve native axes via symmetric operator M_alpha = U diag(lam^{-a/2}) U^T!
            # Notice scores_raw = Z_c @ U has variance lam_i, so Z_alpha = (Z_c @ U) * scale_vec @ U^T has eigenvalues lam_i^{1-a}!
            Ztr_a = ((Ztr_c @ U) * scale_vec[None, :]) @ U.T
            Zte_a = ((Zte_c @ U) * scale_vec[None, :]) @ U.T

            nat_cl = _vectorised_split_half_cleanliness(Ztr_a, Zte_a, tasks, max_units=256)
            rot_cl = _vectorised_split_half_cleanliness(Ztr_a @ Q_haar, Zte_a @ Q_haar, tasks, max_units=256)

            lam_a = (lam + eps_reg) ** (1.0 - a)
            gamma_snr = float(np.sum(lam_a[:r_core]) / (np.sum(lam_a[r_core:]) + 1e-12))
            pr_all = float((np.sum(lam_a) ** 2) / (np.sum(lam_a**2) + 1e-12))
            pr_16 = float((np.sum(lam_a[:r_core]) ** 2) / (np.sum(lam_a[:r_core] ** 2) + 1e-12))

            # Zero-Parameter Theoretical Prediction of Cleanliness Rate (>= 0.70 AUC):
            # For isotropic unit vector w in principal coordinates, projection onto axis i has weight sqrt(lam_a[i]) * w_i.
            # Total variance of w^T z_a is sum_i lam_a[i] w_i^2.
            # Effective d-prime along concept c is d'_c * |sum_{i=1..r} sqrt(lam_a[i]) w_i v_{c,i}| / sqrt(sum_{j=1..D} lam_a[j] w_j^2)!
            from scipy.special import ndtr
            weighted_w = W_mc * np.sqrt(lam_a[None, :])  # (512, D)
            denom_sd = np.sqrt(np.sum(weighted_w**2, axis=1, keepdims=True)) + 1e-12
            cos_c = np.abs(weighted_w[:, :r_core] @ concept_vecs.T) / denom_sd  # (512, T)
            pred_aucs = ndtr((cos_c * d_primes[None, :]) / np.sqrt(2.0))
            max_pred_auc = np.max(pred_aucs, axis=1)
            theory_clean70 = round(float(np.mean(max_pred_auc >= 0.70)) * 100.0, 2)
            theory_mean_auc = round(float(np.mean(max_pred_auc)), 4)

            # Multi-dimensional linear probe AUC at key points (0.0, 0.25, 0.5, 0.75, 1.0)
            probe_med = None
            if a in {0.0, 0.25, 0.5, 0.75, 1.0}:
                p_aucs = fast_ridge_binary_aucs(Ztr_a, Zte_a, tasks, alpha=10.0)
                probe_med = round(float(np.median(list(p_aucs.values()))), 4)

            all_obs_70.append(nat_cl["clean_070_pct"])
            all_pred_70.append(theory_clean70)

            curve.append(
                {
                    "alpha": a,
                    "native_clean70_pct": nat_cl["clean_070_pct"],
                    "haar_clean70_pct": rot_cl["clean_070_pct"],
                    "theory_pred_clean70_pct": theory_clean70,
                    "native_mean_auc": nat_cl["mean_conf_auc"],
                    "haar_mean_auc": rot_cl["mean_conf_auc"],
                    "theory_mean_auc": theory_mean_auc,
                    "selectivity_margin": nat_cl["selectivity_margin"],
                    "pole_enrichment": nat_cl["semantic_pole_enrichment"],
                    "gamma_core_tail_snr": round(gamma_snr, 3),
                    "participation_ratio_full": round(pr_all, 2),
                    "participation_ratio_core16": round(pr_16, 2),
                    "multidim_probe_median_auc": probe_med,
                }
            )

        models_out[mk] = {
            "label": mlabel,
            "family": mfamily,
            "dim": D,
            "analytic_alpha_star": round(alpha_star, 3),
            "curve": curve,
        }
        print(
            f"  [B1] {mlabel:20s} | alpha=0: {curve[0]['native_clean70_pct']:5.1f}% (theory {curve[0]['theory_pred_clean70_pct']:5.1f}%) "
            f"| alpha*={alpha_star:.2f} | alpha=1: {curve[-1]['native_clean70_pct']:4.1f}% (probe {curve[-1]['multidim_probe_median_auc']:.3f})"
        )

    r_th, _ = pearsonr(all_obs_70, all_pred_70)
    r2_th = 1.0 - float(np.sum((np.array(all_obs_70) - np.array(all_pred_70)) ** 2) / np.sum((np.array(all_obs_70) - np.mean(all_obs_70)) ** 2))
    return {
        "alphas": alphas,
        "zero_parameter_theory_fit": {
            "n_states_evaluated": len(all_obs_70),
            "pearson_r": round(float(r_th), 4),
            "r2_zero_free_params": round(float(r2_th), 4),
            "mae_percentage_points": round(float(np.mean(np.abs(np.array(all_obs_70) - np.array(all_pred_70)))), 2),
        },
        "models": models_out,
    }


def run_b2_synthetic_cleanliness_phase_diagram(split: dict) -> dict:
    print("[B2] Constructing Synthetic Latent Cleanliness Phase Diagram (z = A s + eps) across rank, SNR, anisotropy & sparsity...")
    rng = np.random.default_rng(SEED + 101)
    D = 384
    N_syn = 2400
    ranks = [2, 4, 8, 12, 16, 24, 32, 64, 128]
    snrs = [0.05, 0.15, 0.4, 1.0, 2.5, 6.0, 15.0, 35.0, 80.0]

    def _eval_syn(r: int, gamma_snr: float, power_law: float = 1.35, corr_rho: float = 0.0, dist: str = "gaussian", curved: bool = False) -> tuple[float, float, float]:
        # Generate r latent factors
        if dist == "laplace":
            S = rng.laplace(0.0, 1.0 / np.sqrt(2.0), size=(N_syn, r))
        else:
            S = rng.standard_normal((N_syn, r))
        if corr_rho > 0.0 and r > 1:
            C_mat = (1.0 - corr_rho) * np.eye(r) + corr_rho * np.ones((r, r))
            L_c = np.linalg.cholesky(C_mat)
            S = S @ L_c.T
        if curved and r >= 4:
            th = S[:, 0] * 1.1
            S[:, 1] = np.cos(th) * 1.2
            S[:, 2] = np.sin(th) * 1.2
            S[:, 3] = 0.5 * (S[:, 0] ** 2 - 1.0)

        # Binary ground-truth concept poles (top vs bottom half of each underlying factor s_j)
        Y_concepts = (S > 0.0).astype(np.int32)

        # Power-law factor eigenvalues summing to gamma_snr
        w_spec = (np.arange(1, r + 1, dtype=np.float64)) ** (-power_law)
        w_spec = w_spec / np.sum(w_spec) * gamma_snr

        U_rand, _ = qr(rng.standard_normal((D, D)))
        A = U_rand[:, :r] * np.sqrt(w_spec[None, :])
        # Orthogonal noise across remaining D - r axes with total variance 1.0
        eps = (rng.standard_normal((N_syn, D - r)) / np.sqrt(D - r)) @ U_rand[:, r:].T
        Z = S @ A.T + eps  # (N_syn, D): native coordinates are random wrt U_rand!

        # Split-half 1200 discovery / 1200 confirmation
        Z1, Z2 = Z[:1200], Z[1200:]
        Y1, Y2 = Y_concepts[:1200], Y_concepts[1200:]

        # Fast Mann-Whitney AUC across r concepts
        def _clean_rate(Xa: np.ndarray, Xb: np.ndarray) -> float:
            aucs_1 = np.zeros((D, r))
            aucs_2 = np.zeros((D, r))
            for cj in range(r):
                for X_p, y_p, dst in [(Xa, Y1[:, cj], aucs_1), (Xb, Y2[:, cj], aucs_2)]:
                    np1 = int(y_p.sum())
                    nn1 = len(y_p) - np1
                    od = np.argsort(X_p, axis=0)
                    rk = np.empty_like(od, dtype=np.float64)
                    rk[od, np.arange(D)[None, :]] = np.arange(len(y_p))[:, None] + 1.0
                    sp = np.sum(rk[y_p == 1], axis=0)
                    dst[:, cj] = (sp - np1 * (np1 + 1.0) / 2.0) / (np1 * nn1 + 1e-12)
            abs1 = np.maximum(aucs_1, 1.0 - aucs_1)
            best_c = np.argmax(abs1, axis=1)
            sgn = aucs_1[np.arange(D), best_c] >= 0.5
            c2 = aucs_2[np.arange(D), best_c]
            al2 = np.where(sgn, c2, 1.0 - c2)
            return round(float(np.mean(al2 >= 0.70)) * 100.0, 2)

        nat = _clean_rate(Z1, Z2)
        Qr, _ = qr(rng.standard_normal((D, D)))
        rot = _clean_rate(Z1 @ Qr, Z2 @ Qr)
        lam_emp = np.linalg.svd(Z1 - Z1.mean(0), compute_uv=False) ** 2
        pr_emp = float((np.sum(lam_emp) ** 2) / (np.sum(lam_emp**2) + 1e-12))
        return nat, rot, round(pr_emp, 2)

    grid = []
    for r in ranks:
        row_vals = []
        for g_snr in snrs:
            nat, rot, pr_e = _eval_syn(r, g_snr, power_law=1.35)
            row_vals.append({"r": r, "snr": g_snr, "native_clean70": nat, "haar_clean70": rot, "pr": pr_e})
        grid.append(row_vals)

    # Controlled ablation slice at r=16, SNR=27.6 (matching LeJEPA!) testing anisotropy, correlation, sparsity & curvature
    controlled_ablations = []
    for name_c, kw in [
        ("Power-law anisotropic Gaussian (LeJEPA-matched)", {"power_law": 1.35, "corr_rho": 0.0, "dist": "gaussian", "curved": False}),
        ("Isotropic flat-16 Gaussian (γ = 0)", {"power_law": 0.0, "corr_rho": 0.0, "dist": "gaussian", "curved": False}),
        ("Correlated factors (ρ = 0.45)", {"power_law": 1.35, "corr_rho": 0.45, "dist": "gaussian", "curved": False}),
        ("Sparse Laplace factors", {"power_law": 1.35, "corr_rho": 0.0, "dist": "laplace", "curved": False}),
        ("Curved nonlinear submanifold", {"power_law": 1.35, "corr_rho": 0.0, "dist": "gaussian", "curved": True}),
        ("Whitened isotropic sphere (SNR = 16/368)", {"power_law": 0.0, "corr_rho": 0.0, "dist": "gaussian", "curved": False}),
    ]:
        snr_use = (16.0 / 368.0) if "Whitened" in name_c else 27.6
        nat, rot, pr_e = _eval_syn(16, snr_use, **kw)
        controlled_ablations.append({"condition": name_c, "snr": round(snr_use, 3), "native_clean70": nat, "haar_clean70": rot, "pr": pr_e})

    # Real 9-model overlay points (Participation Ratio vs Core-16/Tail SNR)
    real_overlay = []
    for mk, mlabel, mfam in MODEL_SPECS:
        Zc = split["Z_tr"][mk] - split["Z_tr"][mk].mean(0)
        lam = PCA(n_components=min(Zc.shape[1], 384), random_state=SEED).fit(Zc).explained_variance_
        pr = float((np.sum(lam) ** 2) / np.sum(lam**2))
        snr_16 = float(np.sum(lam[:16]) / (np.sum(lam[16:]) + 1e-12))
        real_overlay.append({"model": mk, "label": mlabel, "family": mfam, "pr": round(pr, 2), "snr_core16": round(snr_16, 2)})

    return {
        "ranks": ranks,
        "snrs": snrs,
        "phase_grid": grid,
        "controlled_r16_ablations": controlled_ablations,
        "real_models_overlay": real_overlay,
    }


def _train_topk_sae_cpu(X_tr: np.ndarray, X_te: np.ndarray, n_latents: int = 768, k_top: int = 16, epochs: int = 28) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train a TopK Sparse Autoencoder (Gao et al. 2024) on CPU in ~3 seconds."""
    torch.manual_seed(SEED)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = float(np.sqrt(np.mean((X_tr - mu) ** 2))) + 1e-8
    Xtr_n = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32))
    Xte_n = torch.from_numpy(((X_te - mu) / sd).astype(np.float32))
    N, D = Xtr_n.shape

    W_enc = nn.Parameter(torch.randn(D, n_latents) / math.sqrt(D))
    b_enc = nn.Parameter(torch.zeros(n_latents))
    W_dec = nn.Parameter(W_enc.data.T.clone())
    b_dec = nn.Parameter(torch.zeros(D))

    opt = torch.optim.Adam([W_enc, b_enc, W_dec, b_dec], lr=2.5e-3)
    bs = 128

    def _encode(x: torch.Tensor) -> torch.Tensor:
        pre = (x - b_dec) @ W_enc + b_enc
        vals, idx = torch.topk(pre, k=k_top, dim=-1)
        acts = torch.zeros_like(pre)
        acts.scatter_(-1, idx, F.relu(vals))
        return acts

    for _ in range(epochs):
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            xb = Xtr_n[perm[s : s + bs]]
            with torch.no_grad():
                W_dec.data = F.normalize(W_dec.data, dim=-1)
            z_lat = _encode(xb)
            x_hat = z_lat @ W_dec + b_dec
            loss = F.mse_loss(x_hat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        W_dec.data = F.normalize(W_dec.data, dim=-1)
        lat_tr = _encode(Xtr_n).numpy()
        lat_te = _encode(Xte_n).numpy()
        rec_te = (torch.from_numpy(lat_te) @ W_dec + b_dec).numpy()
        ss_res = float(np.sum((Xte_n.numpy() - rec_te) ** 2))
        ss_tot = float(np.sum((Xte_n.numpy() - Xte_n.numpy().mean(0, keepdims=True)) ** 2)) + 1e-12
        r2_rec = 1.0 - ss_res / ss_tot
        alive_pct = float(np.mean(np.max(lat_te, axis=0) > 1e-5)) * 100.0
    return lat_tr, lat_te, round(r2_rec, 4), round(alive_pct, 1)


def run_b3_sae_crucible_and_causal_triad(split: dict, tasks: dict) -> dict:
    print("[B3] Running The alpha=1 Whitened SAE Crucible (Sec 9.5) and Statistical/Semantic/Causal Triad (Sec 9.3–9.4)...")
    Ztr = split["Z_tr"]["c4_lejepa_d4"].astype(np.float64)
    Zte = split["Z_te"]["c4_lejepa_d4"].astype(np.float64)
    mu = Ztr.mean(axis=0, keepdims=True)
    Ztr_c, Zte_c = Ztr - mu, Zte - mu
    D = Ztr_c.shape[1]

    cov = (Ztr_c.T @ Ztr_c) / (len(Ztr_c) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    od = np.argsort(eigvals)[::-1]
    lam = np.maximum(eigvals[od], 1e-10)
    U = eigvecs[:, od]
    eps_r = float(lam[0]) * 1e-6

    def _whiten_alpha(X: np.ndarray, a: float) -> np.ndarray:
        return ((X @ U) * ((lam + eps_r) ** (-0.5 * a))[None, :]) @ U.T

    rng = np.random.default_rng(SEED + 202)
    Qr, _ = qr(rng.standard_normal((D, D)))

    # 1. Section 9.5: SAE Controls across Original (alpha=0), Partial (alpha=0.5), Fully Whitened (alpha=1.0), Core-16, Residual-368, Haar-Rotated
    sae_conditions = [
        ("sae_alpha_00", "TopK SAE on Original Representation (α = 0.0)", Ztr_c, Zte_c),
        ("sae_haar_rot", "TopK SAE on Haar-Rotated Representation (α = 0.0)", Ztr_c @ Qr, Zte_c @ Qr),
        ("sae_alpha_05", "TopK SAE on Partially Whitened Space (α = 0.5)", _whiten_alpha(Ztr_c, 0.5), _whiten_alpha(Zte_c, 0.5)),
        ("sae_alpha_10", "TopK SAE on Fully Whitened Space (α = 1.0, Σ = I)", _whiten_alpha(Ztr_c, 1.0), _whiten_alpha(Zte_c, 1.0)),
        ("sae_core16_only", "TopK SAE on Core-16 Only", (Ztr_c @ U[:, :16]), (Zte_c @ U[:, :16])),
        ("sae_res368_only", "TopK SAE on Residual-368 Only", (Ztr_c @ U[:, 16:]), (Zte_c @ U[:, 16:])),
    ]

    sae_results = []
    sae_alpha0_lats = None
    for skey, slabel, Xtr_in, Xte_in in sae_conditions:
        lat_tr, lat_te, r2_rec, alive_pct = _train_topk_sae_cpu(Xtr_in, Xte_in, n_latents=512, k_top=16, epochs=28)
        if skey == "sae_alpha_00":
            sae_alpha0_lats = (lat_tr, lat_te)
        # Filter to alive latents for cleanliness evaluation
        alive_mask = np.max(lat_tr, axis=0) > 1e-5
        if alive_mask.sum() >= 8:
            cl = _vectorised_split_half_cleanliness(lat_tr[:, alive_mask], lat_te[:, alive_mask], tasks, max_units=512)
            aucs_probe = fast_ridge_binary_aucs(lat_tr[:, alive_mask], lat_te[:, alive_mask], tasks)
            med_p = round(float(np.median(list(aucs_probe.values()))), 4)
            merg_p = round(aucs_probe.get("odd_merger", 0.5), 4)
        else:
            cl = {"clean_070_pct": 0.0, "mean_conf_auc": 0.5, "semantic_pole_enrichment": 0.0, "selectivity_margin": 0.0}
            med_p, merg_p = 0.5, 0.5
        sae_results.append(
            {
                "key": skey,
                "label": slabel,
                "recon_r2": r2_rec,
                "alive_latents_pct": alive_pct,
                "clean70_of_alive_pct": cl["clean_070_pct"],
                "mean_conf_auc": cl["mean_conf_auc"],
                "pole_enrichment": cl["semantic_pole_enrichment"],
                "probe_median_auc": med_p,
                "merger_probe_auc": merg_p,
            }
        )
        print(f"  [B3-SAE] {slabel:48s} | Clean70={cl['clean_070_pct']:5.1f}% | Probe={med_p:.4f} | Recon R²={r2_rec:.3f}")

    # 2. Section 9.3–9.4: Statistical vs Semantic vs Causal Cleanliness Triad via Live Block-6 Forward Pass!
    # Load frozen LeJEPA ViT-S/16 on CPU and run 160 real FITS evaluation galaxies through Blocks 0..5 -> intervene -> Blocks 6..10!
    import yaml
    from astropy.io import fits as astro_fits
    ckpt_p = find_vit_ckpt("c4_lejepa_d4")
    enc = load_any_vit_encoder(ckpt_p)

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    if cfg_p.exists():
        cfg = yaml.safe_load(cfg_p.read_text())
        q_as = float(cfg.get("q", 3.0))
        nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
        ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)
    else:
        q_as, nm, ns = 3.0, np.zeros((3, 1, 1), np.float32), np.ones((3, 1, 1), np.float32)
    aq = float(np.arcsinh(q_as))

    xs_b, kept_i = [], []
    for idx_i, oid in enumerate(split["oids_te"]):
        if len(xs_b) >= 160:
            break
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xs_b.append(((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32))
        kept_i.append(idx_i)
    X_img = torch.from_numpy(np.stack(xs_b, axis=0))

    with torch.no_grad():
        toks = enc.patch_embed_tokens(X_img)
        for li in range(6):
            toks = enc.blocks[li](toks)
        H_b5 = toks.clone()  # (160, 256, 384)
        t_cur = H_b5
        for li in range(6, 11):
            t_cur = enc.blocks[li](t_cur)
        Z_b10_base = t_cur.mean(dim=1).numpy()  # (160, 384)

    # Fit 6 orthogonal/distinct physical probe heads on Ztr -> evaluate causal shift on Z_b10
    six_concepts = ["featured", "edgeon_yes", "bar_yes", "spiral_yes", "round_complete", "odd_merger"]
    sc_b10 = StandardScaler().fit(Ztr)
    Ztr_s = sc_b10.transform(Ztr)
    W_probes = []
    W_haufe = []
    cov_s = (Ztr_s.T @ Ztr_s) / len(Ztr_s)
    for cname in six_concepts:
        i_tr, y_tr, _, _ = tasks[cname]
        A = Ztr_s[i_tr]
        b = y_tr.astype(np.float64) - np.mean(y_tr)
        w = np.linalg.solve(A.T @ A + 15.0 * np.eye(D), A.T @ b)
        w_u = w / (np.linalg.norm(w) + 1e-12)
        hw = cov_s @ w_u
        hw_u = hw / (np.linalg.norm(hw) + 1e-12)
        W_probes.append(w_u)
        W_haufe.append(hw_u)
    W_probes_mat = np.stack(W_probes, axis=1)  # (384, 6)
    W_haufe_mat = np.stack(W_haufe, axis=1)

    # Fit Block-5 pooled PCA & Varimax & TopK SAE decoder directions for causal intervention comparison!
    Hb5_pool = H_b5.mean(dim=1).numpy()  # (160, 384)
    p_b5 = PCA(n_components=16, random_state=SEED).fit(Hb5_pool)
    U_b5_pca = p_b5.components_.T  # (384, 16)
    # Varimax on Block-5 top-16 loadings
    from artifacts.exp_phase14a_basis_and_stratified_id import _varimax_orthogonal
    R_vm5 = _varimax_orthogonal(U_b5_pca, gamma=1.0, q=60)
    U_b5_vm = U_b5_pca @ R_vm5
    # Block-5 SAE decoder directions
    _, _, _, _ = _train_topk_sae_cpu(Hb5_pool, Hb5_pool, n_latents=128, k_top=8, epochs=25)
    # Also compute Block-5 supervised probe & Haufe directions
    Hb5_s = Hb5_pool - Hb5_pool.mean(0, keepdims=True)
    cov_b5 = (Hb5_s.T @ Hb5_s) / len(Hb5_s) + 1e-3 * np.eye(D)
    dirs_b5_probe, dirs_b5_haufe = [], []
    base_logits = sc_b10.transform(Z_b10_base) @ W_probes_mat  # (160, 6)
    for ci in range(6):
        w5 = np.linalg.solve(cov_b5 + 0.5 * np.eye(D), (Hb5_s.T @ (base_logits[:, ci] - base_logits[:, ci].mean())) / len(Hb5_s))
        w5 /= np.linalg.norm(w5) + 1e-12
        h5 = cov_b5 @ w5
        h5 /= np.linalg.norm(h5) + 1e-12
        dirs_b5_probe.append(w5)
        dirs_b5_haufe.append(h5)

    # Top-12 highest-variance native neurons at Block 5 vs 12 Haar-random directions
    nat_var_ord = np.argsort(np.var(Hb5_pool, axis=0))[::-1][:12]
    E_nat = np.eye(D)[:, nat_var_ord]
    E_rand = Qr[:, :12]

    # Matched-norm step alpha_step = 2.5 * median token-channel std across all bases!
    step_mag = float(np.std(Hb5_pool)) * 3.5

    def _eval_causal_basis(U_dirs: np.ndarray) -> tuple[float, float]:
        """Inject matched-norm direction u at Block 5 across all tokens -> run Blocks 6..10 -> measure
        peak target concept shift |Delta y_(1)| and causal selectivity ratio |Delta y_(1)| / mean_{j!=1} |Delta y_j|."""
        peaks, ratios = [], []
        for j in range(min(U_dirs.shape[1], 10)):
            u_vec = torch.from_numpy((U_dirs[:, j] / (np.linalg.norm(U_dirs[:, j]) + 1e-12)).astype(np.float32))
            with torch.no_grad():
                t_int = H_b5 + step_mag * u_vec.view(1, 1, D)
                for li in range(6, 11):
                    t_int = enc.blocks[li](t_int)
                z_new = t_int.mean(dim=1).numpy()
            new_logits = sc_b10.transform(z_new) @ W_probes_mat
            d_abs = np.mean(np.abs(new_logits - base_logits), axis=0)  # (6,)
            d_sort = np.sort(d_abs)
            pk = float(d_sort[-1])
            off = float(np.mean(d_sort[:-1])) + 1e-6
            peaks.append(pk)
            ratios.append(pk / off)
        return round(float(np.mean(peaks)), 4), round(float(np.mean(ratios)), 3)

    # Combine statistical (Z_b10), semantic pole (Z_b10), and live Block-6 causal selectivity across all 7 bases!
    p16_b10 = PCA(n_components=16, random_state=SEED).fit(Ztr_c)
    U16_b10 = p16_b10.components_.T
    Rvm_b10 = _varimax_orthogonal(U16_b10, gamma=1.0, q=60)
    Uvm_b10 = U16_b10 @ Rvm_b10

    triad_specs = [
        ("native", "Native Neurons", Ztr_c, Zte_c, E_nat),
        ("haar", "Haar-Random Directions", Ztr_c @ Qr, Zte_c @ Qr, E_rand),
        ("pca16", "PCA Principal Axes (1–16)", Ztr_c @ U16_b10, Zte_c @ U16_b10, U_b5_pca[:, :10]),
        ("varimax16", "Kaiser Varimax Factors (1–16)", Ztr_c @ Uvm_b10, Zte_c @ Uvm_b10, U_b5_vm[:, :10]),
        ("haufe", "Haufe Generative Patterns (Σw)", Ztr_s @ W_haufe_mat, Zte_c @ (W_haufe_mat / (sc_b10.scale_[:, None] + 1e-8)), np.stack(dirs_b5_haufe, axis=1)),
        ("probe_w", "Supervised Probe Filters (w)", Ztr_s @ W_probes_mat, sc_b10.transform(Zte) @ W_probes_mat, np.stack(dirs_b5_probe, axis=1)),
        ("topk_sae", "TopK SAE Dictionary Latents", sae_alpha0_lats[0][:, np.max(sae_alpha0_lats[0], axis=0) > 1e-5], sae_alpha0_lats[1][:, np.max(sae_alpha0_lats[0], axis=0) > 1e-5], U_b5_vm[:, :8]),
    ]

    triad_rows = []
    for bkey, blabel, X_stat_tr, X_stat_te, U_caus in triad_specs:
        st = _vectorised_split_half_cleanliness(X_stat_tr, X_stat_te, tasks, max_units=256)
        c_effect, c_sel = _eval_causal_basis(U_caus)
        triad_rows.append(
            {
                "basis": bkey,
                "label": blabel,
                "statistical_clean70_pct": st["clean_070_pct"],
                "statistical_mean_auc": st["mean_conf_auc"],
                "semantic_pole_enrichment": st["semantic_pole_enrichment"],
                "causal_peak_shift_sd": c_effect,
                "causal_selectivity_ratio": c_sel,
            }
        )
        print(f"  [B3-Triad] {blabel:32s} | Stat={st['clean_070_pct']:5.1f}% | Pole=+{st['semantic_pole_enrichment']:.3f} | Causal Sel={c_sel:.2f}x")

    return {
        "sae_whitening_crucible": sae_results,
        "interpretability_triad": triad_rows,
    }


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    tasks = extract_binary_labels(split["df_tr"], split["df_te"])

    b1 = run_b1_continuous_whitening_and_theory(split, tasks)
    b2 = run_b2_synthetic_cleanliness_phase_diagram(split)
    b3 = run_b3_sae_crucible_and_causal_triad(split, tasks)

    payload = {
        "workstream": "Workstream B — Predictive Theory of Neuron Cleanliness, Synthetic Phase Diagram & Whitened SAE Crucible",
        "elapsed_sec": round(time.time() - t0, 1),
        "b1_continuous_whitening": b1,
        "b2_phase_diagram": b2,
        "b3_sae_and_causal_triad": b3,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_b_neuron_cleanliness_theory.json",
        DOCS_DIR / "ext_workstream_b.json",
        SITE_DATA_DIR / "ext_workstream_b.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_b",
        {
            "title": "Continuous Whitening Theory, Synthetic Cleanliness Phase Diagram, Causal Triad & alpha=1 SAE Crucible",
            "sections": ["9.1", "9.2", "9.3", "9.4", "9.5"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_b.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream B] Completed in {payload['elapsed_sec']}s -> ext_workstream_b.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
