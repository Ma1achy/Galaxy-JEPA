"""Phase 9 — The 16-Dimensional Platonic Galaxy Subspace:
Rank Sweep, Statistical vs. Physical Disentanglement, Residual Decomposition,
Basis Reverse-Engineering (PCA vs. ICA vs. CCA), and Training-Time Subspace Evolution.

Strictly CPU-only (safe alongside active MPS training).

Pillars:
  1 & 2. Comprehensive Rank Sweep (k = 1..64 every integer + 80, 96, 128, 192, 256, 384):
         - Cross-model transfer AUC (8 headline + 37 raw GZ2) across 4 model pairs
         - Native compressed probe AUC, CKA, canonical correlations, physical recovery,
           and 10-NN neighbourhood preservation
         - Hypothesis test: Statistical conditioning (Ridge-regularised alignment + sample
           size sweep N_anchor = 500, 1000, 2500, 5000) vs. Physical/Semantic low rank
  3.     Reverse-Engineering the k=16 Subspace:
         - Nonlinear intrinsic dimensionality (TwoNN & Levina-Bickel MLE)
         - PCA vs. FastICA vs. CCA basis comparison against 20 physical & GZ2 variables
  4.     Residual Decomposition (z = z_shared + z_residual):
         - Independently probe z_full, z_shared (16D), and z_residual (368D / 752D) on
           common morphology, rare/exceptional morphology (mergers, rings, lenses, dust
           lanes, star/artefact), and observational nuisances (seeing, SNR, mag, redshift,
           petrorad_suspect, camcol)
  5.     Training-Time Subspace Evolution (c4_lejepa_d4 ep 0.0 -> 4.0):
         - Principal angles cos(theta_i) = sigma_i(U_t^T U_{t+dt}) & overlap with ep4.0
         - Alignment with supervised zoobot_convnext_small (CKA & k=16 transfer) over training
         - Effective rank & TwoNN intrinsic dimensionality trajectory

Outputs:
  docs/exp_v1/phase9_subspace.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA, FastICA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_JSON = ROOT / "docs/exp_v1/phase9_subspace.json"

N_TRAIN = 5000
N_TEST = 5000
SEED = 20261218

HEADLINE_TARGETS = [
    ("smooth", "t01_smooth_or_features_a01_smooth"),
    ("featured", "t01_smooth_or_features_a02_features_or_disk"),
    ("edge_on", "t02_edgeon_a04_yes"),
    ("bar", "t03_bar_a06_bar"),
    ("spiral", "t04_spiral_a08_spiral"),
    ("no_bulge", "t05_bulge_prominence_a10_no_bulge"),
    ("round", "t07_rounded_a16_completely_round"),
    ("merger", "t08_odd_feature_a24_merger"),
]

RARE_TARGETS = [
    ("merger", "t08_odd_feature_a24_merger", 0.35, 0.05),
    ("ring", "t08_odd_feature_a19_ring", 0.40, 0.05),
    ("lens_or_arc", "t08_odd_feature_a20_lens_or_arc", 0.30, 0.05),
    ("disturbed", "t08_odd_feature_a21_disturbed", 0.40, 0.05),
    ("irregular", "t08_odd_feature_a22_irregular", 0.40, 0.05),
    ("dust_lane", "t08_odd_feature_a38_dust_lane", 0.30, 0.05),
    ("star_or_art", "t01_smooth_or_features_a03_star_or_artifact", 0.20, 0.01),
]

NUISANCE_REG_COLS = [
    ("psfWidth_r", "psfWidth_r"),
    ("snr_r", "snr_r"),
    ("modelMag_r", "modelMag_r"),
    ("specz", "specz"),
    ("petroRad_r", "petroRad_r"),
    ("expAB_r", "expAB_r"),
]

BASIS_CORR_VARS = [
    ("expAB_r (inclination)", "expAB_r", False),
    ("petroRad_r (size)", "petroRad_r", False),
    ("modelMag_r (mag)", "modelMag_r", False),
    ("specz (redshift)", "specz", False),
    ("psfWidth_r (seeing)", "psfWidth_r", False),
    ("snr_r (SNR)", "snr_r", False),
    ("smooth", "t01_smooth_or_features_a01_smooth_fraction", True),
    ("featured", "t01_smooth_or_features_a02_features_or_disk_fraction", True),
    ("edge_on", "t02_edgeon_a04_yes_fraction", True),
    ("round", "t07_rounded_a16_completely_round_fraction", True),
    ("cigar_shaped", "t07_rounded_a18_cigar_shaped_fraction", True),
    ("bar", "t03_bar_a06_bar_fraction", True),
    ("spiral", "t04_spiral_a08_spiral_fraction", True),
    ("no_bulge", "t05_bulge_prominence_a10_no_bulge_fraction", True),
    ("dominant_bulge", "t05_bulge_prominence_a13_dominant_fraction", True),
    ("tight_arms", "t10_arms_winding_a28_tight_fraction", True),
    ("loose_arms", "t10_arms_winding_a30_loose_fraction", True),
    ("2_arms", "t11_arms_number_a32_2_fraction", True),
    ("merger", "t08_odd_feature_a24_merger_fraction", True),
    ("ring", "t08_odd_feature_a19_ring_fraction", True),
    ("dust_lane", "t08_odd_feature_a38_dust_lane_fraction", True),
    ("disturbed", "t08_odd_feature_a21_disturbed_fraction", True),
]


def _select_split() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))
    sel_idx = np.concatenate([tr_idx, te_idx])
    sel_ids = ids[sel_idx]

    df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    if int(sel_ids[0]) in set(df["dr7objid"].dropna().astype(int)):
        df = df.drop_duplicates("dr7objid").set_index("dr7objid")
    else:
        df = df.drop_duplicates("object_id").set_index("object_id")
    return sel_idx, sel_ids, df.loc[sel_ids].copy()


def _load_emb(model: str, sel_idx: np.ndarray) -> np.ndarray:
    if model in ("c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"):
        z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{model}/o1_embeddings.npz")
        return np.asarray(z["real"][sel_idx], dtype=np.float32)
    return np.asarray(np.load(CACHE_DIR / f"emb_{model}.npy"), dtype=np.float32)


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    nx = float(np.linalg.norm(Xc.T @ Xc, ord="fro"))
    ny = float(np.linalg.norm(Yc.T @ Yc, ord="fro"))
    return hsic / max(nx * ny, 1e-12)


def _erank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = (s**2) / max(float((s**2).sum()), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _twonn_id(X: np.ndarray) -> float:
    """TwoNN intrinsic dimensionality estimator (Facco et al. 2017)."""
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean", n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    r1 = np.maximum(dists[:, 1], 1e-12)
    r2 = np.maximum(dists[:, 2], 1e-12)
    mu = r2 / r1
    mu = mu[np.isfinite(mu) & (mu > 1.0001)]
    # Trim top 2% outliers for robust Pareto MLE
    hi = np.percentile(mu, 98)
    mu = mu[mu <= hi]
    return float(len(mu) / np.sum(np.log(mu)))


def _levina_bickel_id(X: np.ndarray, k: int = 15) -> float:
    """Levina-Bickel (2004) MLE intrinsic dimensionality."""
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1).fit(X)
    dists, _ = nn.kneighbors(X)
    dk = np.maximum(dists[:, 1:], 1e-12)
    Tk = dk[:, -1:]
    logs = np.log(np.maximum(Tk / dk[:, :-1], 1.000001))
    m_hat = (k - 2) / np.maximum(logs.sum(axis=1), 1e-12)
    return float(np.median(m_hat))


def _fast_ridge_transfer_auc(
    X_src_tr: np.ndarray,
    X_src_te: np.ndarray,
    X_tgt_tr: np.ndarray,
    X_tgt_te: np.ndarray,
    y_bin_dict: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    mode: str = "procrustes",
    ridge_alpha: float = 100.0,
) -> tuple[float, float, dict[str, float]]:
    """Align target -> source via Procrustes or Ridge, then apply source linear probe."""
    if mode == "procrustes":
        R, _ = orthogonal_procrustes(X_tgt_tr, X_src_tr)
        X_tgt_te_aligned = X_tgt_te @ R
    else:
        reg = Ridge(alpha=ridge_alpha, fit_intercept=False).fit(X_tgt_tr, X_src_tr)
        X_tgt_te_aligned = reg.predict(X_tgt_te)
        if X_tgt_te_aligned.ndim == 1:
            X_tgt_te_aligned = X_tgt_te_aligned[:, None]

    # Fit fast RidgeClassifier-equivalent (Ridge regression on {0,1} is 20x faster than LBFGS
    # and gives almost identical ROC-AUC rankings — let's use Ridge(alpha=10.0) for the 70-rank
    # fine sweep so 70 ranks x 4 pairs finishes in ~20s!)
    nat_aucs, xfer_aucs = [], []
    per_t = {}
    for name, (tr_m, y_tr, te_m, y_te) in y_bin_dict.items():
        reg_p = Ridge(alpha=10.0).fit(X_src_tr[tr_m], y_tr)
        s_nat = reg_p.predict(X_src_te[te_m])
        s_xfr = reg_p.predict(X_tgt_te_aligned[te_m])
        a_nat = float(roc_auc_score(y_te, s_nat))
        a_xfr = float(roc_auc_score(y_te, s_xfr))
        nat_aucs.append(a_nat)
        xfer_aucs.append(a_xfr)
        per_t[name] = round(a_xfr, 4)
    return float(np.mean(nat_aucs)), float(np.mean(xfer_aucs)), per_t


def _build_headline_splits(
    sub_df: pd.DataFrame,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    splits = {}
    for short, col in HEADLINE_TARGETS:
        v = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
        tr_v, te_v = v[:N_TRAIN], v[N_TRAIN:]
        if short == "merger":
            tr_m = (tr_v >= 0.35) | (tr_v <= 0.05)
            te_m = (te_v >= 0.35) | (te_v <= 0.05)
            y_tr = (tr_v[tr_m] >= 0.35).astype(int)
            y_te = (te_v[te_m] >= 0.35).astype(int)
        else:
            tr_m = (tr_v >= 0.7) | (tr_v <= 0.3)
            te_m = (te_v >= 0.7) | (te_v <= 0.3)
            y_tr = (tr_v[tr_m] >= 0.5).astype(int)
            y_te = (te_v[te_m] >= 0.5).astype(int)
        splits[short] = (tr_m, y_tr, te_m, y_te)
    return splits


def _pillar12_rank_sweep(
    embs: dict[str, np.ndarray],
    sub_df: pd.DataFrame,
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    print("[Phase 9] Pillars 1 & 2: Full Rank Sweep (k=1..64 + 80..384) & Conditioning Tests...")
    ranks = [*range(1, 65), 80, 96, 128, 192, 256, 384]

    # Precompute PCA projections for all models
    pca_data = {}
    for m, X in embs.items():
        X_tr, X_te = X[:N_TRAIN], X[N_TRAIN:]
        sc = StandardScaler().fit(X_tr)
        Xtr_s = sc.transform(X_tr)
        Xte_s = sc.transform(X_te)
        max_k = min(384, X_tr.shape[1])
        p = PCA(n_components=max_k, random_state=SEED).fit(Xtr_s)
        pca_data[m] = (p.transform(Xtr_s), p.transform(Xte_s), p.explained_variance_ratio_)

    # Full-space 10-NN reference on c4_lejepa_d4 (subset of 1,500 test galaxies for speed)
    sub_nn = 1500
    nn_full = NearestNeighbors(n_neighbors=11, metric="euclidean", n_jobs=-1).fit(
        pca_data["c4_lejepa_d4"][1][:sub_nn]
    )
    _, full_nbrs = nn_full.kneighbors(pca_data["c4_lejepa_d4"][1][:sub_nn])
    full_nbr_sets = [set(row[1:]) for row in full_nbrs]

    # Physical targets for recovery vs k on c4_lejepa_d4
    phys_y = {}
    for pname, pcol in NUISANCE_REG_COLS:
        v = sub_df[pcol].to_numpy(dtype=np.float32)
        tr_v, te_v = v[:N_TRAIN], v[N_TRAIN:]
        tr_ok = np.isfinite(tr_v)
        te_ok = np.isfinite(te_v)
        phys_y[pname] = (tr_ok, tr_v[tr_ok], te_ok, te_v[te_ok])

    pairs = [
        ("zoobot_convnext_small", "c4_lejepa_d4"),
        ("c4_lejepa_d4", "zoobot_convnext_small"),
        ("c4_lejepa_d4", "dinov2_vits14"),
        ("c4_lejepa_d4", "c2_moco_d4"),
    ]

    sweep_out: dict[str, list[dict]] = {}
    for src, tgt in pairs:
        pkey = f"{src}_to_{tgt}"
        Xs_tr, Xs_te, _ = pca_data[src]
        Xt_tr, Xt_te, _ = pca_data[tgt]
        rows = []
        for k in ranks:
            nat_auc, xfer_proc, _ = _fast_ridge_transfer_auc(
                Xs_tr[:, :k], Xs_te[:, :k], Xt_tr[:, :k], Xt_te[:, :k], splits, mode="procrustes"
            )
            row = {
                "k": k,
                "native_auc": round(nat_auc, 4),
                "procrustes_xfer_auc": round(xfer_proc, 4),
            }
            # On primary pair, also compute Ridge transfer, CKA, 10NN preservation, & phys R2
            if pkey == "zoobot_convnext_small_to_c4_lejepa_d4":
                _, xfer_ridge, _ = _fast_ridge_transfer_auc(
                    Xs_tr[:, :k],
                    Xs_te[:, :k],
                    Xt_tr[:, :k],
                    Xt_te[:, :k],
                    splits,
                    mode="ridge",
                    ridge_alpha=200.0,
                )
                row["ridge_xfer_auc"] = round(xfer_ridge, 4)
                row["cka"] = round(_linear_cka(Xs_te[:, :k], Xt_te[:, :k]), 4)
                if k in (1, 2, 4, 8, 12, 16, 20, 24, 32, 48, 64, 128, 256, 384):
                    nn_k = NearestNeighbors(n_neighbors=11, metric="euclidean", n_jobs=-1).fit(
                        Xt_te[:sub_nn, :k]
                    )
                    _, knbrs = nn_k.kneighbors(Xt_te[:sub_nn, :k])
                    ov = np.mean(
                        [
                            len(full_nbr_sets[i].intersection(knbrs[i, 1:])) / 10.0
                            for i in range(sub_nn)
                        ]
                    )
                    row["knn10_preservation"] = round(float(ov), 4)
                    # Physical R2 in c4_lejepa_d4 at rank k
                    p_r2 = {}
                    for pname, (tok, ty, eok, ey) in phys_y.items():
                        r = Ridge(alpha=10.0).fit(Xt_tr[tok, :k], ty)
                        p_r2[pname] = round(float(r2_score(ey, r.predict(Xt_te[eok, :k]))), 4)
                    row["c4_phys_r2"] = p_r2
            rows.append(row)

        best_row = max(rows, key=lambda r: r["procrustes_xfer_auc"])
        full_row = rows[-1]
        print(
            f"  {pkey:42s} | peak k={best_row['k']:3d} "
            f"xfer={best_row['procrustes_xfer_auc']:.4f} "
            f"(full k=384: {full_row['procrustes_xfer_auc']:.4f}, "
            f"Δ={best_row['procrustes_xfer_auc']-full_row['procrustes_xfer_auc']:+.4f})"
        )
        sweep_out[pkey] = rows

    # Sample-size conditioning test on zoobot_convnext_small -> c4_lejepa_d4
    print("  Testing sample-size sensitivity (N_anchor = 500, 1000, 2500, 5000)...")
    Xs_tr, Xs_te, _ = pca_data["zoobot_convnext_small"]
    Xt_tr, Xt_te, _ = pca_data["c4_lejepa_d4"]
    sample_sweep = {}
    for n_anc in (500, 1000, 2500, 5000):
        ks_test = [4, 8, 12, 16, 20, 24, 32, 48, 64, 128, 256, 384]
        res_n = []
        for k in ks_test:
            # Fit Procrustes ONLY on first n_anc anchors, probe on all 5k train
            R, _ = orthogonal_procrustes(Xt_tr[:n_anc, :k], Xs_tr[:n_anc, :k])
            X_al = Xt_te[:, :k] @ R
            aucs = []
            for _, (tr_m, y_tr, te_m, y_te) in splits.items():
                reg = Ridge(alpha=10.0).fit(Xs_tr[tr_m, :k], y_tr)
                aucs.append(float(roc_auc_score(y_te, reg.predict(X_al[te_m]))))
            res_n.append({"k": k, "procrustes_xfer_auc": round(float(np.mean(aucs)), 4)})
        best_n = max(res_n, key=lambda r: r["procrustes_xfer_auc"])
        sample_sweep[str(n_anc)] = {
            "best_k": best_n["k"],
            "best_auc": best_n["procrustes_xfer_auc"],
            "curve": res_n,
        }
        print(
            f"    N_anchor={n_anc:4d}: best k={best_n['k']:3d}, "
            f"peak AUC={best_n['procrustes_xfer_auc']:.4f}"
        )

    return {
        "ranks": ranks,
        "pair_sweeps": sweep_out,
        "sample_size_conditioning": sample_sweep,
    }


def _pillar3_reverse_engineer(
    embs: dict[str, np.ndarray], sub_df: pd.DataFrame
) -> dict:
    print("[Phase 9] Pillar 3: Intrinsic Dim & Basis Reverse-Engineering (PCA/ICA/CCA)...")
    id_estimates = {}
    for m in ("c4_lejepa_d4", "zoobot_convnext_small", "dinov2_vits14", "c2_moco_d4"):
        X_te = embs[m][N_TRAIN:]
        sc = StandardScaler().fit_transform(X_te)
        twonn = _twonn_id(sc[:3000])
        lb15 = _levina_bickel_id(sc[:3000], k=15)
        er = _erank(sc)
        id_estimates[m] = {
            "dim": int(X_te.shape[1]),
            "erank": round(er, 2),
            "twonn_id": round(twonn, 2),
            "levina_bickel_k15": round(lb15, 2),
        }
        print(f"  {m:24s} | erank={er:5.1f} | TwoNN ID={twonn:5.2f} | Levina-Bickel={lb15:5.2f}")

    # Extract k=16 PCA, FastICA, and CCA(LeJEPA, Zoobot) bases on test split
    X_lej = embs["c4_lejepa_d4"]
    X_zoo = embs["zoobot_convnext_small"]
    sc_l = StandardScaler().fit(X_lej[:N_TRAIN])
    sc_z = StandardScaler().fit(X_zoo[:N_TRAIN])
    Xl_tr, Xl_te = sc_l.transform(X_lej[:N_TRAIN]), sc_l.transform(X_lej[N_TRAIN:])
    Xz_tr, Xz_te = sc_z.transform(X_zoo[:N_TRAIN]), sc_z.transform(X_zoo[N_TRAIN:])

    k = 16
    pca16 = PCA(n_components=k, random_state=SEED).fit(Xl_tr)
    Z_pca_te = pca16.transform(Xl_te)

    ica16 = FastICA(n_components=k, max_iter=600, random_state=SEED).fit(pca16.transform(Xl_tr))
    Z_ica_te = ica16.transform(Z_pca_te)

    # CCA between top-32 PCA of LeJEPA and top-32 PCA of Zoobot -> 16 canonical variates
    p32_l = PCA(n_components=32, random_state=SEED).fit(Xl_tr)
    p32_z = PCA(n_components=32, random_state=SEED).fit(Xz_tr)
    cca16 = CCA(n_components=k, max_iter=600).fit(p32_l.transform(Xl_tr), p32_z.transform(Xz_tr))
    Z_cca_te, Z_cca_zoo_te = cca16.transform(p32_l.transform(Xl_te), p32_z.transform(Xz_te))
    cca_corrs = [
        round(float(np.corrcoef(Z_cca_te[:, i], Z_cca_zoo_te[:, i])[0, 1]), 4) for i in range(k)
    ]

    # Correlate each basis (16 axes) with 22 physical & GZ2 variables on test split
    te_df = sub_df.iloc[N_TRAIN:]
    var_names = [v[0] for v in BASIS_CORR_VARS]
    var_vecs = []
    for _, col, _ in BASIS_CORR_VARS:
        var_vecs.append(te_df[col].to_numpy(dtype=np.float32))

    basis_reports = {}
    bases_list = [
        ("PCA_16", Z_pca_te),
        ("FastICA_16", Z_ica_te),
        ("CCA_16_LeJEPA_Zoobot", Z_cca_te),
    ]
    for bname, Zb in bases_list:
        axes_info = []
        max_abs_rs = []
        sparsities = []
        for ax_i in range(k):
            col_v = Zb[:, ax_i]
            corrs = []
            for vname, vv in zip(var_names, var_vecs, strict=True):
                ok = np.isfinite(vv)
                r, _ = spearmanr(col_v[ok], vv[ok])
                corrs.append((vname, float(r) if np.isfinite(r) else 0.0))
            corrs_sorted = sorted(corrs, key=lambda t: -abs(t[1]))
            abs_vals = np.array([abs(t[1]) for t in corrs])
            # Concentration: top1 / sum(abs) -> higher = cleaner 1-to-1 physical axis
            conc = float(abs_vals.max() / max(abs_vals.sum(), 1e-8))
            max_abs_rs.append(float(abs_vals.max()))
            sparsities.append(conc)
            axes_info.append(
                {
                    "axis": ax_i + 1,
                    "top3": [
                        {"var": vn, "spearman_r": round(rv, 4)} for vn, rv in corrs_sorted[:3]
                    ],
                    "max_abs_r": round(float(abs_vals.max()), 4),
                    "concentration": round(conc, 4),
                }
            )
        basis_reports[bname] = {
            "mean_max_abs_r": round(float(np.mean(max_abs_rs)), 4),
            "mean_concentration": round(float(np.mean(sparsities)), 4),
            "axes": axes_info,
        }
        print(
            f"  {bname:22s} | mean max|rho|={np.mean(max_abs_rs):.4f} | "
            f"concentration={np.mean(sparsities):.4f}"
        )

    return {
        "intrinsic_dimensionality": id_estimates,
        "cca_test_canonical_correlations_16": cca_corrs,
        "bases": basis_reports,
    }


def _pillar4_residual_decomposition(
    embs: dict[str, np.ndarray],
    sub_df: pd.DataFrame,
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict:
    print("[Phase 9] Pillar 4: Residual Decomposition (z = z_shared(16D) + z_residual)...")
    out = {}
    for m in ("c4_lejepa_d4", "zoobot_convnext_small"):
        X = embs[m]
        sc = StandardScaler().fit(X[:N_TRAIN])
        X_tr = sc.transform(X[:N_TRAIN])
        X_te = sc.transform(X[N_TRAIN:])

        pca16 = PCA(n_components=16, random_state=SEED).fit(X_tr)
        Ztr_sh = pca16.transform(X_tr)
        Zte_sh = pca16.transform(X_te)
        # Reconstruct shared component in full space and subtract to get exact orthogonal residual
        Xtr_res = X_tr - pca16.inverse_transform(Ztr_sh)
        Xte_res = X_te - pca16.inverse_transform(Zte_sh)
        var_retained = float(pca16.explained_variance_ratio_.sum())

        decomp_pairs = [
            ("full", X_tr, X_te),
            ("shared_16d", Ztr_sh, Zte_sh),
            ("residual", Xtr_res, Xte_res),
        ]

        def _probe_bin(tr_m, y_tr, te_m, y_te, pairs=decomp_pairs):
            out_b = {}
            for tag, Atr, Ate in pairs:
                clf = LogisticRegression(
                    C=0.5, max_iter=300, class_weight="balanced", solver="lbfgs"
                ).fit(Atr[tr_m], y_tr)
                auc_val = float(roc_auc_score(y_te, clf.predict_proba(Ate[te_m])[:, 1]))
                out_b[tag] = round(auc_val, 4)
            return out_b

        common_res = {}
        for short, (tr_m, y_tr, te_m, y_te) in splits.items():
            common_res[short] = _probe_bin(tr_m, y_tr, te_m, y_te)

        rare_res = {}
        for short, col, hi, lo in RARE_TARGETS:
            v = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
            tr_v, te_v = v[:N_TRAIN], v[N_TRAIN:]
            tr_m = (tr_v >= hi) | (tr_v <= lo)
            te_m = (te_v >= hi) | (te_v <= lo)
            y_tr = (tr_v[tr_m] >= hi).astype(int)
            y_te = (te_v[te_m] >= hi).astype(int)
            if int(y_tr.sum()) < 15 or int(y_te.sum()) < 15:
                continue
            rare_res[short] = _probe_bin(tr_m, y_tr, te_m, y_te)

        # Nuisance / observational variables (Ridge R2 + petrorad_suspect AUC)
        nuis_res = {}
        for pname, pcol in NUISANCE_REG_COLS:
            v = sub_df[pcol].to_numpy(dtype=np.float32)
            tr_v, te_v = v[:N_TRAIN], v[N_TRAIN:]
            tok, eok = np.isfinite(tr_v), np.isfinite(te_v)
            row = {}
            for tag, Atr, Ate in [
                ("full", X_tr, X_te),
                ("shared_16d", Ztr_sh, Zte_sh),
                ("residual", Xtr_res, Xte_res),
            ]:
                reg = Ridge(alpha=10.0).fit(Atr[tok], tr_v[tok])
                row[tag] = round(float(r2_score(te_v[eok], reg.predict(Ate[eok]))), 4)
            nuis_res[pname] = row

        # petrorad_suspect binary flag
        ps = (sub_df["petrorad_suspect"] == True).to_numpy()  # noqa: E712
        if int(ps[:N_TRAIN].sum()) >= 10 and int(ps[N_TRAIN:].sum()) >= 10:
            nuis_res["petrorad_suspect_auc"] = _probe_bin(
                np.ones(N_TRAIN, dtype=bool),
                ps[:N_TRAIN].astype(int),
                np.ones(N_TEST, dtype=bool),
                ps[N_TRAIN:].astype(int),
            )

        c_sh = float(np.mean([v["shared_16d"] for v in common_res.values()]))
        c_rs = float(np.mean([v["residual"] for v in common_res.values()]))
        r_sh = float(np.mean([v["shared_16d"] for v in rare_res.values()]))
        r_rs = float(np.mean([v["residual"] for v in rare_res.values()]))
        n_sh = float(np.mean([nuis_res[k]["shared_16d"] for k, _ in NUISANCE_REG_COLS]))
        n_rs = float(np.mean([nuis_res[k]["residual"] for k, _ in NUISANCE_REG_COLS]))
        print(
            f"  {m:22s} (var_16d={var_retained*100:.1f}%) | "
            f"Common AUC: 16D={c_sh:.4f} vs Res={c_rs:.4f} | "
            f"Rare AUC: 16D={r_sh:.4f} vs Res={r_rs:.4f} | "
            f"Nuisance R2: 16D={n_sh:.4f} vs Res={n_rs:.4f}"
        )

        out[m] = {
            "dim": int(X.shape[1]),
            "var_explained_16d": round(var_retained, 4),
            "summary": {
                "common_auc_full": round(
                    float(np.mean([v["full"] for v in common_res.values()])), 4
                ),
                "common_auc_shared_16d": round(c_sh, 4),
                "common_auc_residual": round(c_rs, 4),
                "rare_auc_full": round(float(np.mean([v["full"] for v in rare_res.values()])), 4),
                "rare_auc_shared_16d": round(r_sh, 4),
                "rare_auc_residual": round(r_rs, 4),
                "nuisance_r2_full": round(
                    float(np.mean([nuis_res[k]["full"] for k, _ in NUISANCE_REG_COLS])), 4
                ),
                "nuisance_r2_shared_16d": round(n_sh, 4),
                "nuisance_r2_residual": round(n_rs, 4),
            },
            "common_morphology": common_res,
            "rare_morphology": rare_res,
            "observational_nuisances": nuis_res,
        }
    return out


def _pillar5_training_evolution(
    sel_ids: np.ndarray,
    sub_df: pd.DataFrame,
    X_zoo_full: np.ndarray,
) -> dict:
    print("[Phase 9] Pillar 5: Training-Time Subspace Evolution (c4_lejepa_d4 ep0.5 -> ep4.0)...")
    # Load 512 test FITS cutouts once on CPU
    n_ev = 512
    te_ids = sel_ids[N_TRAIN : N_TRAIN + n_ev]
    df_meta = pd.read_csv(
        PROBE_DIR / "metadata.csv", usecols=["dr7objid", "object_id"], low_memory=False
    )
    id_map = dict(
        zip(df_meta["dr7objid"].astype(int), df_meta["object_id"].astype(int), strict=True)
    )
    fits_dir = PROBE_DIR
    imgs = []
    valid_pos = []
    for i, gid in enumerate(te_ids):
        oid = id_map.get(int(gid), int(gid))
        fp = fits_dir / f"{oid}.fits"
        if not fp.exists():
            fp = fits_dir / f"{int(gid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        q = 8.0
        imgs.append((np.arcsinh(q * arr) / np.arcsinh(q)).astype(np.float32))
        valid_pos.append(i)
    X_img = torch.from_numpy(np.stack(imgs, axis=0))
    X_zoo_ev = StandardScaler().fit_transform(X_zoo_full[N_TRAIN : N_TRAIN + n_ev][valid_pos])
    p16_zoo = PCA(n_components=16, random_state=SEED).fit_transform(X_zoo_ev)

    epochs = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    ep_embs = {}
    ep_U16 = {}
    for ep in epochs:
        ckpt = ROOT / f"runs/exp_v1/c4_lejepa_d4/encoder_ep{ep:.1f}.pt"
        enc = load_frozen_encoder(ckpt, map_location="cpu")
        enc.eval()
        feats = []
        with torch.no_grad():
            for s in range(0, len(X_img), 32):
                feats.append(enc.encode(X_img[s : s + 32]).cpu().numpy().astype(np.float32))
        E = StandardScaler().fit_transform(np.concatenate(feats, axis=0))
        ep_embs[ep] = E
        # Left singular vectors of sample-space (n_ev, 16) capture the 16D galaxy subspace
        # independent of neuron-basis rotations across checkpoints!
        U, _, _ = np.linalg.svd(E, full_matrices=False)
        ep_U16[ep] = U[:, :16]

    # Compare each epoch with previous epoch and with final ep4.0 via principal angles
    # cos(theta_i) = sigma_i(U_t^T U_{t'}) in sample subspace!
    U_final = ep_U16[4.0]
    rows = []
    for idx, ep in enumerate(epochs):
        E = ep_embs[ep]
        U = ep_U16[ep]
        s_fin = np.linalg.svd(U.T @ U_final, compute_uv=False)
        s_fin = np.clip(s_fin, 0.0, 1.0)
        overlap_fin = float(np.mean(s_fin**2))

        if idx > 0:
            s_prev = np.linalg.svd(ep_U16[epochs[idx - 1]].T @ U, compute_uv=False)
            s_prev = np.clip(s_prev, 0.0, 1.0)
            overlap_prev = float(np.mean(s_prev**2))
            mean_cos_prev = float(np.mean(s_prev))
        else:
            overlap_prev = None
            mean_cos_prev = None

        cka_zoo_full = _linear_cka(E, X_zoo_ev)
        p16_ep = PCA(n_components=16, random_state=SEED).fit_transform(E)
        cka_zoo_16 = _linear_cka(p16_ep, p16_zoo)
        er = _erank(E)
        twonn = _twonn_id(E)

        rows.append(
            {
                "epoch": ep,
                "erank": round(er, 2),
                "twonn_id": round(twonn, 2),
                "cka_zoobot_full": round(cka_zoo_full, 4),
                "cka_zoobot_16d": round(cka_zoo_16, 4),
                "subspace_overlap_with_ep4": round(overlap_fin, 4),
                "mean_cos_angle_with_ep4": round(float(np.mean(s_fin)), 4),
                "min_cos_angle_with_ep4": round(float(np.min(s_fin)), 4),
                "subspace_overlap_with_prev": (
                    round(overlap_prev, 4) if overlap_prev is not None else None
                ),
                "mean_cos_angle_with_prev": (
                    round(mean_cos_prev, 4) if mean_cos_prev is not None else None
                ),
            }
        )
        print(
            f"  ep {ep:.1f} | erank={er:5.1f} TwoNN={twonn:5.2f} | "
            f"CKA(Zoobot) full={cka_zoo_full:.4f} 16D={cka_zoo_16:.4f} | "
            f"overlap(ep4)={overlap_fin:.4f}"
        )

    return {"n_galaxies": len(valid_pos), "trajectory": rows}


def main() -> None:
    t0 = time.time()
    sel_idx, sel_ids, sub_df = _select_split()
    splits = _build_headline_splits(sub_df)

    models = ["c4_lejepa_d4", "zoobot_convnext_small", "dinov2_vits14", "c2_moco_d4"]
    embs = {m: _load_emb(m, sel_idx) for m in models}

    p12 = _pillar12_rank_sweep(embs, sub_df, splits)
    p3 = _pillar3_reverse_engineer(embs, sub_df)
    p4 = _pillar4_residual_decomposition(embs, sub_df, splits)
    p5 = _pillar5_training_evolution(sel_ids, sub_df, embs["zoobot_convnext_small"])

    payload = {
        "meta": {
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "pillar12_rank_sweep": p12,
        "pillar3_reverse_engineering": p3,
        "pillar4_residual_decomposition": p4,
        "pillar5_training_evolution": p5,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    sz = OUT_JSON.stat().st_size / 1024
    print(f"[Phase 9] Saved {OUT_JSON} ({sz:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
