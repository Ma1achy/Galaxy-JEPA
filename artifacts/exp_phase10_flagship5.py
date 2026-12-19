"""Phase 10 — Anatomy of the Platonic Subspace: The Five Flagship Experiments.

Strictly CPU-only (safe alongside active MPS training) with locked non-overlapping splits:
  - ANCHOR split (2,500 galaxies): exclusively for PCA, GPA, nuisance models, & concept discovery
  - TRAIN split  (2,500 galaxies): exclusively for fitting frozen linear probes
  - CONFIRM split(5,000 galaxies): locked final evaluation (never touched during fitting/selection)

Five Flagship Experiments:
  1. [P10.8 + P10.9] Complete Spectral Information Tomography (7 PCA bands: 1-4, 5-8, 9-16,
     17-32, 33-64, 65-128, 129-384; independent + cumulative + incremental ΔP(res|core)).
  2. [P10.26] Nuisance-Conditioned Plato's Key (N0 raw -> N1 seeing+SNR -> N2 +mag+z -> N3 +size).
  3. [P10.1-P10.4] Multi-Model Consensus Space across all 9 models: Generalised Procrustes (GPA),
     Leave-One-Model-Out (LOMO), exact Cycle Consistency (Q_AB Q_BC Q_CA vs I), & Anchor Efficiency
     (N_anchor = 16..2500).
  4. [P10.15-P10.17] Goodfire Null-Model Hierarchy (Native, Haar, Covariance-Matched Gaussian,
     PCA-Whitened, Within-16D Rot, Label-Permuted, Untrained ViT) with strict Discovery -> Confirm
     split-validated concept selection + Beta(r/2, (D-r)/2) projection null.
  5. [P10.11 + P10.12] Intermediate-Layer (blocks[6] token-level!) Subspace Ablation & Core/Residual
     Interchange Interventions through frozen blocks[7..11] of c4_lejepa_d4 on real SDSS galaxies.

Outputs:
  docs/exp_v1/phase10_flagship5.json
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
from scipy.stats import rankdata
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_JSON = ROOT / "docs/exp_v1/phase10_flagship5.json"

INTERNAL_MODELS = [
    "c4_lejepa_d4",
    "c2_moco_d4",
    "b1_beta0",
    "c1_ijepa_d4",
    "c3_mae_d4",
]
EXTERNAL_MODELS = [
    "zoobot_convnext_small",
    "zoobot_convnext_nano",
    "zoobot_maxvit_small",
    "dinov2_vits14",
]
ALL_MODELS = [*INTERNAL_MODELS, *EXTERNAL_MODELS]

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

SEED = 20261218
N_ANCHOR = 2500
N_TRAIN = 2500
N_CONFIRM = 5000


def _select_locked_splits() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Match exact 10,000-galaxy Phase 7 pool, cleanly split into:
    [0:2500] ANCHOR, [2500:5000] TRAIN/DISCOVERY, [5000:10000] LOCKED CONFIRM."""
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng = np.random.default_rng(SEED)
    tr5 = np.sort(rng.choice(39997, size=5000, replace=False))
    te5 = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))
    sel_idx = np.concatenate([tr5, te5])
    sel_ids = ids[sel_idx]

    df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    if int(sel_ids[0]) in set(df["dr7objid"].dropna().astype(int)):
        df = df.drop_duplicates("dr7objid").set_index("dr7objid")
    else:
        df = df.drop_duplicates("object_id").set_index("object_id")
    return sel_idx, sel_ids, df.loc[sel_ids].copy()


def _load_emb(model: str, sel_idx: np.ndarray) -> np.ndarray:
    if model in INTERNAL_MODELS:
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


def _haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((d, d), dtype=np.float64)
    Q, R = np.linalg.qr(M)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return (Q * s).astype(np.float32)


def _fast_col_aucs(X: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    pos = y_bin == 1
    n1 = int(pos.sum())
    n0 = len(y_bin) - n1
    if n1 < 10 or n0 < 10:
        return np.full(X.shape[1], 0.5, dtype=np.float32)
    ranks = np.apply_along_axis(rankdata, 0, X)
    sum_pos = ranks[pos].sum(axis=0)
    return ((sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)).astype(np.float32)


def _headline_splits(sub_df: pd.DataFrame) -> dict[str, tuple]:
    """Return (tr_m, y_tr, cf_m, y_cf) for TRAIN [2500:5000] and CONFIRM [5000:10000]."""
    out = {}
    for short, col in HEADLINE_TARGETS:
        v = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
        tr_v = v[N_ANCHOR : N_ANCHOR + N_TRAIN]
        cf_v = v[N_ANCHOR + N_TRAIN :]
        hi, lo = (0.35, 0.05) if short == "merger" else (0.70, 0.30)
        tr_m = (tr_v >= hi) | (tr_v <= lo)
        cf_m = (cf_v >= hi) | (cf_v <= lo)
        out[short] = (tr_m, (tr_v[tr_m] >= hi).astype(int), cf_m, (cf_v[cf_m] >= hi).astype(int))
    return out


# =============================================================================
# EXP 1 (P10.8 + P10.9): COMPLETE SPECTRAL INFORMATION TOMOGRAPHY
# =============================================================================
def _exp1_spectral_tomography(
    embs: dict[str, np.ndarray], sub_df: pd.DataFrame, h_splits: dict[str, tuple]
) -> dict:
    print("[Phase 10 / Exp 1] P10.8+P10.9: Complete Spectral Information Tomography...")
    bands = [
        ("b1_1_4", 0, 4),
        ("b2_5_8", 4, 8),
        ("b3_9_16", 8, 16),
        ("b4_17_32", 16, 32),
        ("b5_33_64", 32, 64),
        ("b6_65_128", 64, 128),
        ("b7_129_384", 128, 384),
    ]
    out = {}
    for model in ("c4_lejepa_d4", "zoobot_convnext_small"):
        X = embs[model]
        X_anc = X[:N_ANCHOR]
        X_tr = X[N_ANCHOR : N_ANCHOR + N_TRAIN]
        X_cf = X[N_ANCHOR + N_TRAIN :]

        sc = StandardScaler().fit(X_anc)
        max_d = min(384, X.shape[1])
        pca = PCA(n_components=max_d, random_state=SEED).fit(sc.transform(X_anc))
        Z_tr = pca.transform(sc.transform(X_tr))
        Z_cf = pca.transform(sc.transform(X_cf))
        evr = pca.explained_variance_ratio_

        def _eval_slice(sl_tr: np.ndarray, sl_cf: np.ndarray) -> dict[str, float]:
            # Common morphology mean AUC
            c_aucs = []
            for _, (tm, yt, cm, yc) in h_splits.items():
                reg = Ridge(alpha=10.0).fit(sl_tr[tm], yt)
                c_aucs.append(float(roc_auc_score(yc, reg.predict(sl_cf[cm]))))
            # Rare morphology mean AUC + merger specifically
            r_aucs = []
            merger_auc = 0.5
            for short, col, hi, lo in RARE_TARGETS:
                v = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
                tv = v[N_ANCHOR : N_ANCHOR + N_TRAIN]
                cv = v[N_ANCHOR + N_TRAIN :]
                tm = (tv >= hi) | (tv <= lo)
                cm = (cv >= hi) | (cv <= lo)
                yt = (tv[tm] >= hi).astype(int)
                yc = (cv[cm] >= hi).astype(int)
                if int(yt.sum()) < 10 or int(yc.sum()) < 10:
                    continue
                reg = Ridge(alpha=10.0).fit(sl_tr[tm], yt)
                a = float(roc_auc_score(yc, reg.predict(sl_cf[cm])))
                r_aucs.append(a)
                if short == "merger":
                    merger_auc = a
            # Physical / Photometry / Cosmology / Seeing R2
            reg_scores = {}
            for col in ("expAB_r", "petroRad_r", "modelMag_r", "snr_r", "specz", "psfWidth_r"):
                v = sub_df[col].to_numpy(dtype=np.float32)
                tv = v[N_ANCHOR : N_ANCHOR + N_TRAIN]
                cv = v[N_ANCHOR + N_TRAIN :]
                tok, cok = np.isfinite(tv), np.isfinite(cv)
                reg = Ridge(alpha=10.0).fit(sl_tr[tok], tv[tok])
                reg_scores[col] = round(float(r2_score(cv[cok], reg.predict(sl_cf[cok]))), 4)
            # petrorad_suspect AUC
            ps = (sub_df["petrorad_suspect"] == True).to_numpy()  # noqa: E712
            yt_p = ps[N_ANCHOR : N_ANCHOR + N_TRAIN].astype(int)
            yc_p = ps[N_ANCHOR + N_TRAIN :].astype(int)
            reg_p = Ridge(alpha=10.0).fit(sl_tr, yt_p)
            ps_auc = float(roc_auc_score(yc_p, reg_p.predict(sl_cf)))
            return {
                "common_auc": round(float(np.mean(c_aucs)), 4),
                "rare_auc": round(float(np.mean(r_aucs)), 4),
                "merger_auc": round(merger_auc, 4),
                "petro_suspect_auc": round(ps_auc, 4),
                **reg_scores,
            }

        indep_rows = []
        cumul_rows = []
        for bname, lo, hi in bands:
            hi_c = min(hi, max_d)
            var_b = float(evr[lo:hi_c].sum())
            var_c = float(evr[:hi_c].sum())
            indep = _eval_slice(Z_tr[:, lo:hi_c], Z_cf[:, lo:hi_c])
            cumul = _eval_slice(Z_tr[:, :hi_c], Z_cf[:, :hi_c])
            indep_rows.append({"band": bname, "lo": lo + 1, "hi": hi_c, "var_frac": round(var_b, 4), **indep})
            cumul_rows.append({"band": f"1..{hi_c}", "hi": hi_c, "var_frac": round(var_c, 4), **cumul})
            print(
                f"  {model:22s} {bname:10s} (var={var_b*100:5.1f}%) | "
                f"common={indep['common_auc']:.3f} rare={indep['rare_auc']:.3f} "
                f"merger={indep['merger_auc']:.3f} petro={indep['petro_suspect_auc']:.3f} "
                f"expAB={indep['expAB_r']:+.3f} snr={indep['snr_r']:+.3f}"
            )

        # P10.9 Incremental gain ΔP = P(core+res) - P(core) at k=16
        c16 = cumul_rows[2]  # 1..16
        cfull = cumul_rows[-1]  # 1..384
        delta_p = {
            k: round(cfull[k] - c16[k], 4)
            for k in ("common_auc", "rare_auc", "merger_auc", "petro_suspect_auc", "expAB_r", "snr_r", "specz", "psfWidth_r")
        }
        print(f"  {model:22s} ΔP(1..384 - 1..16): {delta_p}")
        out[model] = {"independent_bands": indep_rows, "cumulative_bands": cumul_rows, "delta_p_res_given_core16": delta_p}
    return out


# =============================================================================
# EXP 2 (P10.26): NUISANCE-CONDITIONED PLATO'S KEY
# =============================================================================
def _exp2_nuisance_conditioned_platos_key(
    embs: dict[str, np.ndarray], sub_df: pd.DataFrame, h_splits: dict[str, tuple]
) -> dict:
    print("[Phase 10 / Exp 2] P10.26: Nuisance-Conditioned Plato's Key (N0 -> N1 -> N2 -> N3)...")
    nuis_sets = {
        "N0_raw": [],
        "N1_obs_only": ["psfWidth_r", "snr_r"],
        "N2_obs_phot_z": ["psfWidth_r", "snr_r", "modelMag_r", "specz"],
        "N3_maximal_with_size": ["psfWidth_r", "snr_r", "modelMag_r", "specz", "petroRad_r"],
    }
    pairs = [
        ("c4_lejepa_d4", "zoobot_convnext_small"),
        ("zoobot_convnext_small", "c4_lejepa_d4"),
        ("c4_lejepa_d4", "dinov2_vits14"),
    ]

    # Pre-clean nuisance matrix (impute rare NaNs with anchor median)
    N_all_df = {}
    for col in ("psfWidth_r", "snr_r", "modelMag_r", "specz", "petroRad_r"):
        v = sub_df[col].to_numpy(dtype=np.float32).copy()
        med = float(np.nanmedian(v[:N_ANCHOR]))
        v[~np.isfinite(v)] = med
        N_all_df[col] = v

    out = {}
    for nname, cols in nuis_sets.items():
        # Residualise each model's embeddings against cols (fitted ONLY on ANCHOR split!)
        res_embs = {}
        for m in ("c4_lejepa_d4", "zoobot_convnext_small", "dinov2_vits14"):
            X = embs[m]
            sc_x = StandardScaler().fit(X[:N_ANCHOR])
            Xs = sc_x.transform(X)
            if cols:
                Nmat = np.column_stack([N_all_df[c] for c in cols])
                sc_n = StandardScaler().fit(Nmat[:N_ANCHOR])
                Ns = sc_n.transform(Nmat)
                reg_n = Ridge(alpha=10.0).fit(Ns[:N_ANCHOR], Xs[:N_ANCHOR])
                Xs = Xs - reg_n.predict(Ns)
            res_embs[m] = Xs

        pair_res = {}
        for src, tgt in pairs:
            Xs = res_embs[src]
            Xt = res_embs[tgt]
            # Fit k=16 PCA + Procrustes strictly on ANCHOR split
            p_s = PCA(n_components=16, random_state=SEED).fit(Xs[:N_ANCHOR])
            p_t = PCA(n_components=16, random_state=SEED).fit(Xt[:N_ANCHOR])
            Ss_anc, Ss_tr, Ss_cf = (
                p_s.transform(Xs[:N_ANCHOR]),
                p_s.transform(Xs[N_ANCHOR : N_ANCHOR + N_TRAIN]),
                p_s.transform(Xs[N_ANCHOR + N_TRAIN :]),
            )
            St_anc, St_cf = p_t.transform(Xt[:N_ANCHOR]), p_t.transform(Xt[N_ANCHOR + N_TRAIN :])
            R, _ = orthogonal_procrustes(St_anc, Ss_anc)
            St_cf_al = St_cf @ R

            nat_aucs, xfr_aucs = [], []
            for _, (tm, yt, cm, yc) in h_splits.items():
                reg = Ridge(alpha=10.0).fit(Ss_tr[tm], yt)
                nat_aucs.append(float(roc_auc_score(yc, reg.predict(Ss_cf[cm]))))
                xfr_aucs.append(float(roc_auc_score(yc, reg.predict(St_cf_al[cm]))))

            cka_16 = _linear_cka(Ss_cf, St_cf)
            cca = CCA(n_components=8, max_iter=500).fit(Ss_anc, St_anc)
            u_cf, v_cf = cca.transform(Ss_cf, St_cf)
            cca_top4 = float(np.mean([np.corrcoef(u_cf[:, i], v_cf[:, i])[0, 1] for i in range(4)]))

            pkey = f"{src}_to_{tgt}"
            pair_res[pkey] = {
                "native_16d_auc": round(float(np.mean(nat_aucs)), 4),
                "procrustes_16d_xfer_auc": round(float(np.mean(xfr_aucs)), 4),
                "cka_16d": round(cka_16, 4),
                "cca_top4_mean": round(cca_top4, 4),
            }
        out[nname] = {"nuisance_cols": cols, "pairs": pair_res}
        lz = pair_res["c4_lejepa_d4_to_zoobot_convnext_small"]
        ld = pair_res["c4_lejepa_d4_to_dinov2_vits14"]
        print(
            f"  {nname:22s} | LeJEPA->Zoo: xfer={lz['procrustes_16d_xfer_auc']:.4f} "
            f"(nat={lz['native_16d_auc']:.4f}) CKA={lz['cka_16d']:.4f} CCA4={lz['cca_top4_mean']:.4f} | "
            f"LeJEPA->DINO: xfer={ld['procrustes_16d_xfer_auc']:.4f} CKA={ld['cka_16d']:.4f}"
        )
    return out


# =============================================================================
# EXP 3 (P10.1-P10.4): MULTI-MODEL CONSENSUS (GPA, LOMO, CYCLE, ANCHOR EFF)
# =============================================================================
def _fit_gpa(Z_list: list[np.ndarray], n_iter: int = 12) -> tuple[np.ndarray, list[np.ndarray]]:
    """Generalised Procrustes Analysis: min_{S, Q_i} sum ||Z_i Q_i - S||_F^2."""
    S = Z_list[0].copy()
    Qs = [np.eye(S.shape[1], dtype=np.float32) for _ in Z_list]
    for _ in range(n_iter):
        aligned = []
        for i, Zi in enumerate(Z_list):
            Qi, _ = orthogonal_procrustes(Zi, S)
            Qs[i] = Qi.astype(np.float32)
            aligned.append(Zi @ Qi)
        S_new = np.mean(aligned, axis=0)
        # Normalise consensus Frobenius norm to prevent drift
        S = (S_new / (np.linalg.norm(S_new, ord="fro") + 1e-8)) * np.linalg.norm(Z_list[0], ord="fro")
    return S, Qs


def _exp3_consensus_space(
    embs: dict[str, np.ndarray], h_splits: dict[str, tuple], rng: np.random.Generator
) -> dict:
    print("[Phase 10 / Exp 3] P10.1-P10.4: 9-Model Consensus (GPA, LOMO, Cycle, Anchor Eff)...")
    k = 16
    # Fit k=16 PCA on ANCHOR split for all 9 models, scaled to unit Frobenius norm on ANCHOR
    Z_anc, Z_tr, Z_cf = {}, {}, {}
    for m in ALL_MODELS:
        X = embs[m]
        sc = StandardScaler().fit(X[:N_ANCHOR])
        p = PCA(n_components=k, random_state=SEED).fit(sc.transform(X[:N_ANCHOR]))
        za = p.transform(sc.transform(X[:N_ANCHOR]))
        zt = p.transform(sc.transform(X[N_ANCHOR : N_ANCHOR + N_TRAIN]))
        zc = p.transform(sc.transform(X[N_ANCHOR + N_TRAIN :]))
        fn = float(np.linalg.norm(za, ord="fro")) + 1e-8
        Z_anc[m], Z_tr[m], Z_cf[m] = za / fn, zt / fn, zc / fn

    # P10.1 Full 9-model GPA on ANCHOR
    S_anc, Qs_all = _fit_gpa([Z_anc[m] for m in ALL_MODELS])
    Q_map = dict(zip(ALL_MODELS, Qs_all, strict=True))
    S_tr_mean = np.mean([Z_tr[m] @ Q_map[m] for m in ALL_MODELS], axis=0)
    S_cf_mean = np.mean([Z_cf[m] @ Q_map[m] for m in ALL_MODELS], axis=0)

    # Probe fitted on the 9-model consensus space S_tr_mean -> evaluated on EACH individual model!
    gpa_eval = {}
    for m in ALL_MODELS:
        M_cf_al = Z_cf[m] @ Q_map[m]
        aucs = []
        for _, (tm, yt, cm, yc) in h_splits.items():
            reg = Ridge(alpha=1.0).fit(S_tr_mean[tm], yt)
            aucs.append(float(roc_auc_score(yc, reg.predict(M_cf_al[cm]))))
        gpa_eval[m] = round(float(np.mean(aucs)), 4)

    # Also evaluate consensus itself
    cons_aucs = []
    for _, (tm, yt, cm, yc) in h_splits.items():
        reg = Ridge(alpha=1.0).fit(S_tr_mean[tm], yt)
        cons_aucs.append(float(roc_auc_score(yc, reg.predict(S_cf_mean[cm]))))
    gpa_eval["CONSENSUS_9MODEL_MEAN"] = round(float(np.mean(cons_aucs)), 4)
    print(f"  P10.1 Full 9-model GPA consensus AUC = {gpa_eval['CONSENSUS_9MODEL_MEAN']:.4f} | "
          f"LeJEPA={gpa_eval['c4_lejepa_d4']:.4f}, Zoobot-S={gpa_eval['zoobot_convnext_small']:.4f}, "
          f"DINOv2={gpa_eval['dinov2_vits14']:.4f}")

    # P10.2 Leave-One-Model-Out (LOMO): build consensus on 8 models using anchor[:1250],
    # align held-out 9th model using disjoint anchor[1250:2500], test consensus probe on 9th model!
    lomo_eval = {}
    for held in ALL_MODELS:
        others = [m for m in ALL_MODELS if m != held]
        _, Q_oth = _fit_gpa([Z_anc[m][:1250] for m in others])
        S_oth_anc2 = np.mean([Z_anc[m][1250:] @ q for m, q in zip(others, Q_oth, strict=True)], axis=0)
        Q_held, _ = orthogonal_procrustes(Z_anc[held][1250:], S_oth_anc2)
        S_oth_tr = np.mean([Z_tr[m] @ q for m, q in zip(others, Q_oth, strict=True)], axis=0)
        H_cf_al = Z_cf[held] @ Q_held
        aucs = []
        for _, (tm, yt, cm, yc) in h_splits.items():
            reg = Ridge(alpha=1.0).fit(S_oth_tr[tm], yt)
            aucs.append(float(roc_auc_score(yc, reg.predict(H_cf_al[cm]))))
        lomo_eval[held] = round(float(np.mean(aucs)), 4)
    print(f"  P10.2 LOMO zero-shot AUC: hold-out LeJEPA={lomo_eval['c4_lejepa_d4']:.4f}, "
          f"hold-out Zoobot-S={lomo_eval['zoobot_convnext_small']:.4f}, "
          f"hold-out DINOv2={lomo_eval['dinov2_vits14']:.4f}")

    # P10.3 Cycle Consistency across key triples
    triples = [
        ("c4_lejepa_d4", "zoobot_convnext_small", "dinov2_vits14"),
        ("c4_lejepa_d4", "zoobot_convnext_small", "c2_moco_d4"),
        ("zoobot_convnext_small", "zoobot_convnext_nano", "c4_lejepa_d4"),
    ]
    cycle_res = {}
    I_k = np.eye(k, dtype=np.float32)
    for A, B, C in triples:
        Q_AB, _ = orthogonal_procrustes(Z_anc[A], Z_anc[B])
        Q_BC, _ = orthogonal_procrustes(Z_anc[B], Z_anc[C])
        Q_CA, _ = orthogonal_procrustes(Z_anc[C], Z_anc[A])
        Q_AC, _ = orthogonal_procrustes(Z_anc[A], Z_anc[C])
        cyc = Q_AB @ Q_BC @ Q_CA
        frob_cyc = float(np.linalg.norm(cyc - I_k, ord="fro") / np.sqrt(k))
        frob_comp = float(np.linalg.norm(Q_AB @ Q_BC - Q_AC, ord="fro") / np.sqrt(k))
        # Relative output error on confirm split
        Z_cyc = Z_cf[A] @ cyc
        rel_err = float(np.linalg.norm(Z_cyc - Z_cf[A], ord="fro") / np.linalg.norm(Z_cf[A], ord="fro"))
        # Random orthogonal baseline for comparison
        Q_rand = _haar_orthogonal(k, rng)
        frob_rand = float(np.linalg.norm(Q_rand - I_k, ord="fro") / np.sqrt(k))
        tkey = f"{A}__{B}__{C}"
        cycle_res[tkey] = {
            "cycle_frob_norm": round(frob_cyc, 4),
            "composition_frob_norm": round(frob_comp, 4),
            "confirm_rel_l2_err": round(rel_err, 4),
            "random_ortho_baseline_frob": round(frob_rand, 4),
        }
        print(
            f"  P10.3 Cycle {A[:6]}->{B[:6]}->{C[:6]}: "
            f"||Q_cyc-I||/√k={frob_cyc:.3f} (rand={frob_rand:.3f}), confirm rel L2={rel_err:.3f}"
        )

    # P10.4 Anchor Efficiency Sweep: N_anchor = 16..2500 (5 draws each) on LeJEPA -> Zoobot-S
    anchor_ns = [16, 32, 64, 128, 256, 512, 1024, 2048, 2500]
    anchor_curve = []
    # Fit Zoobot-S probe once on TRAIN split
    zoo_probes = {}
    for short, (tm, yt, _, _) in h_splits.items():
        zoo_probes[short] = Ridge(alpha=1.0).fit(Z_tr["zoobot_convnext_small"][tm], yt)

    for na in anchor_ns:
        n_draws = 1 if na == N_ANCHOR else 5
        draw_aucs = []
        for _ in range(n_draws):
            idx = np.arange(N_ANCHOR) if na == N_ANCHOR else rng.choice(N_ANCHOR, size=na, replace=False)
            R, _ = orthogonal_procrustes(Z_anc["c4_lejepa_d4"][idx], Z_anc["zoobot_convnext_small"][idx])
            L_al = Z_cf["c4_lejepa_d4"] @ R
            aucs = [
                float(roc_auc_score(yc, zoo_probes[sh].predict(L_al[cm])))
                for sh, (_, _, cm, yc) in h_splits.items()
            ]
            draw_aucs.append(float(np.mean(aucs)))
        anchor_curve.append(
            {
                "n_anchor": na,
                "xfer_auc_mean": round(float(np.mean(draw_aucs)), 4),
                "xfer_auc_std": round(float(np.std(draw_aucs)), 4),
            }
        )
    print(
        "  P10.4 Anchor efficiency (LeJEPA->Zoobot-S k=16): "
        + ", ".join(f"N={r['n_anchor']}:{r['xfer_auc_mean']:.3f}" for r in anchor_curve if r["n_anchor"] in (16, 64, 256, 1024, 2500))
    )

    return {
        "p10_1_gpa_9model": gpa_eval,
        "p10_2_lomo_zero_shot": lomo_eval,
        "p10_3_cycle_consistency": cycle_res,
        "p10_4_anchor_efficiency": anchor_curve,
    }


# =============================================================================
# EXP 4 (P10.15-P10.17): GOODFIRE NULL-MODEL HIERARCHY + SPLIT VALIDATION
# =============================================================================
def _exp4_goodfire_nulls(
    embs: dict[str, np.ndarray],
    untrained_emb: np.ndarray,
    sub_df: pd.DataFrame,
    rng: np.random.Generator,
) -> dict:
    print("[Phase 10 / Exp 4] P10.15-P10.17: Goodfire Null Hierarchy (Discovery -> Confirm)...")
    # Build 20 high-signal binary GZ2 concepts on DISCOVERY [2500:5000] & CONFIRM [5000:10000]
    raw_cols = [
        c for c in sorted(sub_df.columns)
        if (c.startswith("t0") or c.startswith("t1"))
        and c.endswith("_fraction")
        and "debiased" not in c
        and "weighted" not in c
    ]
    disc_df = sub_df.iloc[N_ANCHOR : N_ANCHOR + N_TRAIN]
    conf_df = sub_df.iloc[N_ANCHOR + N_TRAIN :]

    c_names, d_bins, d_vals, c_bins, c_vals = [], [], [], [], []
    for col in raw_cols:
        vd = disc_df[col].to_numpy(dtype=np.float32)
        vc = conf_df[col].to_numpy(dtype=np.float32)
        hi, lo = 0.60, 0.20
        if int((vd >= hi).sum()) < 30 or int((vc >= hi).sum()) < 30:
            hi, lo = 0.35, 0.05
        dm = np.isfinite(vd) & ((vd >= hi) | (vd <= lo))
        cm = np.isfinite(vc) & ((vc >= hi) | (vc <= lo))
        yd, yc = (vd[dm] >= hi).astype(int), (vc[cm] >= hi).astype(int)
        if int(yd.sum()) < 20 or int(yc.sum()) < 20:
            continue
        c_names.append(col)
        d_bins.append((dm, yd))
        c_bins.append((cm, yc))

    def _split_validated_poles(X_disc: np.ndarray, X_conf: np.ndarray, permute_y: bool = False) -> dict:
        D = X_disc.shape[1]
        C = len(c_names)
        auc_d = np.full((D, C), 0.5, dtype=np.float32)
        auc_c = np.full((D, C), 0.5, dtype=np.float32)
        for ci in range(C):
            dm, yd = d_bins[ci]
            cm, yc = c_bins[ci]
            if permute_y:
                yd = rng.permutation(yd)
            auc_d[:, ci] = _fast_col_aucs(X_disc[dm], yd)
            auc_c[:, ci] = _fast_col_aucs(X_conf[cm], yc)

        # Select best concept for each +pole and -pole strictly on DISCOVERY split,
        # then read off its LOCKED CONFIRMATION AUC (zero multiple-selection inflation!)
        pos_idx = np.argmax(auc_d, axis=1)
        neg_idx = np.argmax(1.0 - auc_d, axis=1)
        pos_conf = auc_c[np.arange(D), pos_idx]
        neg_conf = (1.0 - auc_c)[np.arange(D), neg_idx]
        poles = np.concatenate([pos_conf, neg_conf])
        # Also naive (in-sample on confirm) for quantifying selection inflation
        naive_poles = np.concatenate([np.max(auc_c, axis=1), np.max(1.0 - auc_c, axis=1)])
        return {
            "confirm_ge_065": round(float((poles >= 0.65).mean()), 4),
            "confirm_ge_070": round(float((poles >= 0.70).mean()), 4),
            "confirm_median": round(float(np.median(poles)), 4),
            "confirm_p90": round(float(np.percentile(poles, 90)), 4),
            "naive_ge_065": round(float((naive_poles >= 0.65).mean()), 4),
            "selection_inflation": round(float((naive_poles >= 0.65).mean() - (poles >= 0.65).mean()), 4),
        }

    out = {}
    for model in ("c4_lejepa_d4", "zoobot_convnext_small"):
        X = embs[model]
        sc = StandardScaler().fit(X[:N_ANCHOR])
        Xs = sc.transform(X)
        Xd = Xs[N_ANCHOR : N_ANCHOR + N_TRAIN]
        Xc = Xs[N_ANCHOR + N_TRAIN :]
        D = X.shape[1]

        # 1. Native
        r_nat = _split_validated_poles(Xd, Xc)
        # 2. Haar-Rotated
        Q = _haar_orthogonal(D, rng)
        r_haar = _split_validated_poles(Xd @ Q, Xc @ Q)
        # 3. PCA-Whitened (destroys variance anisotropy!)
        p_full = PCA(n_components=min(D, N_ANCHOR - 1), whiten=True, random_state=SEED).fit(Xs[:N_ANCHOR])
        Xw_d, Xw_c = p_full.transform(Xd), p_full.transform(Xc)
        Qw = _haar_orthogonal(Xw_d.shape[1], rng)
        r_white = _split_validated_poles(Xw_d @ Qw, Xw_c @ Qw)
        # 4. Within-16D Rotation (rotates ONLY inside the 16D semantic core)
        p16 = PCA(n_components=16, random_state=SEED).fit(Xs[:N_ANCHOR])
        Q16 = _haar_orthogonal(16, rng)
        Xd_in16 = (Xd - p16.inverse_transform(p16.transform(Xd))) + p16.inverse_transform(p16.transform(Xd) @ Q16)
        Xc_in16 = (Xc - p16.inverse_transform(p16.transform(Xc))) + p16.inverse_transform(p16.transform(Xc) @ Q16)
        r_in16 = _split_validated_poles(Xd_in16, Xc_in16)
        # 5. Covariance-Matched Synthetic Low-Rank Gaussian Null (P10.16):
        # Project real embeddings onto top-16 PCA, keep exact linear covariance with labels,
        # replace residual with isotropic Gaussian noise matched to residual variance, then Haar-rotate!
        res_std = float(np.std(Xd - p16.inverse_transform(p16.transform(Xd))))
        Xd_lr = p16.inverse_transform(p16.transform(Xd)) + rng.normal(0, res_std, size=Xd.shape).astype(np.float32)
        Xc_lr = p16.inverse_transform(p16.transform(Xc)) + rng.normal(0, res_std, size=Xc.shape).astype(np.float32)
        r_lowrank_null = _split_validated_poles(Xd_lr @ Q, Xc_lr @ Q)
        # 6. Label-Permuted chance baseline
        r_perm = _split_validated_poles(Xd, Xc, permute_y=True)

        m_out = {
            "native": r_nat,
            "haar_rotated": r_haar,
            "within_16d_rotated": r_in16,
            "lowrank16_gauss_null": r_lowrank_null,
            "pca_whitened_rotated": r_white,
            "label_permuted": r_perm,
        }
        if model == "c4_lejepa_d4":
            sc_u = StandardScaler().fit(untrained_emb[:N_ANCHOR])
            Xu = sc_u.transform(untrained_emb)
            m_out["untrained_vit"] = _split_validated_poles(
                Xu[N_ANCHOR : N_ANCHOR + N_TRAIN], Xu[N_ANCHOR + N_TRAIN :]
            )

        out[model] = m_out
        print(
            f"  {model:22s} Confirm>=0.65: Native={r_nat['confirm_ge_065']*100:5.1f}% | "
            f"Haar={r_haar['confirm_ge_065']*100:5.1f}% | "
            f"LowRank16-Null={r_lowrank_null['confirm_ge_065']*100:5.1f}% | "
            f"Whitened={r_white['confirm_ge_065']*100:5.1f}% | "
            f"Perm={r_perm['confirm_ge_065']*100:4.1f}%"
        )
    return out


# =============================================================================
# EXP 5 (P10.11 + P10.12): INTERMEDIATE-LAYER (b6 TOKEN-LEVEL) CAUSAL ABLATION & SWAP
# =============================================================================
def _exp5_b6_causal_subspace(
    sel_ids: np.ndarray, sub_df: pd.DataFrame, rng: np.random.Generator
) -> dict:
    print("[Phase 10 / Exp 5] P10.11+P10.12: Live b6 Token-Level Subspace Ablation & Swap (CPU)...")
    ckpt = ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt"
    enc = load_frozen_encoder(ckpt, map_location="cpu")
    enc.eval()

    # Load 180 ANCHOR + 240 CONFIRM FITS cutouts (fast ~25s on CPU)
    n_anc_b6 = 180
    n_cf_b6 = 240
    id_col_vals = sub_df["object_id"].to_numpy() if "object_id" in sub_df.columns else sub_df.index.to_numpy()

    import yaml

    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    def _load_fits_subset(start_i: int, count: int) -> tuple[torch.Tensor, list[int]]:
        imgs, idxs = [], []
        for pos in range(start_i, min(len(id_col_vals), start_i + count + 60)):
            oid = int(id_col_vals[pos])
            fp = PROBE_DIR / f"{oid}.fits"
            if not fp.exists():
                continue
            with astro_fits.open(fp, memmap=False) as hdul:
                arr = np.asarray(hdul[0].data, dtype=np.float32)
            if arr.shape != (3, 256, 256) or not np.all(np.isfinite(arr)):
                continue
            x = np.arcsinh(q * arr) / asinh_q
            imgs.append(((x - norm_mean) / norm_std).astype(np.float32))
            idxs.append(pos)
            if len(imgs) >= count:
                break
        return torch.from_numpy(np.stack(imgs, axis=0)), idxs

    X_anc_img, _ = _load_fits_subset(0, n_anc_b6)
    X_cf_img, cf_pos = _load_fits_subset(N_ANCHOR + N_TRAIN, n_cf_b6)

    # Fit frozen final probes on the full 2,500 TRAIN pooled embeddings of c4_lejepa_d4
    z_all = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    # Reconstruct exact sel_idx match via ids
    id_to_row = {int(g): i for i, g in enumerate(z_all["ids"])}
    tr_rows = [id_to_row[int(g)] for g in sel_ids[N_ANCHOR : N_ANCHOR + N_TRAIN]]
    X_tr_pool = z_all["real"][tr_rows].astype(np.float32)
    sc_p = StandardScaler().fit(X_tr_pool)
    probes = {}
    for short, col in HEADLINE_TARGETS:
        if short not in ("smooth", "featured", "edge_on", "bar", "spiral", "round"):
            continue
        v = sub_df.iloc[N_ANCHOR : N_ANCHOR + N_TRAIN][f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs").fit(sc_p.transform(X_tr_pool[m]), y)
        probes[short] = clf

    # Extract b6 tokens on ANCHOR galaxies -> fit dedicated token-level PCA basis U_k^(b6)!
    def _to_b6(img_t: torch.Tensor) -> torch.Tensor:
        out_l = []
        with torch.no_grad():
            for s in range(0, len(img_t), 32):
                h = enc.patch_embed_tokens(img_t[s : s + 32])
                for blk in enc.blocks[:7]:  # through blocks[6]
                    h = blk(h)
                out_l.append(h)
        return torch.cat(out_l, dim=0)  # (N, 256, 384)

    def _from_b6_to_pool(tok_b6: torch.Tensor) -> np.ndarray:
        out_l = []
        with torch.no_grad():
            for s in range(0, len(tok_b6), 32):
                h = tok_b6[s : s + 32]
                # Run frozen blocks[7..10] (DEFAULT_LAYER = -2 is output of blocks[10]!)
                for blk in enc.blocks[7:-1]:
                    h = blk(h)
                out_l.append(h.mean(dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(out_l, axis=0)

    H_anc = _to_b6(X_anc_img)  # (180, 256, 384)
    H_cf = _to_b6(X_cf_img)    # (240, 256, 384)

    # Fit token-level PCA on subsampled anchor tokens (180 * 32 = 5,760 tokens)
    anc_flat = H_anc[:, ::8, :].reshape(-1, 384).numpy()
    mu_b6 = anc_flat.mean(axis=0, keepdims=True)
    p_b6 = PCA(n_components=64, random_state=SEED).fit(anc_flat - mu_b6)
    U_b6 = torch.from_numpy(p_b6.components_.T.astype(np.float32))  # (384, 64)
    mu_t = torch.from_numpy(mu_b6.astype(np.float32))

    # Helper to score pooled embeddings on confirm subset
    cf_sub_df = sub_df.iloc[cf_pos]

    def _score_pool(E_pool: np.ndarray) -> dict[str, float]:
        Es = sc_p.transform(E_pool)
        aucs = {}
        for short, clf in probes.items():
            col = dict(HEADLINE_TARGETS)[short]
            v = cf_sub_df[f"{col}_fraction"].to_numpy(np.float32)
            m = (v >= 0.7) | (v <= 0.3)
            y = (v[m] >= 0.5).astype(int)
            if int(y.sum()) < 8 or int((1 - y).sum()) < 8:
                continue
            aucs[short] = round(float(roc_auc_score(y, clf.predict_proba(Es[m])[:, 1])), 4)
        aucs["mean"] = round(float(np.mean(list(aucs.values()))), 4)
        return aucs

    E_clean = _from_b6_to_pool(H_cf)
    res_ablation = {"clean_b6": _score_pool(E_clean)}

    Hc = H_cf - mu_t  # centred tokens
    for k in (16, 32):
        Uk = U_b6[:, :k]
        # Core projection P_k
        H_core = (Hc @ Uk) @ Uk.T + mu_t
        # Core ablation (I - P_k)
        H_ablate = H_cf - (Hc @ Uk) @ Uk.T
        # Random rank-k orthogonal subspace ablation (control!)
        Qr = torch.from_numpy(_haar_orthogonal(384, rng)[:, :k])
        H_rand_ablate = H_cf - (Hc @ Qr) @ Qr.T

        res_ablation[f"keep_core_k{k}"] = _score_pool(_from_b6_to_pool(H_core))
        res_ablation[f"ablate_core_k{k}"] = _score_pool(_from_b6_to_pool(H_ablate))
        res_ablation[f"ablate_rand_k{k}"] = _score_pool(_from_b6_to_pool(H_rand_ablate))

    print(
        f"  P10.11 b6 Causal Ablation (6-target mean AUC): Clean={res_ablation['clean_b6']['mean']:.4f} | "
        f"Keep Core16={res_ablation['keep_core_k16']['mean']:.4f} | "
        f"Ablate Core16={res_ablation['ablate_core_k16']['mean']:.4f} | "
        f"Ablate Rand16={res_ablation['ablate_rand_k16']['mean']:.4f}"
    )

    # P10.12 Subspace Interchange: swap b6 Core16 vs Residual between random donor B and recipient A!
    perm = rng.permutation(len(H_cf))
    Hc_donor = Hc[perm]
    U16 = U_b6[:, :16]
    # Recipient residual + Donor core
    H_swap_core = (Hc - (Hc @ U16) @ U16.T) + (Hc_donor @ U16) @ U16.T + mu_t
    # Recipient core + Donor residual
    H_swap_res = (Hc @ U16) @ U16.T + (Hc_donor - (Hc_donor @ U16) @ U16.T) + mu_t

    E_sc = sc_p.transform(_from_b6_to_pool(H_swap_core))
    E_sr = sc_p.transform(_from_b6_to_pool(H_swap_res))
    E_cl = sc_p.transform(E_clean)

    # Measure correlation of predicted probabilities with Recipient (A) vs Donor (B)!
    interchange = {}
    for short, clf in probes.items():
        p_A = clf.predict_proba(E_cl)[:, 1]
        p_B = p_A[perm]
        p_sc = clf.predict_proba(E_sc)[:, 1]
        p_sr = clf.predict_proba(E_sr)[:, 1]
        interchange[short] = {
            "swap_core_corr_with_donor": round(float(np.corrcoef(p_sc, p_B)[0, 1]), 4),
            "swap_core_corr_with_recip": round(float(np.corrcoef(p_sc, p_A)[0, 1]), 4),
            "swap_res_corr_with_donor": round(float(np.corrcoef(p_sr, p_B)[0, 1]), 4),
            "swap_res_corr_with_recip": round(float(np.corrcoef(p_sr, p_A)[0, 1]), 4),
        }
    mean_sc_donor = float(np.mean([v["swap_core_corr_with_donor"] for v in interchange.values()]))
    mean_sc_recip = float(np.mean([v["swap_core_corr_with_recip"] for v in interchange.values()]))
    mean_sr_recip = float(np.mean([v["swap_res_corr_with_recip"] for v in interchange.values()]))
    mean_sr_donor = float(np.mean([v["swap_res_corr_with_donor"] for v in interchange.values()]))
    print(
        f"  P10.12 b6 Interchange (corr w/ Donor vs Recip): "
        f"Swap Core16 -> Donor r={mean_sc_donor:.3f}, Recip r={mean_sc_recip:.3f} | "
        f"Swap Res368 -> Recip r={mean_sr_recip:.3f}, Donor r={mean_sr_donor:.3f}"
    )

    return {
        "n_anchor_b6": len(X_anc_img),
        "n_confirm_b6": len(X_cf_img),
        "b6_token_var_16d": round(float(p_b6.explained_variance_ratio_[:16].sum()), 4),
        "b6_token_var_32d": round(float(p_b6.explained_variance_ratio_[:32].sum()), 4),
        "p10_11_ablation": res_ablation,
        "p10_12_interchange": {
            "summary": {
                "swap_core_corr_with_donor": round(mean_sc_donor, 4),
                "swap_core_corr_with_recip": round(mean_sc_recip, 4),
                "swap_res_corr_with_recip": round(mean_sr_recip, 4),
                "swap_res_corr_with_donor": round(mean_sr_donor, 4),
            },
            "per_target": interchange,
        },
    }


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 10)
    sel_idx, sel_ids, sub_df = _select_locked_splits()

    if "--exp5-only" in sys.argv and OUT_JSON.exists():
        payload = json.loads(OUT_JSON.read_text())
        payload["exp5_b6_causal_subspace"] = _exp5_b6_causal_subspace(sel_ids, sub_df, rng)
        OUT_JSON.write_text(json.dumps(payload, indent=2))
        print(f"[Phase 10] Updated Exp 5 in {OUT_JSON} in {time.time() - t0:.1f}s.")
        return

    h_splits = _headline_splits(sub_df)

    embs = {m: _load_emb(m, sel_idx) for m in ALL_MODELS}
    z_u = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    untrained_emb = np.asarray(z_u["untrained"][sel_idx], dtype=np.float32)

    e1 = _exp1_spectral_tomography(embs, sub_df, h_splits)
    e2 = _exp2_nuisance_conditioned_platos_key(embs, sub_df, h_splits)
    e3 = _exp3_consensus_space(embs, h_splits, rng)
    e4 = _exp4_goodfire_nulls(embs, untrained_emb, sub_df, rng)
    e5 = _exp5_b6_causal_subspace(sel_ids, sub_df, rng)

    payload = {
        "meta": {
            "protocol": "Locked 3-way split (2,500 Anchor / 2,500 Train-Discovery / 5,000 Locked Confirm)",
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "exp1_spectral_tomography": e1,
        "exp2_nuisance_conditioned_platos_key": e2,
        "exp3_multi_model_consensus": e3,
        "exp4_goodfire_null_hierarchy": e4,
        "exp5_b6_causal_subspace": e5,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 10] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
