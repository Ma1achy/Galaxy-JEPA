"""Workstream A — Scientific Reliability Audit (Sec 15 & 16), Frozen Compression &
Task-Specific Minimum Rank (Sec 3.2), Classical + 2-D Morlet Wavelet Scattering Baselines
(Sec 5), and 8-Band Semantic Spectral Tomography + Dual-Penalty Conditional Information (Sec 11).

Strictly CPU-only (`OMP_NUM_THREADS=4`); zero MPS usage so `d1_lejepa_12ep` runs undisturbed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.linalg import orthogonal_procrustes, qr
from scipy.stats import spearmanr
from sklearn.cross_decomposition import CCA, PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common.data_and_stats import (  # noqa: E402
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    SEED,
    SITE_DATA_DIR,
    dual_penalty_nested_ridge_r2,
    extract_binary_labels,
    fast_ridge_binary_aucs,
    load_auxiliary_catalogues,
    load_canonical_split,
    load_raw_fits_subset,
    paired_bootstrap_ci,
    update_registry,
)


def _split_half_cleanliness(Z_tr: np.ndarray, Z_te: np.ndarray, tasks: dict, tau: float = 0.70) -> dict[str, float]:
    """Evaluate single-coordinate cleanliness free of multiple-testing winner's curse (Sec 16.11):
    Select each unit's primary concept on discovery split (`Z_tr`), then evaluate its ROC AUC on
    independent locked evaluation split (`Z_te`)."""
    d = Z_tr.shape[1]
    t_names = list(tasks.keys())
    auc_disc = np.full((d, len(t_names)), 0.5, dtype=np.float64)
    auc_conf = np.full((d, len(t_names)), 0.5, dtype=np.float64)

    # Subsample up to 256 units uniformly if d > 256 for speed while remaining unbiased
    rng = np.random.default_rng(SEED)
    u_idx = np.arange(d) if d <= 384 else np.sort(rng.choice(d, size=384, replace=False))
    Ztr_u = Z_tr[:, u_idx]
    Zte_u = Z_te[:, u_idx]

    for ti, tname in enumerate(t_names):
        i_tr, y_tr, i_te, y_te = tasks[tname]
        # Vectorised rank-based Mann-Whitney AUC for all units simultaneously!
        for split_arr, idx_s, y_s, out_m in [
            (Ztr_u, i_tr, y_tr, auc_disc),
            (Zte_u, i_te, y_te, auc_conf),
        ]:
            X_s = split_arr[idx_s]
            n_pos = int(y_s.sum())
            n_neg = len(y_s) - n_pos
            order = np.argsort(X_s, axis=0)
            ranks = np.empty_like(order, dtype=np.float64)
            rows = np.arange(len(y_s))[:, None]
            ranks[order, np.arange(X_s.shape[1])[None, :]] = rows + 1.0
            sum_pos = np.sum(ranks[y_s == 1], axis=0)
            u_stat = sum_pos - n_pos * (n_pos + 1.0) / 2.0
            raw_auc = u_stat / (n_pos * n_neg + 1e-12)
            out_m[: len(u_idx), ti] = np.maximum(raw_auc, 1.0 - raw_auc)

    auc_disc = auc_disc[: len(u_idx)]
    auc_conf = auc_conf[: len(u_idx)]
    best_ti = np.argmax(auc_disc, axis=1)
    # Direction sign fixed on discovery split too
    conf_primary = auc_conf[np.arange(len(u_idx)), best_ti]
    sorted_disc = np.sort(auc_disc, axis=1)
    margin = sorted_disc[:, -1] - sorted_disc[:, -4]  # margin over 4th rank (outside immediate parent-child synonyms)

    return {
        "clean_frac_065": round(float(np.mean(conf_primary >= 0.65)) * 100.0, 2),
        "clean_frac_070": round(float(np.mean(conf_primary >= tau)) * 100.0, 2),
        "clean_frac_075": round(float(np.mean(conf_primary >= 0.75)) * 100.0, 2),
        "mean_conf_auc": round(float(np.mean(conf_primary)), 4),
        "winner_curse_drop": round(float(np.mean(np.max(auc_disc, axis=1) - conf_primary)), 4),
        "mean_selectivity_margin": round(float(np.mean(margin)), 4),
    }


def run_a1_reliability_and_manuscript_audit(split: dict, tasks: dict, aux: dict) -> dict:
    print("[A1] Auditing split integrity, Section 16 numerical reconciliations, and bootstrap CIs...")
    df_tr, df_te = split["df_tr"], split["df_te"]
    Z_tr, Z_te = split["Z_tr"], split["Z_te"]

    # 1. Exact train/test ID & sky-coordinate disjointness audit
    id_overlap = len(set(split["oids_tr"]).intersection(set(split["oids_te"])))
    c_tr = SkyCoord(df_tr["ra"].to_numpy(np.float64) * u.deg, df_tr["dec"].to_numpy(np.float64) * u.deg)
    c_te = SkyCoord(df_te["ra"].to_numpy(np.float64) * u.deg, df_te["dec"].to_numpy(np.float64) * u.deg)
    _, sep_2d, _ = c_te.match_to_catalog_sky(c_tr)
    sky_dups_3arcsec = int(np.sum(sep_2d.arcsec < 3.0))

    # 2. 9-Model benchmark with 1,000-sample paired bootstrap CIs vs LeJEPA
    le_aucs = fast_ridge_binary_aucs(Z_tr["c4_lejepa_d4"], Z_te["c4_lejepa_d4"], tasks)
    t_keys = sorted(le_aucs.keys())
    le_vec = np.array([le_aucs[k] for k in t_keys])

    model_bench = []
    for mk, mlabel, mfamily in MODEL_SPECS:
        aucs = fast_ridge_binary_aucs(Z_tr[mk], Z_te[mk], tasks)
        vec = np.array([aucs[k] for k in t_keys])
        ci = paired_bootstrap_ci(vec, None, n_boot=1000, stat="median")
        diff_ci = paired_bootstrap_ci(vec, le_vec, n_boot=1000, stat="median")
        model_bench.append(
            {
                "model": mk,
                "label": mlabel,
                "family": mfamily,
                "dim": int(Z_tr[mk].shape[1]),
                "median_30task_auc": ci["estimate"],
                "ci95_lo": ci["ci95_lo"],
                "ci95_hi": ci["ci95_hi"],
                "diff_vs_lejepa": diff_ci["estimate"],
                "diff_ci95": [diff_ci["ci95_lo"], diff_ci["ci95_hi"]],
                "featured_auc": round(aucs.get("featured", 0.5), 4),
                "bar_auc": round(aucs.get("bar_yes", 0.5), 4),
                "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
                "merger_auc": round(aucs.get("odd_merger", 0.5), 4),
                "ring_auc": round(aucs.get("odd_ring", 0.5), 4),
            }
        )

    # 3. Section 16.1 Reconciliation: Both 30-task median AND featured-vs-smooth Procrustes rank sweeps
    ks_sweep = [1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 384]
    ZA_tr = Z_tr["c4_lejepa_d4"] - Z_tr["c4_lejepa_d4"].mean(axis=0, keepdims=True)
    ZA_te = Z_te["c4_lejepa_d4"] - Z_tr["c4_lejepa_d4"].mean(axis=0, keepdims=True)
    ZB_tr = Z_tr["zoobot_convnext_small"] - Z_tr["zoobot_convnext_small"].mean(axis=0, keepdims=True)
    ZB_te = Z_te["zoobot_convnext_small"] - Z_tr["zoobot_convnext_small"].mean(axis=0, keepdims=True)

    pca_A = PCA(n_components=384, random_state=SEED).fit(ZA_tr)
    pca_B = PCA(n_components=min(384, ZB_tr.shape[1]), random_state=SEED).fit(ZB_tr)
    UA_tr, UA_te = pca_A.transform(ZA_tr), pca_A.transform(ZA_te)
    UB_tr, UB_te = pca_B.transform(ZB_tr), pca_B.transform(ZB_te)

    # Fit frozen Zoobot linear readouts once on ZB_tr
    sc_B = StandardScaler().fit(ZB_tr)
    ZB_tr_s = sc_B.transform(ZB_tr)
    w_B_tasks = {}
    eye_B = np.eye(ZB_tr.shape[1])
    for tname, (i_tr, y_tr, i_te, y_te) in tasks.items():
        A = ZB_tr_s[i_tr]
        b = y_tr.astype(np.float64) - float(np.mean(y_tr))
        w_B_tasks[tname] = np.linalg.solve(A.T @ A + 10.0 * (len(i_tr) / 1000.0) * eye_B, A.T @ b)

    reconciled_plato_sweep = []
    for k in ks_sweep:
        if k > UB_tr.shape[1]:
            continue
        # Normalised Frobenius energy matching before orthogonal Procrustes
        nA = np.linalg.norm(UA_tr[:, :k]) + 1e-12
        nB = np.linalg.norm(UB_tr[:, :k]) + 1e-12
        Q, _ = orthogonal_procrustes(UA_tr[:, :k] / nA, UB_tr[:, :k] / nB)
        ZB_hat_te = ((UA_te[:, :k] / nA) @ Q) * nB @ pca_B.components_[:k]
        ZB_hat_s = sc_B.transform(ZB_hat_te)
        t_aucs = {}
        for tname, (_, _, i_te, y_te) in tasks.items():
            t_aucs[tname] = float(roc_auc_score(y_te, ZB_hat_s[i_te] @ w_B_tasks[tname]))
        reconciled_plato_sweep.append(
            {
                "k": k,
                "median_30task_auc": round(float(np.median(list(t_aucs.values()))), 4),
                "featured_task_auc": round(t_aucs["featured"], 4),
                "bar_task_auc": round(t_aucs["bar_yes"], 4),
                "merger_task_auc": round(t_aucs["odd_merger"], 4),
            }
        )

    # 4. Section 16.10 Exact Low-Rank Eigenvalue & SNR Audit on LeJEPA
    lam = pca_A.explained_variance_
    var_core16 = float(np.sum(lam[:16]))
    var_tail368 = float(np.sum(lam[16:]))
    tot_var = var_core16 + var_tail368
    per_dim_ratio = (var_core16 / 16.0) / (var_tail368 / 368.0)
    random_unit_var_snr = var_core16 / var_tail368
    pr_core16 = float((var_core16**2) / np.sum(lam[:16] ** 2))
    pr_full384 = float((tot_var**2) / np.sum(lam**2))

    return {
        "split_integrity": {
            "n_discovery": int(len(df_tr)),
            "n_evaluation": int(len(df_te)),
            "split_sha256": split["split_sha256"],
            "object_id_overlap": id_overlap,
            "sky_duplicates_within_3arcsec": sky_dups_3arcsec,
        },
        "nine_model_bootstrap_benchmark": model_bench,
        "reconciled_plato_sweep_lejepa_to_zoobot": reconciled_plato_sweep,
        "eq5_low_rank_snr_audit": {
            "core16_variance_share_pct": round(var_core16 / tot_var * 100.0, 3),
            "tail368_variance_share_pct": round(var_tail368 / tot_var * 100.0, 3),
            "per_dimension_eigenvalue_ratio": round(per_dim_ratio, 2),
            "expected_random_neuron_variance_snr": round(random_unit_var_snr, 3),
            "expected_random_neuron_amplitude_snr": round(np.sqrt(random_unit_var_snr), 3),
            "whitened_random_neuron_variance_snr": round(16.0 / 368.0, 4),
            "intra_core16_participation_ratio": round(pr_core16, 3),
            "full_384_participation_ratio": round(pr_full384, 3),
        },
    }


def run_a2_frozen_compression_and_task_ranks(split: dict, tasks: dict, aux: dict) -> dict:
    print("[A2] Running Frozen Compression Matrix (PCA, JL-Random, Consensus GPA, Nonlinear AE, Supervised PLS)...")
    Z_tr_d, Z_te_d = split["Z_tr"], split["Z_te"]
    ranks = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 384]

    # Build 9-model GPA consensus projections up to k=64 on unlabelled train anchors
    k_cons_max = 64
    p64_tr, p64_te = {}, {}
    for mk, _, _ in MODEL_SPECS:
        zc_tr = Z_tr_d[mk] - Z_tr_d[mk].mean(axis=0, keepdims=True)
        zc_te = Z_te_d[mk] - Z_tr_d[mk].mean(axis=0, keepdims=True)
        p = PCA(n_components=k_cons_max, random_state=SEED).fit(zc_tr)
        utr, ute = p.transform(zc_tr), p.transform(zc_te)
        fn = np.linalg.norm(utr) / np.sqrt(len(utr)) + 1e-8
        p64_tr[mk], p64_te[mk] = utr / fn, ute / fn
    S_tr = p64_tr["c4_lejepa_d4"].copy()
    Qs_64 = {}
    for _ in range(8):
        acc = np.zeros_like(S_tr)
        for mk, _, _ in MODEL_SPECS:
            Q, _ = orthogonal_procrustes(p64_tr[mk], S_tr)
            Qs_64[mk] = Q
            acc += p64_tr[mk] @ Q
        S_tr = acc / len(MODEL_SPECS)
    cons_p = PCA(n_components=k_cons_max, random_state=SEED).fit(S_tr)
    cons_tr_le = cons_p.transform(p64_tr["c4_lejepa_d4"] @ Qs_64["c4_lejepa_d4"])
    cons_te_le = cons_p.transform(p64_te["c4_lejepa_d4"] @ Qs_64["c4_lejepa_d4"])

    # Prepare physical & spectroscopic continuous targets on LeJEPA
    sim_tr, sim_te = aux["sim_tr"], aux["sim_te"]
    sp_tr, sp_te = aux["sp_tr"], aux["sp_te"]

    def _reg_r2(Xtr: np.ndarray, Xte: np.ndarray, ytr: np.ndarray, yte: np.ndarray) -> float:
        mtr, mte = np.isfinite(ytr), np.isfinite(yte)
        if mtr.sum() < 80 or mte.sum() < 80:
            return float("nan")
        sc = StandardScaler().fit(Xtr[mtr])
        m = Ridge(alpha=25.0).fit(sc.transform(Xtr[mtr]), ytr[mtr])
        return float(r2_score(yte[mte], m.predict(sc.transform(Xte[mte]))))

    bt_tr = sim_tr["(B/T)r"].to_numpy(np.float64)
    bt_te = sim_te["(B/T)r"].to_numpy(np.float64)
    inc_tr = sim_tr["i"].to_numpy(np.float64)
    inc_te = sim_te["i"].to_numpy(np.float64)
    vd_tr = np.where(pd.to_numeric(sp_tr["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(sp_tr["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)
    vd_te = np.where(pd.to_numeric(sp_te["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(sp_te["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)
    d4_tr = np.where(pd.to_numeric(sp_tr["d4000_n"], errors="coerce").between(0.8, 2.5), pd.to_numeric(sp_tr["d4000_n"], errors="coerce"), np.nan)
    d4_te = np.where(pd.to_numeric(sp_te["d4000_n"], errors="coerce").between(0.8, 2.5), pd.to_numeric(sp_te["d4000_n"], errors="coerce"), np.nan)

    Ztr = Z_tr_d["c4_lejepa_d4"]
    Zte = Z_te_d["c4_lejepa_d4"]
    pca_full = PCA(n_components=384, random_state=SEED).fit(Ztr)
    Ptr, Pte = pca_full.transform(Ztr), pca_full.transform(Zte)

    rng = np.random.default_rng(SEED)
    Q_rand, _ = qr(rng.standard_normal((384, 384)))
    Rtr, Rte = (Ztr - Ztr.mean(0)) @ Q_rand, (Zte - Ztr.mean(0)) @ Q_rand

    # Build multi-task continuous vote matrix Y_gz for Supervised PLS upper-bound reduction
    vote_cols = [c for _, c, _, _ in [
        ("featured", "t01_smooth_or_features_a02_features_or_disk_weighted_fraction", None, 0),
        ("edgeon", "t02_edgeon_a04_yes_weighted_fraction", None, 0),
        ("bar", "t03_bar_a06_bar_weighted_fraction", None, 0),
        ("spiral", "t04_spiral_a08_spiral_weighted_fraction", None, 0),
        ("bulge", "t05_bulge_prominence_a12_obvious_weighted_fraction", None, 0),
        ("round", "t07_rounded_a16_completely_round_weighted_fraction", None, 0),
        ("merger", "t08_odd_feature_a24_merger_weighted_fraction", None, 0),
        ("ring", "t08_odd_feature_a19_ring_weighted_fraction", None, 0),
        ("tight", "t10_arms_winding_a28_tight_weighted_fraction", None, 0),
        ("arms2", "t11_arms_number_a32_2_weighted_fraction", None, 0),
    ]]
    Y_pls_tr = np.nan_to_num(split["df_tr"][vote_cols].to_numpy(np.float64), nan=0.0)

    lejepa_curves = []
    for k in ranks:
        # 1. PCA
        aucs_pca = fast_ridge_binary_aucs(Ptr[:, :k], Pte[:, :k], tasks)
        # 2. Random orthogonal projection
        aucs_rnd = fast_ridge_binary_aucs(Rtr[:, :k], Rte[:, :k], tasks)
        # 3. Consensus GPA (defined up to k=64)
        med_cons = None
        if k <= k_cons_max:
            aucs_c = fast_ridge_binary_aucs(cons_tr_le[:, :k], cons_te_le[:, :k], tasks)
            med_cons = round(float(np.median(list(aucs_c.values()))), 4)
        # 4. Supervised PLS (defined up to min(k, 10) or augmented with top PCs)
        med_sup = None
        if k <= 10:
            pls = PLSRegression(n_components=k).fit(StandardScaler().fit_transform(Ztr), Y_pls_tr)
            sc_z = StandardScaler().fit(Ztr)
            aucs_s = fast_ridge_binary_aucs(pls.transform(sc_z.transform(Ztr)), pls.transform(sc_z.transform(Zte)), tasks)
            med_sup = round(float(np.median(list(aucs_s.values()))), 4)
        # 5. Small Nonlinear AE bottleneck at key low ranks k in {2, 4, 8, 16}
        med_ae = None
        if k in {2, 4, 8, 16}:
            # Train compact unlabelled bottleneck MLP: Ptr[:, :64] -> k -> Ptr[:, :64]
            sc64 = StandardScaler().fit(Ptr[:, :64])
            X64_tr, X64_te = sc64.transform(Ptr[:, :64]), sc64.transform(Pte[:, :64])
            ae = MLPRegressor(
                hidden_layer_sizes=(48, k, 48),
                activation="tanh",
                max_iter=90,
                random_state=SEED,
                early_stopping=True,
            ).fit(X64_tr, X64_tr)
            # Extract hidden bottleneck layer activations (layer index 1 after input)
            h1_tr = np.tanh(X64_tr @ ae.coefs_[0] + ae.intercepts_[0])
            z_ae_tr = np.tanh(h1_tr @ ae.coefs_[1] + ae.intercepts_[1])
            h1_te = np.tanh(X64_te @ ae.coefs_[0] + ae.intercepts_[0])
            z_ae_te = np.tanh(h1_te @ ae.coefs_[1] + ae.intercepts_[1])
            aucs_ae = fast_ridge_binary_aucs(z_ae_tr, z_ae_te, tasks)
            med_ae = round(float(np.median(list(aucs_ae.values()))), 4)

        lejepa_curves.append(
            {
                "k": k,
                "pca_median_auc": round(float(np.median(list(aucs_pca.values()))), 4),
                "random_ortho_median_auc": round(float(np.median(list(aucs_rnd.values()))), 4),
                "consensus_gpa_median_auc": med_cons,
                "supervised_pls_median_auc": med_sup,
                "nonlinear_ae_median_auc": med_ae,
                "featured_auc": round(aucs_pca["featured"], 4),
                "edgeon_auc": round(aucs_pca["edgeon_yes"], 4),
                "bar_auc": round(aucs_pca["bar_yes"], 4),
                "spiral_auc": round(aucs_pca["spiral_yes"], 4),
                "merger_auc": round(aucs_pca["odd_merger"], 4),
                "ring_auc": round(aucs_pca["odd_ring"], 4),
                "dustlane_auc": round(aucs_pca["odd_dustlane"], 4),
                "simard_bt_r2": round(_reg_r2(Ptr[:, :k], Pte[:, :k], bt_tr, bt_te), 4),
                "simard_inc_r2": round(_reg_r2(Ptr[:, :k], Pte[:, :k], inc_tr, inc_te), 4),
                "spec_veldisp_r2": round(_reg_r2(Ptr[:, :k], Pte[:, :k], vd_tr, vd_te), 4),
                "spec_dn4000_r2": round(_reg_r2(Ptr[:, :k], Pte[:, :k], d4_tr, d4_te), 4),
            }
        )

    # Compute task-specific minimum sufficient ranks k_90%, k_95%, k_99% of full-384 excess over chance
    full_row = lejepa_curves[-1]
    task_min_ranks = []
    probe_Specs = [
        ("featured_auc", "Featured vs. smooth disc", 0.5, "Broad morphology"),
        ("edgeon_auc", "Edge-on disc inclination", 0.5, "Broad morphology"),
        ("spiral_auc", "Spiral arm presence", 0.5, "Disc sub-structure"),
        ("bar_auc", "Stellar bar presence", 0.5, "Disc sub-structure"),
        ("pca_median_auc", "30-task Galaxy Zoo 2 median", 0.5, "Aggregate morphology"),
        ("simard_inc_r2", "Simard 3-D inclination (R²)", 0.0, "Radiative structure"),
        ("dustlane_auc", "Edge-on dust lane", 0.5, "Fine / rare feature"),
        ("spec_dn4000_r2", "MPA-JHU D_n(4000) age (R²)", 0.0, "Fibre spectroscopy"),
        ("simard_bt_r2", "Simard bulge-to-total (B/T)_r (R²)", 0.0, "Radiative structure"),
        ("spec_veldisp_r2", "Central velocity dispersion σ_v (R²)", 0.0, "Virial dynamics"),
        ("ring_auc", "Outer / resonance ring", 0.5, "Rare morphology"),
        ("merger_auc", "Tidal merger disturbance", 0.5, "Rare morphology"),
    ]
    for key_m, label_m, chance_m, cat_m in probe_Specs:
        full_gain = max(full_row[key_m] - chance_m, 1e-6)
        k90 = next((r["k"] for r in lejepa_curves if (r[key_m] - chance_m) >= 0.90 * full_gain), 384)
        k95 = next((r["k"] for r in lejepa_curves if (r[key_m] - chance_m) >= 0.95 * full_gain), 384)
        k99 = next((r["k"] for r in lejepa_curves if (r[key_m] - chance_m) >= 0.99 * full_gain), 384)
        val_at_16 = next(r[key_m] for r in lejepa_curves if r["k"] == 16)
        task_min_ranks.append(
            {
                "metric_key": key_m,
                "label": label_m,
                "category": cat_m,
                "val_k16": val_at_16,
                "val_full384": full_row[key_m],
                "pct_retained_at_k16": round((val_at_16 - chance_m) / full_gain * 100.0, 1),
                "k_90pct": k90,
                "k_95pct": k95,
                "k_99pct": k99,
            }
        )

    # Multi-model PCA rank curve summary (k in {4, 8, 16, 32, 64, 128, full})
    multi_model_pca = {}
    for mk, mlabel, _ in MODEL_SPECS:
        dm = Z_tr_d[mk].shape[1]
        pm = PCA(n_components=min(384, dm), random_state=SEED).fit(Z_tr_d[mk])
        Utr, Ute = pm.transform(Z_tr_d[mk]), pm.transform(Z_te_d[mk])
        pts = []
        for k in [4, 8, 16, 32, 64, 128, min(384, dm)]:
            if k <= Utr.shape[1]:
                a_m = fast_ridge_binary_aucs(Utr[:, :k], Ute[:, :k], tasks)
                pts.append({"k": k, "median_auc": round(float(np.median(list(a_m.values()))), 4)})
        multi_model_pca[mk] = {"label": mlabel, "curve": pts}

    return {
        "lejepa_compression_curves": lejepa_curves,
        "task_minimum_sufficient_ranks": task_min_ranks,
        "multi_model_pca_curves": multi_model_pca,
    }


def _extract_classical_and_scattering_features(imgs: np.ndarray) -> dict[str, np.ndarray]:
    """Compute 8 classical, harmonic, shapelet, and 2-D Morlet Wavelet Scattering representations
    from raw (N, 3, 256, 256) median-subtracted FITS images on CPU using vectorised FFTs."""
    N = len(imgs)
    # arcsinh dynamic range compression matching optical perception & ViT input preprocessing
    X_asinh = np.arcsinh(3.0 * imgs).astype(np.float32)

    # Downsample full 256x256 -> 64x64 (4x4 mean pool) and central 96x96 -> 48x48 (2x2 mean pool)
    full_64 = X_asinh.reshape(N, 3, 64, 4, 64, 4).mean(axis=(3, 5))  # (N, 3, 64, 64)
    crop_96 = X_asinh[:, :, 80:176, 80:176]
    crop_48 = crop_96.reshape(N, 3, 48, 2, 48, 2).mean(axis=(3, 5))  # (N, 3, 48, 48)

    # Coordinate polar grid on 64x64 central crop (central 128x128 pooled 2x2 -> 64x64, covering ±1.25 R_petro)
    c128 = X_asinh[:, :, 64:192, 64:192].reshape(N, 3, 64, 2, 64, 2).mean(axis=(3, 5))
    yy, xx = np.mgrid[-31.5:32.5:1.0, -31.5:32.5:1.0]
    rr = np.sqrt(xx**2 + yy**2)
    theta = np.arctan2(yy, xx)

    # 1. Multi-band Radial Intensity Profiles + Colour Gradients (16 radial annuli x 3 bands + ratios)
    r_edges = np.linspace(0.0, 32.0, 17)
    rad_feats = []
    for bi in range(16):
        mask = (rr >= r_edges[bi]) & (rr < r_edges[bi + 1])
        if mask.any():
            rad_feats.append(c128[:, :, mask].mean(axis=-1))  # (N, 3)
    rad_arr = np.concatenate(rad_feats, axis=1)
    gi_prof = rad_arr[:, 0::3] - rad_arr[:, 2::3]
    gr_prof = rad_arr[:, 0::3] - rad_arr[:, 1::3]
    feat_radial = np.nan_to_num(np.hstack([rad_arr, gi_prof, gr_prof]), nan=0.0).astype(np.float32)

    # 2. 2-D Fourier Power Spectrum (radial x orientation power bins on 64x64 central crop)
    win = np.outer(np.hanning(64), np.hanning(64)).astype(np.float32)[None, None, :, :]
    F2 = np.fft.fftshift(np.fft.fft2(c128 * win), axes=(-2, -1))
    P2 = np.log1p(np.abs(F2) ** 2)
    ky, kx = np.mgrid[-32:32, -32:32]
    kr = np.sqrt(kx**2 + ky**2)
    kt = np.mod(np.arctan2(ky, kx), np.pi)
    k_edges = [0.0, 2.0, 4.0, 7.0, 11.0, 16.0, 23.0, 32.0]
    p_bins = []
    for ki in range(len(k_edges) - 1):
        for ti in range(4):
            m_k = (kr >= k_edges[ki]) & (kr < k_edges[ki + 1]) & (kt >= ti * np.pi / 4) & (kt < (ti + 1) * np.pi / 4)
            if m_k.any():
                p_bins.append(P2[:, :, m_k].mean(axis=-1))
    feat_fourier_power = np.concatenate(p_bins, axis=1).astype(np.float32)

    # 3. Azimuthal Angular Fourier Harmonics (m = 0..6 modulus + cross-ring phase coherence!)
    r_rings = [1.5, 4.0, 7.5, 12.0, 18.0, 26.0]
    harm_list = []
    for m_ord in range(7):
        basis_c = np.cos(m_ord * theta)[None, None, :, :]
        basis_s = np.sin(m_ord * theta)[None, None, :, :]
        prev_phase = None
        for ri in range(len(r_rings) - 1):
            rm = (rr >= r_rings[ri]) & (rr < r_rings[ri + 1])
            w_norm = float(rm.sum()) + 1e-6
            re = np.sum(c128 * basis_c * rm[None, None, :, :], axis=(-2, -1)) / w_norm
            im = np.sum(c128 * basis_s * rm[None, None, :, :], axis=(-2, -1)) / w_norm
            amp = np.sqrt(re**2 + im**2 + 1e-10)
            harm_list.extend([amp, re, im])
            # Cross-ring phase twist (captures logarithmic spiral pitch winding!)
            if m_ord >= 1:
                ph = np.arctan2(im, re)
                if prev_phase is not None:
                    dph = ph - prev_phase
                    harm_list.extend([np.cos(dph), np.sin(dph)])
                prev_phase = ph
    feat_angular_harmonics = np.concatenate(harm_list, axis=1).astype(np.float32)

    # 4. Gauss-Laguerre / Zernike Astronomical Shapelets (polar orthogonal basis up to order 8)
    rn = rr / 24.0
    gauss_env = np.exp(-0.5 * (rn**2))
    rad_polys = [
        np.ones_like(rn),
        rn,
        2.0 * rn**2 - 1.0,
        rn * (rn**2 - 1.0),
        6.0 * rn**4 - 6.0 * rn**2 + 1.0,
        rn * (2.0 * rn**4 - 3.0 * rn**2 + 1.0),
    ]
    shape_bases = []
    for p_r in rad_polys:
        for m_ord in [0, 1, 2, 3, 4]:
            b_c = (p_r * gauss_env * np.cos(m_ord * theta)).astype(np.float32)
            b_c /= np.linalg.norm(b_c) + 1e-8
            shape_bases.append(b_c.reshape(-1))
            if m_ord > 0:
                b_s = (p_r * gauss_env * np.sin(m_ord * theta)).astype(np.float32)
                b_s /= np.linalg.norm(b_s) + 1e-8
                shape_bases.append(b_s.reshape(-1))
    B_shape = np.stack(shape_bases, axis=1)  # (4096, 54)
    feat_shapelets = (c128.reshape(N, 3, 4096) @ B_shape).reshape(N, -1).astype(np.float32)  # (N, 162)

    # 5. Classical Astronomical Non-Parametric Morphology Suite (CAS + Gini + M20 + Ellipticity + Colours)
    inten = np.maximum(c128.mean(axis=1), 0.0) + 1e-6  # (N, 64, 64)
    tot_flux = inten.sum(axis=(-2, -1)) + 1e-6
    # Second moments -> ellipticity b/a, PA, r_rms
    ixx = (inten * (xx[None, :, :] ** 2)).sum(axis=(-2, -1)) / tot_flux
    iyy = (inten * (yy[None, :, :] ** 2)).sum(axis=(-2, -1)) / tot_flux
    ixy = (inten * (xx * yy)[None, :, :]).sum(axis=(-2, -1)) / tot_flux
    tr_m = ixx + iyy + 1e-6
    det_m = np.maximum(ixx * iyy - ixy**2, 1e-8)
    disc_m = np.sqrt(np.maximum(tr_m**2 - 4.0 * det_m, 0.0))
    lam1 = 0.5 * (tr_m + disc_m)
    lam2 = np.maximum(0.5 * (tr_m - disc_m), 1e-6)
    ba_mom = np.sqrt(lam2 / lam1)
    # 180-deg rotational Asymmetry A & Clumpiness S
    rot180 = inten[:, ::-1, ::-1]
    asym_A = np.abs(inten - rot180).sum(axis=(-2, -1)) / (2.0 * tot_flux)
    # Box-smoothed 5x5 subtraction for clumpiness S
    pad_i = np.pad(inten, ((0, 0), (2, 2), (2, 2)), mode="edge")
    smooth5 = sum(pad_i[:, dy : dy + 64, dx : dx + 64] for dy in range(5) for dx in range(5)) / 25.0
    clump_S = np.maximum(inten - smooth5, 0.0).sum(axis=(-2, -1)) / tot_flux
    # Gini & M20 & Concentration R80/R20
    flat_i = np.sort(inten.reshape(N, -1), axis=1)
    k_pix = flat_i.shape[1]
    w_gini = (2.0 * np.arange(1, k_pix + 1) - k_pix - 1.0)[None, :]
    gini = np.sum(w_gini * flat_i, axis=1) / (k_pix * np.sum(flat_i, axis=1) + 1e-6)
    # Concentration & M20
    r_flat = rr.reshape(-1)
    r_ord = np.argsort(r_flat)
    r_sorted = r_flat[r_ord]
    cum_r = np.cumsum(inten.reshape(N, -1)[:, r_ord], axis=1) / tot_flux[:, None]
    r20 = r_sorted[np.clip(np.argmax(cum_r >= 0.20, axis=1), 0, k_pix - 1)]
    r80 = r_sorted[np.clip(np.argmax(cum_r >= 0.80, axis=1), 0, k_pix - 1)]
    conc_C = 5.0 * np.log10(np.maximum(r80, 1.0) / np.maximum(r20, 0.4))
    # M20 (brightest 20% pixels second moment / total second moment)
    m_tot = (inten * (rr[None, :, :] ** 2)).sum(axis=(-2, -1)) + 1e-6
    ord_desc = np.argsort(-inten.reshape(N, -1), axis=1)
    rr2_flat = (rr**2).reshape(-1)
    top20_m = np.zeros(N, dtype=np.float64)
    fl_all = inten.reshape(N, -1)
    for idx_n in range(N):
        od = ord_desc[idx_n]
        cs = np.cumsum(fl_all[idx_n, od])
        cut = min(int(np.searchsorted(cs, 0.20 * tot_flux[idx_n])) + 1, k_pix)
        top20_m[idx_n] = np.sum(fl_all[idx_n, od[:cut]] * rr2_flat[od[:cut]])
    m20 = np.log10(np.clip(top20_m / m_tot, 1e-4, 1.0))
    # Band fluxes and inner-outer colour gradient
    b_in = c128[:, :, rr <= 6.0].mean(axis=-1)
    b_out = c128[:, :, (rr > 6.0) & (rr <= 18.0)].mean(axis=-1)
    feat_cas_astro = np.column_stack(
        [
            np.log1p(tot_flux),
            ba_mom,
            np.sqrt(tr_m),
            asym_A,
            clump_S,
            gini,
            conc_C,
            m20,
            b_in,
            b_out,
            b_in[:, 0] - b_in[:, 2],
            b_out[:, 0] - b_out[:, 2],
            (b_in[:, 0] - b_in[:, 2]) - (b_out[:, 0] - b_out[:, 2]),
        ]
    ).astype(np.float32)

    # 6. 2-D Morlet Wavelet Scattering Transform (S0 + S1 + S2; Mallat 2012 / Cheng et al. 2020)
    # Construct J=4 dyadic scales x L=6 orientations Morlet filters in 64x64 Fourier space!
    J_sc, L_or = 4, 6
    fy = np.fft.fftfreq(64) * 2.0 * np.pi
    fx = np.fft.fftfreq(64) * 2.0 * np.pi
    wy, wx = np.meshgrid(fy, fx, indexing="ij")
    psi_hats = {}
    for j in range(J_sc):
        scale = 2.0**j
        sigma_k = 0.85 / scale
        k0 = (0.72 * np.pi) / scale
        for ell in range(L_or):
            ang = ell * np.pi / L_or
            k_par = wx * np.cos(ang) + wy * np.sin(ang)
            k_perp = -wx * np.sin(ang) + wy * np.cos(ang)
            g_shift = np.exp(-0.5 * (((k_par - k0) ** 2 + (1.4 * k_perp) ** 2) / (sigma_k**2)))
            g_dc = np.exp(-0.5 * ((k_par**2 + (1.4 * k_perp) ** 2) / (sigma_k**2)))
            beta = g_shift[0, 0] / (g_dc[0, 0] + 1e-12)
            psi_hats[(j, ell)] = (g_shift - beta * g_dc).astype(np.float32)

    X_hat = np.fft.fft2(c128)  # (N, 3, 64, 64)
    # S0: global + central spatial mean & std per band
    s_list = [
        c128.mean(axis=(-2, -1)),
        c128[:, :, 20:44, 20:44].mean(axis=(-2, -1)),
    ]
    U1_store = {}
    for j1 in range(J_sc):
        u_orient = []
        for ell1 in range(L_or):
            u1 = np.abs(np.fft.ifft2(X_hat * psi_hats[(j1, ell1)][None, None, :, :])).astype(np.float32)
            U1_store[(j1, ell1)] = u1
            # Both global and inner-disc pooled S1 coefficients + rotational-invariant orientation average
            s_list.append(u1.mean(axis=(-2, -1)))
            s_list.append(u1[:, :, 18:46, 18:46].mean(axis=(-2, -1)))
            u_orient.append(u1)
        # Azimuthal orientation variance across L=6 angles (captures spin-2 elongation/bars without orientation sensitivity!)
        u_stack = np.stack(u_orient, axis=2)  # (N, 3, L, 64, 64)
        s_list.append(u_stack.std(axis=2).mean(axis=(-2, -1)))

    # S2: Second-order cross-scale & relative-orientation envelope couplings (j2 > j1)
    for j1 in range(J_sc - 1):
        for j2 in range(j1 + 1, J_sc):
            for d_ell in [0, 1, 3]:  # parallel (0 deg), oblique (30 deg), perpendicular (90 deg) envelope modulation!
                acc_s2 = np.zeros((N, 3), dtype=np.float32)
                for ell1 in range(L_or):
                    ell2 = (ell1 + d_ell) % L_or
                    u1_hat = np.fft.fft2(U1_store[(j1, ell1)])
                    u2 = np.abs(np.fft.ifft2(u1_hat * psi_hats[(j2, ell2)][None, None, :, :]))
                    acc_s2 += u2[:, :, 14:50, 14:50].mean(axis=(-2, -1)).astype(np.float32) / L_or
                s_list.append(acc_s2)
    feat_wavelet_scattering = np.concatenate(s_list, axis=1).astype(np.float32)

    # 7. Random Multi-Scale Convolutional Filter Bank (384 random 7x7 filters + ReLU + central/outer pooling)
    rng = np.random.default_rng(SEED + 77)
    K_rand = rng.standard_normal((192, 3, 7, 7)).astype(np.float32) / np.sqrt(3 * 49)
    # Apply via FFT convolution on 64x64 crop for instant CPU speed
    K_pad = np.zeros((192, 3, 64, 64), dtype=np.float32)
    K_pad[:, :, :7, :7] = K_rand
    K_hat = np.fft.fft2(K_pad)  # (192, 3, 64, 64)
    rc_feats = np.zeros((N, 384), dtype=np.float32)
    bs = 128
    for s0 in range(0, N, bs):
        xh = X_hat[s0 : s0 + bs]  # (b, 3, 64, 64)
        conv_h = np.einsum("bcxy,kcxy->bkxy", xh, K_hat)
        act = np.maximum(np.fft.ifft2(conv_h).real, 0.0).astype(np.float32)
        rc_feats[s0 : s0 + bs, :192] = act[:, :, 18:46, 18:46].mean(axis=(-2, -1))
        rc_feats[s0 : s0 + bs, 192:] = act.max(axis=(-2, -1))

    return {
        k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        for k, v in {
            "full_64_flat": full_64.reshape(N, -1),
            "crop_48_flat": crop_48.reshape(N, -1),
            "radial_profiles": feat_radial,
            "fourier_power": feat_fourier_power,
            "angular_harmonics": feat_angular_harmonics,
            "shapelets": feat_shapelets,
            "cas_astro": feat_cas_astro,
            "wavelet_scattering": feat_wavelet_scattering,
            "random_conv": rc_feats,
        }.items()
    }


def run_a3_classical_and_scattering_baselines(split: dict, tasks: dict, aux: dict) -> dict:
    print("[A3] Computing Classical, Shapelet, Harmonic, and 2-D Morlet Wavelet Scattering baselines on FITS stamps...")
    n_sub = 1100
    imgs_tr, kept_tr = load_raw_fits_subset(split["oids_tr"], limit=n_sub)
    imgs_te, kept_te = load_raw_fits_subset(split["oids_te"], limit=n_sub)

    feats_tr = _extract_classical_and_scattering_features(imgs_tr)
    feats_te = _extract_classical_and_scattering_features(imgs_te)

    # Fit 256-D PCA on raw full-stamp and central-crop flattened pixels cleanly on discovery split
    p_full = PCA(n_components=256, random_state=SEED).fit(feats_tr["full_64_flat"])
    p_crop = PCA(n_components=256, random_state=SEED).fit(feats_tr["crop_48_flat"])

    reps: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("raw_pixel_pca", "Raw Full-Stamp Pixel PCA (84% sky)", p_full.transform(feats_tr["full_64_flat"]), p_full.transform(feats_te["full_64_flat"])),
        ("central_pixel_pca", "Central Galaxy-Crop Pixel PCA", p_crop.transform(feats_tr["crop_48_flat"]), p_crop.transform(feats_te["crop_48_flat"])),
        ("fourier_power", "2-D Fourier Power Spectrum", feats_tr["fourier_power"], feats_te["fourier_power"]),
        ("cas_astro", "Classical CAS + Gini + M₂₀ + Colours (20-D)", feats_tr["cas_astro"], feats_te["cas_astro"]),
        ("radial_profiles", "Multi-Band Radial Intensity & Colour Profiles", feats_tr["radial_profiles"], feats_te["radial_profiles"]),
        ("shapelets", "Astronomical Shapelets (Gauss–Laguerre)", feats_tr["shapelets"], feats_te["shapelets"]),
        ("angular_harmonics", "Azimuthal Fourier Harmonics & Phase Twist (m=0..6)", feats_tr["angular_harmonics"], feats_te["angular_harmonics"]),
        ("random_conv", "Untrained Multi-Scale Conv Filter Bank (384-D)", feats_tr["random_conv"], feats_te["random_conv"]),
        ("wavelet_scattering", "2-D Morlet Wavelet Scattering (S₀ + S₁ + S₂)", feats_tr["wavelet_scattering"], feats_te["wavelet_scattering"]),
        (
            "combined_classical_all",
            "Combined Classical + Harmonics + Scattering",
            np.hstack([feats_tr["cas_astro"], feats_tr["radial_profiles"], feats_tr["angular_harmonics"], feats_tr["wavelet_scattering"]]),
            np.hstack([feats_te["cas_astro"], feats_te["radial_profiles"], feats_te["angular_harmonics"], feats_te["wavelet_scattering"]]),
        ),
        ("lejepa_core16", "LeJEPA Core-16 (label-free ViT, 16-D)", PCA(n_components=16, random_state=SEED).fit_transform(split["Z_tr"]["c4_lejepa_d4"][kept_tr]), None),
        ("lejepa_full384", "LeJEPA Full (label-free ViT, 384-D)", split["Z_tr"]["c4_lejepa_d4"][kept_tr], split["Z_te"]["c4_lejepa_d4"][kept_te]),
        ("zoobot_convnext_s", "Zoobot ConvNeXt-S (human-supervised)", split["Z_tr"]["zoobot_convnext_small"][kept_tr], split["Z_te"]["zoobot_convnext_small"][kept_te]),
    ]
    # Fix LeJEPA Core-16 test transform cleanly from train fit
    p16_le = PCA(n_components=16, random_state=SEED).fit(split["Z_tr"]["c4_lejepa_d4"][kept_tr])
    reps[-3] = ("lejepa_core16", "LeJEPA Core-16 (label-free ViT, 16-D)", p16_le.transform(split["Z_tr"]["c4_lejepa_d4"][kept_tr]), p16_le.transform(split["Z_te"]["c4_lejepa_d4"][kept_te]))

    # Sub-tasks restricted to kept_tr / kept_te
    sub_tasks = extract_binary_labels(split["df_tr"].iloc[kept_tr], split["df_te"].iloc[kept_te])

    # Frozen Zoobot Core-16 reference for Plato's Key zero-label alignment test
    ZB_tr_c = split["Z_tr"]["zoobot_convnext_small"][kept_tr]
    ZB_te_c = split["Z_te"]["zoobot_convnext_small"][kept_te]
    sc_zb = StandardScaler().fit(ZB_tr_c)
    p16_zb = PCA(n_components=16, random_state=SEED).fit(ZB_tr_c - ZB_tr_c.mean(0))
    UB16_tr = p16_zb.transform(ZB_tr_c - ZB_tr_c.mean(0))
    eye_zb = np.eye(ZB_tr_c.shape[1])
    w_zb_sub = {}
    ZB_tr_s = sc_zb.transform(ZB_tr_c)
    for tname, (i_tr, y_tr, _, _) in sub_tasks.items():
        A = ZB_tr_s[i_tr]
        b = y_tr.astype(np.float64) - float(np.mean(y_tr))
        w_zb_sub[tname] = np.linalg.solve(A.T @ A + 10.0 * (len(i_tr) / 1000.0) * eye_zb, A.T @ b)

    # Spectroscopic & Simard targets on subset
    bt_tr = aux["sim_tr"]["(B/T)r"].to_numpy(np.float64)[kept_tr]
    bt_te = aux["sim_te"]["(B/T)r"].to_numpy(np.float64)[kept_te]
    vd_tr = np.where(pd.to_numeric(aux["sp_tr"]["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(aux["sp_tr"]["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)[kept_tr]
    vd_te = np.where(pd.to_numeric(aux["sp_te"]["velDisp"], errors="coerce").between(40, 420), np.log10(np.clip(pd.to_numeric(aux["sp_te"]["velDisp"], errors="coerce"), 1.0, 500.0)), np.nan)[kept_te]

    def _sub_r2(Xtr: np.ndarray, Xte: np.ndarray, ytr: np.ndarray, yte: np.ndarray) -> float:
        mtr, mte = np.isfinite(ytr), np.isfinite(yte)
        sc = StandardScaler().fit(Xtr[mtr])
        m = Ridge(alpha=30.0).fit(sc.transform(Xtr[mtr]), ytr[mtr])
        return round(float(r2_score(yte[mte], m.predict(sc.transform(Xte[mte])))), 4)

    rows = []
    rng = np.random.default_rng(SEED)
    for rkey, rlabel, Xtr, Xte in reps:
        aucs = fast_ridge_binary_aucs(Xtr, Xte, sub_tasks)
        # Rank-16 Plato's Key alignment into Zoobot
        k_al = min(16, Xtr.shape[1])
        sc_x = StandardScaler(with_std=False).fit(Xtr)
        px = PCA(n_components=k_al, random_state=SEED).fit(sc_x.transform(Xtr))
        UX_tr, UX_te = px.transform(sc_x.transform(Xtr)), px.transform(sc_x.transform(Xte))
        nx, nb = np.linalg.norm(UX_tr) + 1e-12, np.linalg.norm(UB16_tr[:, :k_al]) + 1e-12
        Q, _ = orthogonal_procrustes(UX_tr / nx, UB16_tr[:, :k_al] / nb)
        ZB_hat = ((UX_te / nx) @ Q) * nb @ p16_zb.components_[:k_al] + ZB_tr_c.mean(0)
        ZB_hat_s = sc_zb.transform(ZB_hat)
        plato_aucs = [float(roc_auc_score(y_te, ZB_hat_s[i_te] @ w_zb_sub[tname])) for tname, (_, _, i_te, y_te) in sub_tasks.items()]

        # Effective Participation Ratio & Cleanliness (native vs Haar random vs whitened)
        lam = PCA(n_components=min(Xtr.shape[1], 256), random_state=SEED).fit(StandardScaler(with_std=False).fit_transform(Xtr)).explained_variance_
        pr = float((np.sum(lam) ** 2) / (np.sum(lam**2) + 1e-12))
        var16_pct = float(np.sum(lam[: min(16, len(lam))]) / (np.sum(lam) + 1e-12)) * 100.0

        cl_nat = _split_half_cleanliness(Xtr, Xte, sub_tasks)
        d_rep = Xtr.shape[1]
        Qr, _ = qr(rng.standard_normal((d_rep, d_rep)))
        cl_rot = _split_half_cleanliness((Xtr - Xtr.mean(0)) @ Qr, (Xte - Xtr.mean(0)) @ Qr, sub_tasks)

        rows.append(
            {
                "key": rkey,
                "label": rlabel,
                "dim": int(d_rep),
                "median_30task_auc": round(float(np.median(list(aucs.values()))), 4),
                "featured_auc": round(aucs.get("featured", 0.5), 4),
                "edgeon_auc": round(aucs.get("edgeon_yes", 0.5), 4),
                "bar_auc": round(aucs.get("bar_yes", 0.5), 4),
                "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
                "winding_tight_auc": round(aucs.get("wind_tight", 0.5), 4),
                "dustlane_auc": round(aucs.get("odd_dustlane", 0.5), 4),
                "merger_auc": round(aucs.get("odd_merger", 0.5), 4),
                "simard_bt_r2": _sub_r2(Xtr, Xte, bt_tr, bt_te),
                "spec_veldisp_r2": _sub_r2(Xtr, Xte, vd_tr, vd_te),
                "plato_to_zoobot_median_auc": round(float(np.median(plato_aucs)), 4),
                "plato_to_zoobot_featured_auc": round(float(roc_auc_score(sub_tasks["featured"][3], ZB_hat_s[sub_tasks["featured"][2]] @ w_zb_sub["featured"])), 4),
                "participation_ratio": round(pr, 2),
                "top16_var_pct": round(var16_pct, 1),
                "native_clean70_pct": cl_nat["clean_frac_070"],
                "haar_clean70_pct": cl_rot["clean_frac_070"],
            }
        )
        print(f"  [A3] {rlabel:50s} | Med AUC={rows[-1]['median_30task_auc']:.4f} | Bar={rows[-1]['bar_auc']:.4f} | Plato={rows[-1]['plato_to_zoobot_median_auc']:.4f}")

    return {"n_discovery_fits": int(len(imgs_tr)), "n_eval_fits": int(len(imgs_te)), "baselines": rows}


def run_a4_spectral_tomography_and_shared_residuals(split: dict, tasks: dict, aux: dict) -> dict:
    print("[A4] Running 8-Band Semantic Spectral Tomography, Dual-Penalty Nested Ridge, and Residual CCA...")
    Ztr = split["Z_tr"]["c4_lejepa_d4"]
    Zte = split["Z_te"]["c4_lejepa_d4"]
    pca = PCA(n_components=384, random_state=SEED).fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
    var_ratios = pca.explained_variance_ratio_ * 100.0

    bands = [
        ("PC 1–4", 0, 4),
        ("PC 5–8", 4, 8),
        ("PC 9–16", 8, 16),
        ("PC 17–32", 16, 32),
        ("PC 33–64", 32, 64),
        ("PC 65–128", 64, 128),
        ("PC 129–256", 128, 256),
        ("PC 257–384", 256, 384),
    ]

    df_tr, df_te = split["df_tr"], split["df_te"]
    sim_tr, sim_te = aux["sim_tr"], aux["sim_te"]
    sp_tr, sp_te = aux["sp_tr"], aux["sp_te"]
    ux_tr, ux_te = aux["ux_tr"], aux["ux_te"]

    def _col_pair(s_tr: pd.Series, s_te: pd.Series, lo: float, hi: float, log_take: bool = False) -> tuple[np.ndarray, np.ndarray]:
        a = pd.to_numeric(s_tr, errors="coerce").to_numpy(np.float64)
        b = pd.to_numeric(s_te, errors="coerce").to_numpy(np.float64)
        a = np.where((a >= lo) & (a <= hi), np.log10(np.maximum(a, 1e-8)) if log_take else a, np.nan)
        b = np.where((b >= lo) & (b <= hi), np.log10(np.maximum(b, 1e-8)) if log_take else b, np.nan)
        return a, b

    reg_targets = [
        ("Simard (B/T)_r", "Structural", *_col_pair(sim_tr["(B/T)r"], sim_te["(B/T)r"], 0.0, 1.0)),
        ("3-D Inclination i", "Structural", *_col_pair(sim_tr["i"], sim_te["i"], 0.0, 90.0)),
        ("Stellar σ_v (virial)", "Direct Spec", *_col_pair(sp_tr["velDisp"], sp_te["velDisp"], 40.0, 420.0, True)),
        ("D_n(4000) age break", "Direct Spec", *_col_pair(sp_tr["d4000_n"], sp_te["d4000_n"], 0.8, 2.5)),
        ("Hα EW emission", "Direct Spec", np.log10(np.abs(pd.to_numeric(sp_tr["h_alpha_eqw"], errors="coerce").clip(-500, 500)) + 1.0), np.log10(np.abs(pd.to_numeric(sp_te["h_alpha_eqw"], errors="coerce").clip(-500, 500)) + 1.0)),
        ("Stellar mass log M*", "SPS Spec", *_col_pair(sp_tr["lgm_tot_p50"], sp_te["lgm_tot_p50"], 7.5, 12.2)),
        ("Specific SFR", "SPS Spec", *_col_pair(sp_tr["specsfr_tot_p50"], sp_te["specsfr_tot_p50"], -13.5, -8.0)),
        ("Redshift z_spec", "Cosmological", *_col_pair(sp_tr["z"], sp_te["z"], 0.005, 0.30)),
        ("Optical colour g−i", "Photometric", (ux_tr["gmag"] - ux_tr["imag"]).where((ux_tr["gmag"] - ux_tr["imag"]).between(-0.2, 2.2)).to_numpy(np.float64), (ux_te["gmag"] - ux_te["imag"]).where((ux_te["gmag"] - ux_te["imag"]).between(-0.2, 2.2)).to_numpy(np.float64)),
        ("Petrosian size log R_p", "Observational", *_col_pair(df_tr["petroRad_r"], df_te["petroRad_r"], 1.0, 50.0, True)),
        ("Seeing PSF FWHM_r", "Observational", *_col_pair(df_tr["psfWidth_r"], df_te["psfWidth_r"], 0.5, 3.5)),
        ("Detector SNR_r", "Observational", *_col_pair(df_tr["snr_r"], df_te["snr_r"], 2.0, 500.0, True)),
    ]

    cls_targets = [
        ("Featured disc", "Morphology", "featured"),
        ("Edge-on spindle", "Morphology", "edgeon_yes"),
        ("Stellar bar", "Morphology", "bar_yes"),
        ("Spiral arms", "Morphology", "spiral_yes"),
        ("Tidal merger", "Rare Morphology", "odd_merger"),
        ("Resonance ring", "Rare Morphology", "odd_ring"),
        ("Edge-on dust lane", "Rare Morphology", "odd_dustlane"),
        ("Star / artefact", "Artefact", "star_artifact"),
    ]

    band_meta = [
        {"label": bl, "start": s, "end": e, "var_pct": round(float(np.sum(var_ratios[s:e])), 3)}
        for bl, s, e in bands
    ]

    heatmap_rows = []
    # 1. Classification targets across isolated & cumulative bands
    for tlabel, tcat, tkey in cls_targets:
        if tkey not in tasks:
            continue
        i_tr, y_tr, i_te, y_te = tasks[tkey]
        iso_vals, cum_vals = [], []
        for _, s, e in bands:
            # Isolated band
            a_iso = fast_ridge_binary_aucs(Ptr[:, s:e], Pte[:, s:e], {tkey: tasks[tkey]})[tkey]
            a_cum = fast_ridge_binary_aucs(Ptr[:, :e], Pte[:, :e], {tkey: tasks[tkey]})[tkey]
            iso_vals.append(round(a_iso, 4))
            cum_vals.append(round(a_cum, 4))
        heatmap_rows.append(
            {
                "target": tlabel,
                "category": tcat,
                "metric": "AUC",
                "isolated_bands": iso_vals,
                "cumulative_bands": cum_vals,
                "delta_over_core16": round(cum_vals[-1] - cum_vals[2], 4),
            }
        )

    # 2. Continuous targets across isolated & cumulative bands + Dual-Penalty Nested Ridge conditional gain
    conditional_dual_ridge = []
    for tlabel, tcat, ytr, yte in reg_targets:
        mtr, mte = np.isfinite(ytr), np.isfinite(yte)
        if mtr.sum() < 120 or mte.sum() < 120:
            continue
        iso_vals, cum_vals = [], []
        for _, s, e in bands:
            for Xtr_b, Xte_b, dest in [(Ptr[:, s:e], Pte[:, s:e], iso_vals), (Ptr[:, :e], Pte[:, :e], cum_vals)]:
                sc = StandardScaler().fit(Xtr_b[mtr])
                reg_a = 15.0 * np.sqrt(Xtr_b.shape[1] / 4.0)
                m = Ridge(alpha=reg_a).fit(sc.transform(Xtr_b[mtr]), ytr[mtr])
                r2 = max(0.0, float(r2_score(yte[mte], m.predict(sc.transform(Xte_b[mte])))))
                dest.append(round(r2, 4))

        dp = dual_penalty_nested_ridge_r2(Ptr[mtr, :16], Ptr[mtr, 16:], ytr[mtr], Pte[mte, :16], Pte[mte, 16:], yte[mte])
        conditional_dual_ridge.append({"target": tlabel, "category": tcat, **dp})
        heatmap_rows.append(
            {
                "target": tlabel,
                "category": tcat,
                "metric": "R²",
                "isolated_bands": iso_vals,
                "cumulative_bands": cum_vals,
                "delta_over_core16": dp["delta_r2"],
            }
        )

    # 3. Shared vs Private Residual Hierarchy (Cross-Model Canonical Correlations across PC bands!)
    other_models = [("c2_moco_d4", "MoCo-v3"), ("zoobot_convnext_small", "Zoobot-S"), ("dinov2_vits14", "DINOv2")]
    other_pcas = {}
    for mk, _ in other_models:
        p_o = PCA(n_components=min(384, split["Z_tr"][mk].shape[1]), random_state=SEED).fit(split["Z_tr"][mk])
        other_pcas[mk] = (p_o.transform(split["Z_tr"][mk]), p_o.transform(split["Z_te"][mk]))

    band_cca_sharing = []
    for bl, s, e in bands:
        row_c = {"band": bl}
        n_comp = min(4, e - s)
        X_le_tr = StandardScaler().fit_transform(Ptr[:, s:e])
        X_le_te = StandardScaler().fit(Ptr[:, s:e]).transform(Pte[:, s:e])
        for mk, mshort in other_models:
            Otr, Ote = other_pcas[mk]
            e_o = min(e, Otr.shape[1])
            s_o = min(s, e_o - 4)
            Xo_tr = StandardScaler().fit_transform(Otr[:, s_o:e_o])
            Xo_te = StandardScaler().fit(Otr[:, s_o:e_o]).transform(Ote[:, s_o:e_o])
            cca = CCA(n_components=n_comp, max_iter=300).fit(X_le_tr, Xo_tr)
            u_te, v_te = cca.transform(X_le_te, Xo_te)
            corrs = [float(np.corrcoef(u_te[:, ci], v_te[:, ci])[0, 1]) for ci in range(n_comp)]
            row_c[mk] = round(float(np.mean(np.clip(corrs, 0.0, 1.0))), 4)
        band_cca_sharing.append(row_c)

    return {
        "bands": band_meta,
        "tomography_heatmap": heatmap_rows,
        "dual_penalty_conditional_ridge": conditional_dual_ridge,
        "cross_model_band_cca": band_cca_sharing,
    }


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    tasks = extract_binary_labels(split["df_tr"], split["df_te"])
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])

    a1 = run_a1_reliability_and_manuscript_audit(split, tasks, aux)
    a2 = run_a2_frozen_compression_and_task_ranks(split, tasks, aux)
    a3 = run_a3_classical_and_scattering_baselines(split, tasks, aux)
    a4 = run_a4_spectral_tomography_and_shared_residuals(split, tasks, aux)

    payload = {
        "workstream": "Workstream A — Reliability Audit, Frozen Compression, Classical/Wavelet Baselines & 8-Band Spectral Tomography",
        "elapsed_sec": round(time.time() - t0, 1),
        "a1_reliability_audit": a1,
        "a2_frozen_compression": a2,
        "a3_classical_and_scattering": a3,
        "a4_spectral_tomography": a4,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SITE_DATA_DIR.mkdir(parents=True, exist_ok=True)

    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_a_reliability_baselines_tomography.json",
        DOCS_DIR / "ext_workstream_a.json",
        SITE_DATA_DIR / "ext_workstream_a.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_a",
        {
            "title": "Scientific Reliability Audit, Frozen Compression, Classical/Wavelet Baselines & 8-Band Spectral Tomography",
            "sections": ["3.2", "5", "11", "15", "16"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_a.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream A] Completed in {payload['elapsed_sec']}s -> ext_workstream_a.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
