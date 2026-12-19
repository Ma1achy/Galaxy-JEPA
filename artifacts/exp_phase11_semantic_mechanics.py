"""Phase 11 — Semantic Mechanics: Priorities 1–4.

Strictly CPU-only (safe alongside active MPS training), using exact pretrain_v2.yaml
normalisation and locked non-overlapping splits (Anchor / Train / Confirm).

Experiments:
  1. [Priority 1] Energy-Matched & Norm-Preserving Causal Controls at blocks[6] of
     c4_lejepa_d4 (closing the variance-magnitude loophole in Phase 10's 20x ablation).
  2. [Priority 2 / P11.1] Causal Rank Sweep (k = 1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128):
     Causal Sufficiency S(k), Causal Necessity N(k), and operational causal dimensionality d_causal.
  3. [Priority 3 / P11.3 + P11.4] Within-Model Concept-Specific Rank-1 Causal Interchange
     at blocks[6] across 5 concepts (smooth, edge_on, bar, spiral, round) -> full 5x5 Causal
     Interaction Matrix C_ij vs. Label Correlation vs. Probe Cosine Similarity.
  4. [Priority 4 / P11.5 — Crown Jewel] Cross-Model Causal Concept Transplantation via b6
     Plato's Key: extract ONLY a single rank-1 concept delta from LeJEPA at b6, translate via
     unlabelled orthogonal Procrustes Q_{LeJEPA->MoCo}, inject into MoCo's live b6 tokens of
     a negative recipient galaxy, and run MoCo's frozen blocks[7..10] forward (and in reverse:
     MoCo -> LeJEPA!), comparing on-target shift, off-target specificity, & random-direction control.

Outputs:
  docs/exp_v1/phase11_semantic_mechanics.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11_semantic_mechanics.json"

CONCEPTS = [
    ("smooth", "t01_smooth_or_features_a01_smooth"),
    ("edge_on", "t02_edgeon_a04_yes"),
    ("bar", "t03_bar_a06_bar"),
    ("spiral", "t04_spiral_a08_spiral"),
    ("round", "t07_rounded_a16_completely_round"),
]
CONCEPT_KEYS = [c[0] for c in CONCEPTS]

SEED = 20261218
N_ANCHOR_B6 = 180
N_CONFIRM_B6 = 260


def _haar_ortho(d: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((d, d), dtype=np.float64)
    Q, R = np.linalg.qr(M)
    s = np.sign(np.diag(R))
    s[s == 0] = 1.0
    return (Q * s).astype(np.float32)


def _load_locked_splits() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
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


def _load_norm_fits(sub_df: pd.DataFrame, start_i: int, count: int) -> tuple[torch.Tensor, list[int]]:
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    oids = sub_df["object_id"].to_numpy() if "object_id" in sub_df.columns else sub_df.index.to_numpy()
    imgs, idxs = [], []
    for pos in range(start_i, min(len(oids), start_i + count + 80)):
        fp = PROBE_DIR / f"{int(oids[pos])}.fits"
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


def _run_to_b6(enc: torch.nn.Module, imgs: torch.Tensor) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 32):
            h = enc.patch_embed_tokens(imgs[s : s + 32])
            for blk in enc.blocks[:7]:
                h = blk(h)
            out.append(h)
    return torch.cat(out, dim=0)  # (N, 256, 384)


def _run_from_b6(enc: torch.nn.Module, tok_b6: torch.Tensor) -> np.ndarray:
    out = []
    with torch.no_grad():
        for s in range(0, len(tok_b6), 32):
            h = tok_b6[s : s + 32]
            for blk in enc.blocks[7:-1]:  # DEFAULT_LAYER = -2 (blocks[10])
                h = blk(h)
            out.append(h.mean(dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def _fit_final_probes(
    model_name: str, sel_ids: np.ndarray, sub_df: pd.DataFrame
) -> tuple[StandardScaler, dict[str, LogisticRegression], dict[str, np.ndarray]]:
    """Fit frozen final-layer probes on TRAIN split [2500:5000]."""
    z_all = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{model_name}/o1_embeddings.npz")
    id_to_row = {int(g): i for i, g in enumerate(z_all["ids"])}
    tr_rows = [id_to_row[int(g)] for g in sel_ids[2500:5000]]
    X_tr = z_all["real"][tr_rows].astype(np.float32)
    sc = StandardScaler().fit(X_tr)
    X_tr_s = sc.transform(X_tr)

    probes = {}
    unit_w = {}
    tr_df = sub_df.iloc[2500:5000]
    for short, col in CONCEPTS:
        v = tr_df[f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs").fit(X_tr_s[m], y)
        probes[short] = clf
        w = clf.coef_[0].astype(np.float32)
        unit_w[short] = w / (np.linalg.norm(w) + 1e-8)
    return sc, probes, unit_w


def _score_aucs(
    E_pool: np.ndarray,
    sc: StandardScaler,
    probes: dict[str, LogisticRegression],
    cf_df: pd.DataFrame,
) -> dict[str, float]:
    Es = sc.transform(E_pool)
    out = {}
    for short, col in CONCEPTS:
        v = cf_df[f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        if int(y.sum()) < 8 or int((1 - y).sum()) < 8:
            continue
        out[short] = round(float(roc_auc_score(y, probes[short].predict_proba(Es[m])[:, 1])), 4)
    out["mean"] = round(float(np.mean(list(out.values()))), 4)
    return out


def _fit_b6_concept_dirs(
    H_anc: torch.Tensor, anc_df: pd.DataFrame
) -> dict[str, torch.Tensor]:
    """Fit rank-1 unit concept directions in b6 pooled token space on ANCHOR galaxies."""
    X_anc = H_anc.mean(dim=1).numpy().astype(np.float32)  # (N_anc, 384)
    sc = StandardScaler().fit(X_anc)
    Xs = sc.transform(X_anc)
    dirs = {}
    for short, col in CONCEPTS:
        v = anc_df[f"{col}_fraction"].to_numpy(np.float32)
        # Slightly wider threshold on 180 anchors so rare classes (bar) have enough positives
        hi, lo = (0.50, 0.20) if short == "bar" else (0.65, 0.30)
        m = (v >= hi) | (v <= lo)
        y = (v[m] >= hi).astype(int)
        clf = LogisticRegression(C=0.2, max_iter=300, class_weight="balanced", solver="lbfgs").fit(
            Xs[m], y
        )
        # Convert weight back to unscaled b6 token coordinates
        w_raw = (clf.coef_[0] / (sc.scale_ + 1e-8)).astype(np.float32)
        w_unit = w_raw / (np.linalg.norm(w_raw) + 1e-8)
        dirs[short] = torch.from_numpy(w_unit)
    return dirs


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 11)
    _, sel_ids, sub_df = _load_locked_splits()

    print("[Phase 11] Loading real SDSS FITS stamps (180 Anchor + 260 Confirm)...")
    X_anc_img, anc_pos = _load_norm_fits(sub_df, 0, N_ANCHOR_B6)
    X_cf_img, cf_pos = _load_norm_fits(sub_df, 5000, N_CONFIRM_B6)
    anc_df = sub_df.iloc[anc_pos]
    cf_df = sub_df.iloc[cf_pos]

    print("[Phase 11] Loading frozen LeJEPA & MoCo-v3 encoders and extracting b6 tokens (CPU)...")
    enc_lej = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu")
    enc_moco = load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu")
    enc_lej.eval()
    enc_moco.eval()

    sc_lej, probes_lej, uw_lej = _fit_final_probes("c4_lejepa_d4", sel_ids, sub_df)
    sc_moco, probes_moco, _ = _fit_final_probes("c2_moco_d4", sel_ids, sub_df)

    H_anc_lej = _run_to_b6(enc_lej, X_anc_img)
    H_cf_lej = _run_to_b6(enc_lej, X_cf_img)
    H_anc_moco = _run_to_b6(enc_moco, X_anc_img)
    H_cf_moco = _run_to_b6(enc_moco, X_cf_img)

    # Fit dedicated b6 token-level PCA on ANCHOR tokens (subsampled every 8th token)
    anc_flat = H_anc_lej[:, ::8, :].reshape(-1, 384).numpy()
    mu_b6 = anc_flat.mean(axis=0, keepdims=True)
    pca_b6 = PCA(n_components=128, random_state=SEED).fit(anc_flat - mu_b6)
    U_b6 = torch.from_numpy(pca_b6.components_.T.astype(np.float32))  # (384, 128)
    mu_t = torch.from_numpy(mu_b6.astype(np.float32))
    Hc_cf = H_cf_lej - mu_t

    E_clean_lej = _run_from_b6(enc_lej, H_cf_lej)
    clean_aucs = _score_aucs(E_clean_lej, sc_lej, probes_lej, cf_df)
    auc_native = clean_aucs["mean"]
    print(f"  Clean b6 LeJEPA 5-target mean AUC = {auc_native:.4f} ({clean_aucs})")

    # =========================================================================
    # PRIORITY 1: ENERGY-MATCHED & NORM-PRESERVING CAUSAL CONTROLS
    # =========================================================================
    print("[Phase 11 / Priority 1] Energy-Matched & Norm-Preserving Causal Controls at b6...")
    U16 = U_b6[:, :16]
    H_core16 = (Hc_cf @ U16) @ U16.T
    H_ablate_core16 = H_cf_lej - H_core16

    # Exact energy fraction removed by Core16 on confirm tokens
    tot_energy = float((Hc_cf**2).sum())
    rem_energy_frac = float((H_core16**2).sum()) / max(tot_energy, 1e-8)

    # Control 1: Norm-preserving Core16 ablation (restore exact centred L2 norm per token!)
    orig_norm = torch.linalg.norm(Hc_cf, dim=-1, keepdim=True) + 1e-8
    abl_c = Hc_cf - H_core16
    abl_norm = torch.linalg.norm(abl_c, dim=-1, keepdim=True) + 1e-8
    H_ablate_core16_normed = abl_c * (orig_norm / abl_norm) + mu_t

    # Control 2: Energy-matched isotropic attenuation (remove exact same energy fraction uniformly!)
    # ||(1 - alpha) Hc||^2 = (1 - rem_energy_frac) ||Hc||^2  =>  scale = sqrt(1 - rem_energy_frac)
    scale_iso = float(np.sqrt(max(1.0 - rem_energy_frac, 1e-4)))
    H_energy_matched_iso = Hc_cf * scale_iso + mu_t

    # Control 3: Energy-matched RANDOM orthogonal subspace removal!
    # Pick random Haar basis Q (384, 384), keep adding random dimensions until removed energy
    # matches Core16's exact removed energy fraction!
    Q_rand_full = torch.from_numpy(_haar_ortho(384, rng))
    proj_rand = Hc_cf @ Q_rand_full  # (N, 256, 384)
    col_e = (proj_rand**2).sum(dim=(0, 1)).numpy()
    cum_e = np.cumsum(col_e) / max(tot_energy, 1e-8)
    k_match = int(np.searchsorted(cum_e, rem_energy_frac)) + 1
    k_match = min(k_match, 383)
    Q_match = Q_rand_full[:, :k_match]
    H_energy_matched_rand = H_cf_lej - (Hc_cf @ Q_match) @ Q_match.T

    # Control 4: Energy-matched LOW-VARIANCE PCA removal (remove bottom PCA dims with same energy?
    # Since bottom 368 dims hold 1 - rem_energy_frac, remove dims 16..384 = Keep ONLY Core16!)
    H_keep_core16 = H_core16 + mu_t

    # Control 5: Standard random rank-16 ablation
    Q16 = Q_rand_full[:, :16]
    H_ablate_rand16 = H_cf_lej - (Hc_cf @ Q16) @ Q16.T

    p1_controls = {
        "core16_energy_frac": round(rem_energy_frac, 4),
        "energy_matched_rand_k": k_match,
        "clean_b6": clean_aucs,
        "ablate_core16": _score_aucs(_run_from_b6(enc_lej, H_ablate_core16), sc_lej, probes_lej, cf_df),
        "ablate_core16_norm_preserved": _score_aucs(
            _run_from_b6(enc_lej, H_ablate_core16_normed), sc_lej, probes_lej, cf_df
        ),
        "energy_matched_isotropic": _score_aucs(
            _run_from_b6(enc_lej, H_energy_matched_iso), sc_lej, probes_lej, cf_df
        ),
        "energy_matched_random_subspace": _score_aucs(
            _run_from_b6(enc_lej, H_energy_matched_rand), sc_lej, probes_lej, cf_df
        ),
        "ablate_rand16": _score_aucs(_run_from_b6(enc_lej, H_ablate_rand16), sc_lej, probes_lej, cf_df),
        "keep_core16": _score_aucs(_run_from_b6(enc_lej, H_keep_core16), sc_lej, probes_lej, cf_df),
    }
    print(
        f"  Core16 removes {rem_energy_frac*100:.1f}% of b6 token energy (matched by k_rand={k_match} random dims):"
    )
    for kname in (
        "clean_b6",
        "ablate_core16",
        "ablate_core16_norm_preserved",
        "energy_matched_random_subspace",
        "energy_matched_isotropic",
        "ablate_rand16",
        "keep_core16",
    ):
        print(f"    {kname:32s}: mean AUC = {p1_controls[kname]['mean']:.4f}")

    # =========================================================================
    # PRIORITY 2 (P11.1): CAUSAL RANK SWEEP (S(k) & N(k))
    # =========================================================================
    print("[Phase 11 / Priority 2] P11.1: Causal Rank Sweep (k = 1..128)...")
    sweep_ks = [1, 2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128]
    sweep_rows = []
    for k in sweep_ks:
        Uk = U_b6[:, :k]
        Hk = (Hc_cf @ Uk) @ Uk.T
        auc_keep = _score_aucs(_run_from_b6(enc_lej, Hk + mu_t), sc_lej, probes_lej, cf_df)["mean"]
        auc_rem = _score_aucs(_run_from_b6(enc_lej, H_cf_lej - Hk), sc_lej, probes_lej, cf_df)["mean"]
        S_k = (auc_keep - 0.5) / max(auc_native - 0.5, 1e-6)
        N_k = (auc_native - auc_rem) / max(auc_native - 0.5, 1e-6)
        var_k = float(pca_b6.explained_variance_ratio_[:k].sum())
        sweep_rows.append(
            {
                "k": k,
                "var_frac": round(var_k, 4),
                "auc_keep": auc_keep,
                "auc_remove": auc_rem,
                "sufficiency_S": round(S_k, 4),
                "necessity_N": round(N_k, 4),
            }
        )
        print(
            f"    k={k:3d} (var={var_k*100:5.1f}%) | keep={auc_keep:.4f} (S={S_k:.3f}) | "
            f"remove={auc_rem:.4f} (N={N_k:.3f})"
        )

    d_causal_90 = next((r["k"] for r in sweep_rows if r["sufficiency_S"] >= 0.90), None)
    d_causal_95 = next((r["k"] for r in sweep_rows if r["sufficiency_S"] >= 0.95), None)
    print(f"  Operational Causal Dimensionality: d_causal(S>=0.90)={d_causal_90}, d_causal(S>=0.95)={d_causal_95}")

    # =========================================================================
    # PRIORITY 3 (P11.3 + P11.4): CONCEPT-SPECIFIC RANK-1 INTERCHANGE & C_ij
    # =========================================================================
    print("[Phase 11 / Priority 3] P11.3+P11.4: Rank-1 Concept-Specific Interchange & 5x5 C_ij...")
    b6_dirs_lej = _fit_b6_concept_dirs(H_anc_lej, anc_df)
    b6_dirs_moco = _fit_b6_concept_dirs(H_anc_moco, anc_df)

    # Baseline clean probabilities on confirm galaxies for LeJEPA & MoCo
    Es_lej = sc_lej.transform(E_clean_lej)
    base_probs_lej = {c: probes_lej[c].predict_proba(Es_lej)[:, 1] for c in CONCEPT_KEYS}

    E_clean_moco = _run_from_b6(enc_moco, H_cf_moco)
    Es_moco = sc_moco.transform(E_clean_moco)
    base_probs_moco = {c: probes_moco[c].predict_proba(Es_moco)[:, 1] for c in CONCEPT_KEYS}

    # Build 5x5 Causal Interaction Matrix C_ij (within LeJEPA), Label Corr, & Probe Cosine
    C_within: dict[str, dict[str, float]] = {}
    for c_src, col_src in CONCEPTS:
        v = cf_df[f"{col_src}_fraction"].to_numpy(np.float32)
        hi, lo = (0.50, 0.15) if c_src == "bar" else (0.70, 0.25)
        donors = np.where(v >= hi)[0]
        recips = np.where(v <= lo)[0]
        n_pairs = min(len(donors), len(recips), 50)
        d_idx = donors[:n_pairs]
        r_idx = recips[:n_pairs]

        vc = b6_dirs_lej[c_src]  # (384,) unit vector
        # Rank-1 concept swap at b6: H'_recip = H_recip + ((H_donor - H_recip) . vc) * vc^T
        diff = H_cf_lej[d_idx] - H_cf_lej[r_idx]  # (P, 256, 384)
        proj_c = torch.einsum("ptd,d->pt", diff, vc)  # (P, 256)
        H_mod = H_cf_lej[r_idx] + proj_c.unsqueeze(-1) * vc.view(1, 1, -1)

        E_mod = sc_lej.transform(_run_from_b6(enc_lej, H_mod))
        row_c = {}
        for c_tgt in CONCEPT_KEYS:
            p_before = base_probs_lej[c_tgt][r_idx]
            p_after = probes_lej[c_tgt].predict_proba(E_mod)[:, 1]
            row_c[c_tgt] = round(float(np.mean(p_after - p_before)), 4)
        C_within[c_src] = row_c
        on_t = row_c[c_src]
        off_t = float(np.mean([abs(row_c[k]) for k in CONCEPT_KEYS if k != c_src]))
        print(
            f"  Within LeJEPA do({c_src:7s}, n={n_pairs:2d}): "
            f"on-target ΔP={on_t:+.4f} | mean |off-target|={off_t:.4f} | row={row_c}"
        )

    # Label correlation & Probe cosine matrices
    label_corr = {}
    probe_cos = {}
    for c1, col1 in CONCEPTS:
        label_corr[c1] = {}
        probe_cos[c1] = {}
        v1 = cf_df[f"{col1}_fraction"].to_numpy(np.float32)
        for c2, col2 in CONCEPTS:
            v2 = cf_df[f"{col2}_fraction"].to_numpy(np.float32)
            label_corr[c1][c2] = round(float(np.corrcoef(v1, v2)[0, 1]), 4)
            probe_cos[c1][c2] = round(float(uw_lej[c1] @ uw_lej[c2]), 4)

    # =========================================================================
    # PRIORITY 4 (P11.5 — CROWN JEWEL): CROSS-MODEL CAUSAL CONCEPT TRANSPLANTATION
    # =========================================================================
    print("[Phase 11 / Priority 4] P11.5: Cross-Model Causal Concept Transplantation (LeJEPA <-> MoCo)...")
    # Fit unlabelled b6 token-level orthogonal Procrustes + global scale on ANCHOR galaxies!
    A_anc = H_anc_lej[:, ::8, :].reshape(-1, 384).numpy()
    B_anc = H_anc_moco[:, ::8, :].reshape(-1, 384).numpy()
    A_c = A_anc - A_anc.mean(axis=0, keepdims=True)
    B_c = B_anc - B_anc.mean(axis=0, keepdims=True)

    # LeJEPA -> MoCo
    Q_L2M, s_sum_lm = orthogonal_procrustes(A_c, B_c)
    scale_L2M = float(s_sum_lm / max(float((A_c**2).sum()), 1e-8))
    # MoCo -> LeJEPA
    Q_M2L, s_sum_ml = orthogonal_procrustes(B_c, A_c)
    scale_M2L = float(s_sum_ml / max(float((B_c**2).sum()), 1e-8))

    Q_L2M_t = torch.from_numpy(Q_L2M.astype(np.float32))
    Q_M2L_t = torch.from_numpy(Q_M2L.astype(np.float32))

    cross_results = {}
    for direction, H_src, H_tgt, dirs_src, Q_t, sc_align, enc_tgt, sc_tgt, probes_tgt, base_tgt in [
        (
            "LeJEPA_to_MoCo",
            H_cf_lej,
            H_cf_moco,
            b6_dirs_lej,
            Q_L2M_t,
            scale_L2M,
            enc_moco,
            sc_moco,
            probes_moco,
            base_probs_moco,
        ),
        (
            "MoCo_to_LeJEPA",
            H_cf_moco,
            H_cf_lej,
            b6_dirs_moco,
            Q_M2L_t,
            scale_M2L,
            enc_lej,
            sc_lej,
            probes_lej,
            base_probs_lej,
        ),
    ]:
        dir_res = {}
        for c_src, col_src in CONCEPTS:
            v = cf_df[f"{col_src}_fraction"].to_numpy(np.float32)
            hi, lo = (0.50, 0.15) if c_src == "bar" else (0.70, 0.25)
            donors = np.where(v >= hi)[0]
            recips = np.where(v <= lo)[0]
            n_pairs = min(len(donors), len(recips), 50)
            d_idx = donors[:n_pairs]
            r_idx = recips[:n_pairs]

            vc = dirs_src[c_src]  # (384,) unit vector in SOURCE model's b6 space
            diff_src = H_src[d_idx] - H_src[r_idx]  # (P, 256, 384)
            # Extract ONLY the rank-1 concept component from SOURCE model
            delta_c_src = torch.einsum("ptd,d->pt", diff_src, vc).unsqueeze(-1) * vc.view(1, 1, -1)
            # Translate into TARGET model's b6 space via unlabelled Plato's Key!
            delta_c_tgt = sc_align * (delta_c_src @ Q_t)

            # Random-direction control with the EXACT SAME token-wise L2 norm!
            u_rand = rng.standard_normal(384).astype(np.float32)
            u_rand = torch.from_numpy(u_rand / (np.linalg.norm(u_rand) + 1e-8))
            delta_rand_tgt = torch.einsum("ptd,d->pt", diff_src, vc).unsqueeze(-1) * (
                sc_align * u_rand.view(1, 1, -1)
            )

            # Inject into TARGET model's live b6 activations & run frozen blocks[7..10]!
            E_trans = sc_tgt.transform(_run_from_b6(enc_tgt, H_tgt[r_idx] + delta_c_tgt))
            E_rand = sc_tgt.transform(_run_from_b6(enc_tgt, H_tgt[r_idx] + delta_rand_tgt))

            shifts = {}
            for c_t in CONCEPT_KEYS:
                p0 = base_tgt[c_t][r_idx]
                p1 = probes_tgt[c_t].predict_proba(E_trans)[:, 1]
                shifts[c_t] = round(float(np.mean(p1 - p0)), 4)

            p0_on = base_tgt[c_src][r_idx]
            p_rand_on = probes_tgt[c_src].predict_proba(E_rand)[:, 1]
            rand_shift = round(float(np.mean(p_rand_on - p0_on)), 4)

            # Also check donor clean target prob so we can compute % of full donor-recipient gap bridged!
            gap = float(np.mean(base_tgt[c_src][d_idx] - base_tgt[c_src][r_idx]))
            frac_gap = shifts[c_src] / max(gap, 1e-4)
            off_mean = float(np.mean([abs(shifts[k]) for k in CONCEPT_KEYS if k != c_src]))

            dir_res[c_src] = {
                "n_pairs": n_pairs,
                "donor_recip_gap": round(gap, 4),
                "on_target_shift": shifts[c_src],
                "frac_of_gap_bridged": round(frac_gap, 4),
                "mean_abs_offtarget": round(off_mean, 4),
                "random_dir_control_shift": rand_shift,
                "all_shifts": shifts,
            }
            print(
                f"  {direction:15s} transplant({c_src:7s}): "
                f"on-target ΔP={shifts[c_src]:+.4f} ({frac_gap*100:4.1f}% of gap!) | "
                f"off-target={off_mean:.4f} | rand-ctrl={rand_shift:+.4f}"
            )
        cross_results[direction] = {"b6_scale": round(sc_align, 4), "concepts": dir_res}

    payload = {
        "meta": {
            "n_anchor_b6": len(X_anc_img),
            "n_confirm_b6": len(X_cf_img),
            "concepts": CONCEPT_KEYS,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "priority1_energy_controls": p1_controls,
        "priority2_causal_rank_sweep": {
            "d_causal_90": d_causal_90,
            "d_causal_95": d_causal_95,
            "rows": sweep_rows,
        },
        "priority3_within_model_Cij": {
            "causal_interaction_Cij": C_within,
            "label_correlation": label_corr,
            "probe_cosine": probe_cos,
        },
        "priority4_cross_model_transplantation": cross_results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 11] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
