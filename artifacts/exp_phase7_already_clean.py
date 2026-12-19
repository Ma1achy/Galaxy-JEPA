"""Phase 7C — Testing Goodfire's "Neural Networks Are Already Clean" Hypothesis
Across 9 Galaxy Models (5 SSL ViT-S/16 + 3 Supervised Zoobot + DINOv2),
Trained TopK SAEs, and Privileged-Basis ViT MLP Hidden Neurons.

Strictly CPU-only (safe alongside active MPS training).

Experiments:
  A. Privileged-Basis Test (9 models): Native axis-aligned neurons vs. 5 Haar-random
     orthogonal rotations on best single-neuron AUC, top-k sparse readout (k=1..16),
     and activation excess kurtosis.
  B. Neuron-Pole Audit (9 models): Positive (+, top 5%) and Negative (-, bottom 5%)
     poles of every neuron scored against 37 raw GZ2 morphology answers + 5 physical
     observables (expAB_r, petroRad_r, modelMag_r, specz, snr_r). Measures % coherent
     poles, native vs. rotated delta, bipolar coherence vs. antipodal superposition,
     and top named native neurons.
  C. Native Neurons vs. Trained DD TopK SAEs (b11_x8, b11_x16) on c4_lejepa_d4 and
     c2_moco_d4: head-to-head single-unit AUC and sparse top-k readout.
  D. True Privileged-Basis ViT MLP Hidden Neurons (1,536 post-GELU units at b6 & b11)
     vs. Residual Stream (384-D) on 512 real SDSS galaxies (CPU forward pass) for
     c4_lejepa_d4 and c2_moco_d4.
  E. Causal Pole Ablation ("Santa Test" for Galaxies): clamping top-1, top-3, top-8
     native neuron poles vs. random-rotated axes on Edge-On, Bar, Spiral, Smooth in
     c4_lejepa_d4 and zoobot_convnext_small (target probability drop & specificity).

Outputs:
  docs/exp_v1/phase7_already_clean.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import kurtosis, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_JSON = ROOT / "docs/exp_v1/phase7_already_clean.json"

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

PHYS_COLS = [
    ("phys_axis_ratio", "expAB_r"),
    ("phys_size_r90", "petroRad_r"),
    ("phys_mag_r", "modelMag_r"),
    ("phys_redshift", "specz"),
    ("phys_snr", "snr_r"),
]

N_TRAIN = 5000
N_TEST = 5000
SEED = 20261218
N_ROTATIONS = 3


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
    sub_df = df.loc[sel_ids].copy()
    return sel_idx, sel_ids, sub_df


def _load_embeddings(model: str, sel_idx: np.ndarray) -> np.ndarray:
    if model in INTERNAL_MODELS:
        z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{model}/o1_embeddings.npz")
        X = np.asarray(z["real"][sel_idx], dtype=np.float32)
    else:
        X = np.asarray(np.load(CACHE_DIR / f"emb_{model}.npy"), dtype=np.float32)
    return X


def _haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    M = rng.standard_normal((d, d), dtype=np.float64)
    Q, R = np.linalg.qr(M)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return (Q * signs).astype(np.float32)


def _fast_col_aucs(X: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """Vectorised ROC-AUC for every column of X (N, D) against binary y_bin (N,)."""
    pos = y_bin == 1
    n1 = int(pos.sum())
    n0 = len(y_bin) - n1
    if n1 < 10 or n0 < 10:
        return np.full(X.shape[1], 0.5, dtype=np.float32)
    ranks = np.apply_along_axis(rankdata, 0, X)
    sum_pos = ranks[pos].sum(axis=0)
    aucs = (sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return aucs.astype(np.float32)


def _signed_max_auc(aucs: np.ndarray) -> np.ndarray:
    return np.maximum(aucs, 1.0 - aucs)


def _fit_probe_auc(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray
) -> float:
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tr)
    Xte_s = scaler.transform(X_te)
    clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs")
    clf.fit(Xtr_s, y_tr)
    prob = clf.predict_proba(Xte_s)[:, 1]
    return float(roc_auc_score(y_te, prob))


def _topk_readout_aucs(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    ks: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> dict[str, float]:
    tr_aucs = _signed_max_auc(_fast_col_aucs(X_tr, y_tr))
    order = np.argsort(-tr_aucs)
    out: dict[str, float] = {}
    for k in ks:
        idx = order[: min(k, X_tr.shape[1])]
        if k == 1:
            raw_te = float(_signed_max_auc(_fast_col_aucs(X_te[:, idx], y_te))[0])
            out[f"k{k}"] = round(raw_te, 4)
        else:
            out[f"k{k}"] = round(_fit_probe_auc(X_tr[:, idx], y_tr, X_te[:, idx], y_te), 4)
    return out


def _get_raw_gz2_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if (c.startswith("t0") or c.startswith("t1")) and c.endswith("_fraction"):
            if "debiased" not in c and "weighted" not in c:
                cols.append(c)
    return sorted(cols)


def _short_concept_name(col: str) -> str:
    if col.startswith("phys_"):
        return col
    base = col.replace("_fraction", "")
    parts = base.split("_")
    # e.g. t01_smooth_or_features_a01_smooth -> t01:smooth
    q = parts[0]
    for i, p in enumerate(parts):
        if p.startswith("a") and len(p) == 3 and p[1:].isdigit():
            return f"{q}:{'_'.join(parts[i + 1 :])}"
    return base


def _pole_audit(
    X_te: np.ndarray,
    concept_names: list[str],
    concept_qgroups: list[str],
    concept_bin_mat: np.ndarray,
    concept_valid_mat: np.ndarray,
) -> dict:
    """Audit positive (+, top 5%) and negative (-, bottom 5%) poles of every neuron.

    concept_bin_mat: (N, C) binary indicators (1 = positive example of concept c)
    concept_valid_mat: (N, C) boolean masks (True = valid non-ambiguous example)
    """
    N, D = X_te.shape
    C = len(concept_names)

    # Compute exact single-neuron AUC against every concept c (vectorised per concept)
    # auc_mat[j, c] in [0, 1]; >0.5 means +pole enriched, <0.5 means -pole enriched
    auc_mat = np.full((D, C), 0.5, dtype=np.float32)
    for c in range(C):
        mask = concept_valid_mat[:, c]
        if int(mask.sum()) < 80:
            continue
        y = concept_bin_mat[mask, c]
        if int(y.sum()) < 25 or int((1 - y).sum()) < 25:
            continue
        auc_mat[:, c] = _fast_col_aucs(X_te[mask], y)

    # Positive pole selectivity: auc_mat[j, c] (higher => +pole fires for concept c)
    # Negative pole selectivity: 1 - auc_mat[j, c] (higher => -pole fires for concept c)
    pos_best_idx = np.argmax(auc_mat, axis=1)
    pos_best_auc = auc_mat[np.arange(D), pos_best_idx]

    neg_mat = 1.0 - auc_mat
    neg_best_idx = np.argmax(neg_mat, axis=1)
    neg_best_auc = neg_mat[np.arange(D), neg_best_idx]

    all_pole_aucs = np.concatenate([pos_best_auc, neg_best_auc])

    # Thresholds for coherent primary job
    coherent_rates = {
        "auc_ge_060": round(float((all_pole_aucs >= 0.60).mean()), 4),
        "auc_ge_065": round(float((all_pole_aucs >= 0.65).mean()), 4),
        "auc_ge_070": round(float((all_pole_aucs >= 0.70).mean()), 4),
        "auc_ge_075": round(float((all_pole_aucs >= 0.75).mean()), 4),
        "auc_ge_080": round(float((all_pole_aucs >= 0.80).mean()), 4),
        "median_pole_auc": round(float(np.median(all_pole_aucs)), 4),
        "p90_pole_auc": round(float(np.percentile(all_pole_aucs, 90)), 4),
        "max_pole_auc": round(float(np.max(all_pole_aucs)), 4),
    }

    # Bipolar coherence: among neurons where BOTH + and - poles have AUC >= 0.65,
    # how often are they in the SAME GZ2 question group (or smooth/featured/round/edge/phys axis)?
    both_coherent = (pos_best_auc >= 0.65) & (neg_best_auc >= 0.65)
    n_both = int(both_coherent.sum())
    same_q = 0
    phys_pair = 0
    morph_only_pair = 0
    for j in np.where(both_coherent)[0]:
        q_pos = concept_qgroups[int(pos_best_idx[j])]
        q_neg = concept_qgroups[int(neg_best_idx[j])]
        if q_pos == q_neg:
            same_q += 1
        if q_pos.startswith("phys") or q_neg.startswith("phys"):
            phys_pair += 1
        else:
            morph_only_pair += 1

    # Polysemanticity index: for each pole with AUC >= 0.65, how many DISTINCT
    # question groups have AUC >= 0.65 on that pole?
    qgroup_arr = np.array(concept_qgroups)
    uniq_q = sorted(set(concept_qgroups))
    pos_q_counts = []
    neg_q_counts = []
    for j in range(D):
        if pos_best_auc[j] >= 0.65:
            active_q = sum(
                1 for q in uniq_q if float(auc_mat[j, qgroup_arr == q].max()) >= 0.65
            )
            pos_q_counts.append(active_q)
        if neg_best_auc[j] >= 0.65:
            active_q = sum(
                1 for q in uniq_q if float(neg_mat[j, qgroup_arr == q].max()) >= 0.65
            )
            neg_q_counts.append(active_q)
    all_q_counts = pos_q_counts + neg_q_counts

    # Top 12 cleanest individual neurons (ranked by max(pos_best_auc, neg_best_auc))
    neuron_peak = np.maximum(pos_best_auc, neg_best_auc)
    top_neurons = []
    for j in np.argsort(-neuron_peak)[:12]:
        jj = int(j)
        top_neurons.append(
            {
                "neuron": jj,
                "pos_concept": concept_names[int(pos_best_idx[jj])],
                "pos_auc": round(float(pos_best_auc[jj]), 4),
                "neg_concept": concept_names[int(neg_best_idx[jj])],
                "neg_auc": round(float(neg_best_auc[jj]), 4),
                "kurtosis": round(float(kurtosis(X_te[:, jj], fisher=True)), 3),
            }
        )

    return {
        "n_neurons": D,
        "n_poles": 2 * D,
        "coherent_rates": coherent_rates,
        "bipolar": {
            "n_both_ge_065": n_both,
            "frac_both_ge_065": round(n_both / max(D, 1), 4),
            "same_qgroup_frac": round(same_q / max(n_both, 1), 4),
            "involves_phys_frac": round(phys_pair / max(n_both, 1), 4),
        },
        "mean_active_qgroups_per_coherent_pole": round(
            float(np.mean(all_q_counts)) if all_q_counts else 0.0, 3
        ),
        "top_neurons": top_neurons,
    }


def _encode_sae(X: np.ndarray, ckpt_path: Path) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    st = ck["state"]
    k = int(ck["k"])
    b_pre = st["b_pre"].float()
    W_enc = st["W_enc"].float()
    b_enc = st["b_enc"].float()
    scale = st["scale"].float()
    with torch.no_grad():
        xt = torch.from_numpy(X).float()
        pre = (xt * scale - b_pre) @ W_enc.T + b_enc
        pre = torch.relu(pre)
        vals, idx = torch.topk(pre, k=k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
    return z.numpy().astype(np.float32)


def _extract_vit_mlp_cpu(
    model_name: str, sel_ids: np.ndarray, n_gal: int = 512
) -> dict[str, np.ndarray]:
    """Extract pooled post-GELU MLP hidden neurons (1,536-D) and residual stream (384-D)
    at blocks[6] and blocks[11] on CPU for n_gal test galaxies."""
    from astropy.io import fits as astro_fits

    ckpt = ROOT / f"runs/exp_v1/{model_name}/encoder.pt"
    enc = load_frozen_encoder(ckpt, map_location="cpu")
    enc.eval()

    # Use last n_gal of sel_ids (all in test split)
    test_ids = sel_ids[N_TRAIN : N_TRAIN + n_gal]

    # Map dr7objid -> object_id for FITS filenames
    df_meta = pd.read_csv(
        PROBE_DIR / "metadata.csv", usecols=["dr7objid", "object_id"], low_memory=False
    )
    id_map = dict(
        zip(df_meta["dr7objid"].astype(int), df_meta["object_id"].astype(int), strict=True)
    )
    fits_dir = PROBE_DIR

    # Match exact AsinhStretch(q=8.0) used in training
    imgs = []
    valid_mask = []
    for gid in test_ids:
        oid = id_map.get(int(gid), int(gid))
        fp = fits_dir / f"{oid}.fits"
        if not fp.exists():
            fp = fits_dir / f"{int(gid)}.fits"
        if not fp.exists():
            valid_mask.append(False)
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        # Exact AsinhStretch(q=8.0)
        q = 8.0
        arr = (np.arcsinh(q * arr) / np.arcsinh(q)).astype(np.float32)
        imgs.append(arr)
        valid_mask.append(True)

    X_img = torch.from_numpy(np.stack(imgs, axis=0))  # (M, 3, 256, 256)

    captured: dict[str, list[np.ndarray]] = {
        "b6_mlp": [],
        "b6_resid": [],
        "b11_mlp": [],
        "b11_resid": [],
    }
    hooks = []

    def _make_mlp_hook(key: str):
        def _hook(_mod, _inp, out):
            # out: (B, N_tokens, 1536) after GELU -> mean pool over patch tokens
            captured[key].append(out.mean(dim=1).detach().cpu().numpy().astype(np.float32))
        return _hook

    def _make_resid_hook(key: str):
        def _hook(_mod, _inp, out):
            captured[key].append(out.mean(dim=1).detach().cpu().numpy().astype(np.float32))
        return _hook

    hooks.append(enc.blocks[6].mlp[1].register_forward_hook(_make_mlp_hook("b6_mlp")))
    hooks.append(enc.blocks[6].register_forward_hook(_make_resid_hook("b6_resid")))
    hooks.append(enc.blocks[11].mlp[1].register_forward_hook(_make_mlp_hook("b11_mlp")))
    hooks.append(enc.blocks[11].register_forward_hook(_make_resid_hook("b11_resid")))

    bs = 32
    with torch.no_grad():
        for start in range(0, len(X_img), bs):
            _ = enc(X_img[start : start + bs])

    for h in hooks:
        h.remove()

    out = {k: np.concatenate(v, axis=0) for k, v in captured.items()}
    out["valid_mask"] = np.array(valid_mask, dtype=bool)
    return out


def _causal_pole_ablation(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    sub_df: pd.DataFrame,
    targets: list[tuple[str, str]],
    rng: np.random.Generator,
) -> dict:
    """Mirror Goodfire's 'Santa' pole ablation: clamp top-1/3/8 native neurons (to mean)
    vs top-1/3/8 random-rotated axes, measuring target prob drop & off-target drift."""
    # Fit linear probes on train for all targets
    probes = {}
    te_masks = {}
    te_pos = {}
    for short, col in targets:
        y_all = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
        tr_m = (y_all[:N_TRAIN] >= 0.7) | (y_all[:N_TRAIN] <= 0.3)
        te_m = (y_all[N_TRAIN:] >= 0.7) | (y_all[N_TRAIN:] <= 0.3)
        y_tr = (y_all[:N_TRAIN][tr_m] >= 0.5).astype(int)
        sc = StandardScaler().fit(X_tr[tr_m])
        clf = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs").fit(
            sc.transform(X_tr[tr_m]), y_tr
        )
        probes[short] = (sc, clf)
        te_masks[short] = te_m
        te_pos[short] = y_all[N_TRAIN:] >= 0.7

    D = X_tr.shape[1]
    Q = _haar_orthogonal(D, rng)
    X_tr_rot = X_tr @ Q
    X_te_rot = X_te @ Q
    mu_nat = X_tr.mean(axis=0)
    mu_rot = X_tr_rot.mean(axis=0)

    results = {}
    for short, col in targets:
        if short not in ("smooth", "edge_on", "bar", "spiral"):
            continue
        y_all = sub_df[f"{col}_fraction"].to_numpy(dtype=np.float32)
        tr_m = (y_all[:N_TRAIN] >= 0.7) | (y_all[:N_TRAIN] <= 0.3)
        y_tr = (y_all[:N_TRAIN][tr_m] >= 0.5).astype(int)
        pos_idx = te_pos[short]
        if int(pos_idx.sum()) < 30:
            continue

        sc, clf = probes[short]
        base_prob = float(clf.predict_proba(sc.transform(X_te[pos_idx]))[:, 1].mean())

        # Rank native neurons & rotated axes by |AUC - 0.5| on train
        nat_order = np.argsort(-_signed_max_auc(_fast_col_aucs(X_tr[tr_m], y_tr)))
        rot_order = np.argsort(-_signed_max_auc(_fast_col_aucs(X_tr_rot[tr_m], y_tr)))

        # Pick an unrelated off-target concept
        off_short = "edge_on" if short != "edge_on" else "bar"
        off_sc, off_clf = probes[off_short]
        off_base = float(off_clf.predict_proba(off_sc.transform(X_te[pos_idx]))[:, 1].mean())

        per_k = {}
        for k in (1, 3, 8):
            # Native clamp
            X_mod = X_te[pos_idx].copy()
            X_mod[:, nat_order[:k]] = mu_nat[nat_order[:k]]
            p_nat = float(clf.predict_proba(sc.transform(X_mod))[:, 1].mean())
            off_nat = float(off_clf.predict_proba(off_sc.transform(X_mod))[:, 1].mean())

            # Rotated clamp (clamp in rotated basis, rotate back)
            X_rmod = X_te_rot[pos_idx].copy()
            X_rmod[:, rot_order[:k]] = mu_rot[rot_order[:k]]
            X_back = X_rmod @ Q.T
            p_rot = float(clf.predict_proba(sc.transform(X_back))[:, 1].mean())
            off_rot = float(off_clf.predict_proba(off_sc.transform(X_back))[:, 1].mean())

            per_k[f"k{k}"] = {
                "native_prob_after": round(p_nat, 4),
                "native_drop": round(base_prob - p_nat, 4),
                "native_offtarget_drift": round(abs(off_nat - off_base), 4),
                "rotated_prob_after": round(p_rot, 4),
                "rotated_drop": round(base_prob - p_rot, 4),
                "rotated_offtarget_drift": round(abs(off_rot - off_base), 4),
            }
        results[short] = {
            "n_pos_galaxies": int(pos_idx.sum()),
            "base_prob": round(base_prob, 4),
            "off_target": off_short,
            "ablations": per_k,
        }
    return results


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 77)
    sel_idx, sel_ids, sub_df = _select_split()

    # Build concept binary + valid matrices on test split for Pole Audit
    raw_gz2 = _get_raw_gz2_cols(sub_df)
    concept_names: list[str] = []
    concept_qgroups: list[str] = []
    bin_cols: list[np.ndarray] = []
    val_cols: list[np.ndarray] = []

    te_df = sub_df.iloc[N_TRAIN:]
    for col in raw_gz2:
        v = te_df[col].to_numpy(dtype=np.float32)
        # Positive >= 0.6, Negative <= 0.2 (or median split if sparse)
        pos = v >= 0.6
        neg = v <= 0.2
        if int(pos.sum()) < 40:
            # Rare morphology (e.g. merger, ring, 4 arms): >= 0.35 vs <= 0.05
            pos = v >= 0.35
            neg = v <= 0.05
        valid = (~np.isnan(v)) & (pos | neg)
        concept_names.append(_short_concept_name(col))
        concept_qgroups.append(col.split("_")[0])
        bin_cols.append(pos.astype(np.int32))
        val_cols.append(valid)

    for short, col in PHYS_COLS:
        v = te_df[col].to_numpy(dtype=np.float32)
        finite = np.isfinite(v)
        q25, q75 = np.nanpercentile(v[finite], [25, 75])
        pos = finite & (v >= q75)
        neg = finite & (v <= q25)
        valid = pos | neg
        concept_names.append(short)
        concept_qgroups.append(short)
        bin_cols.append(pos.astype(np.int32))
        val_cols.append(valid)

    concept_bin_mat = np.stack(bin_cols, axis=1)
    concept_valid_mat = np.stack(val_cols, axis=1)

    # Precompute headline binary splits on train & test
    headline_splits = {}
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
        headline_splits[short] = (tr_m, y_tr, te_m, y_te)

    print(f"[Phase 7C] Loaded split (5k tr / 5k te), {len(concept_names)} pole-audit concepts.")

    # =========================================================================
    # EXPERIMENTS A & B: All 9 Models (Privileged Basis + Pole Audit)
    # =========================================================================
    models_out: dict[str, dict] = {}
    for model in ALL_MODELS:
        tm = time.time()
        X = _load_embeddings(model, sel_idx)
        X_tr, X_te = X[:N_TRAIN], X[N_TRAIN:]
        D = X.shape[1]

        # Standardise before rotating so rotations are isotropic in feature scale
        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        X_tr_z = (X_tr - mu) / sd
        X_te_z = (X_te - mu) / sd

        # Excess kurtosis (native vs 5 rotations)
        nat_kurt = float(np.median(kurtosis(X_te_z, axis=0, fisher=True)))
        rot_kurts = []
        rots = [_haar_orthogonal(D, rng) for _ in range(N_ROTATIONS)]
        for Q in rots:
            rot_kurts.append(float(np.median(kurtosis(X_te_z @ Q, axis=0, fisher=True))))

        # Headline targets: Native best-1, Top-k, Full probe vs Random Rotated
        per_target = {}
        nat_best1_list, rot_best1_list, full_list = [], [], []
        nat_k4_list, rot_k4_list = [], []
        for short, _ in HEADLINE_TARGETS:
            tr_m, y_tr, te_m, y_te = headline_splits[short]
            full_auc = _fit_probe_auc(X_tr_z[tr_m], y_tr, X_te_z[te_m], y_te)
            nat_topk = _topk_readout_aucs(X_tr_z[tr_m], y_tr, X_te_z[te_m], y_te)

            r_k1s, r_k4s, r_k8s = [], [], []
            for Q in rots:
                Xr_tr = X_tr_z[tr_m] @ Q
                Xr_te = X_te_z[te_m] @ Q
                rk = _topk_readout_aucs(Xr_tr, y_tr, Xr_te, y_te, ks=(1, 4, 8))
                r_k1s.append(rk["k1"])
                r_k4s.append(rk["k4"])
                r_k8s.append(rk["k8"])

            nat_best1_list.append(nat_topk["k1"])
            rot_best1_list.append(float(np.mean(r_k1s)))
            nat_k4_list.append(nat_topk["k4"])
            rot_k4_list.append(float(np.mean(r_k4s)))
            full_list.append(full_auc)

            per_target[short] = {
                "full_probe_auc": round(full_auc, 4),
                "native_topk": nat_topk,
                "rot_k1_mean": round(float(np.mean(r_k1s)), 4),
                "rot_k1_std": round(float(np.std(r_k1s)), 4),
                "rot_k4_mean": round(float(np.mean(r_k4s)), 4),
                "rot_k8_mean": round(float(np.mean(r_k8s)), 4),
                "native_vs_rot_k1_delta": round(nat_topk["k1"] - float(np.mean(r_k1s)), 4),
            }

        # Pole audit: Native vs 1 random rotation baseline
        nat_poles = _pole_audit(
            X_te_z, concept_names, concept_qgroups, concept_bin_mat, concept_valid_mat
        )
        rot_poles = _pole_audit(
            X_te_z @ rots[0], concept_names, concept_qgroups, concept_bin_mat, concept_valid_mat
        )

        models_out[model] = {
            "dim": D,
            "median_kurtosis_native": round(nat_kurt, 3),
            "median_kurtosis_rot": round(float(np.mean(rot_kurts)), 3),
            "summary_8target": {
                "full_probe_mean": round(float(np.mean(full_list)), 4),
                "native_k1_mean": round(float(np.mean(nat_best1_list)), 4),
                "rot_k1_mean": round(float(np.mean(rot_best1_list)), 4),
                "native_minus_rot_k1": round(
                    float(np.mean(nat_best1_list) - np.mean(rot_best1_list)), 4
                ),
                "native_k1_frac_of_full": round(
                    float(np.mean(nat_best1_list) / np.mean(full_list)), 4
                ),
                "native_k4_mean": round(float(np.mean(nat_k4_list)), 4),
                "rot_k4_mean": round(float(np.mean(rot_k4_list)), 4),
            },
            "per_target": per_target,
            "pole_audit_native": nat_poles,
            "pole_audit_rotated": {
                "coherent_rates": rot_poles["coherent_rates"],
                "bipolar": rot_poles["bipolar"],
                "mean_active_qgroups_per_coherent_pole": rot_poles[
                    "mean_active_qgroups_per_coherent_pole"
                ],
            },
        }
        s8 = models_out[model]["summary_8target"]
        cr = nat_poles["coherent_rates"]
        rcr = rot_poles["coherent_rates"]
        print(
            f"  {model:24s} D={D:4d} | full={s8['full_probe_mean']:.4f} "
            f"nat_k1={s8['native_k1_mean']:.4f} rot_k1={s8['rot_k1_mean']:.4f} "
            f"(Δ={s8['native_minus_rot_k1']:+.4f}) | "
            f"poles>=0.65: nat={cr['auc_ge_065']*100:.1f}% rot={rcr['auc_ge_065']*100:.1f}% "
            f"| kurt={nat_kurt:.2f} ({time.time()-tm:.1f}s)"
        )

    # =========================================================================
    # EXPERIMENT C: Native Neurons vs. Trained DD TopK SAEs (b11_x8 & b11_x16)
    # =========================================================================
    print("[Phase 7C] Running Experiment C: Native Neurons vs Trained DD TopK SAEs...")
    sae_comparison: dict[str, dict] = {}
    for enc_name, prefix in [("c4_lejepa_d4", "C4_LEJEPA_D4"), ("c2_moco_d4", "C2_MOCO_D4")]:
        X = _load_embeddings(enc_name, sel_idx)
        X_tr, X_te = X[:N_TRAIN], X[N_TRAIN:]
        sae_comparison[enc_name] = {}
        for mult in ("x8", "x16"):
            ckpt = ROOT / f"runs/exp_v1/phase6_ladder/{enc_name}/dd/sae/{prefix}_b11_{mult}.pt"
            if not ckpt.exists():
                continue
            Z_tr = _encode_sae(X_tr, ckpt)
            Z_te = _encode_sae(X_te, ckpt)
            # Filter to live latents (fired on >= 10 train galaxies)
            live = (Z_tr > 0).sum(axis=0) >= 10
            Z_tr_l, Z_te_l = Z_tr[:, live], Z_te[:, live]
            per_t = {}
            k1s, k4s, k8s = [], [], []
            for short, _ in HEADLINE_TARGETS:
                tr_m, y_tr, te_m, y_te = headline_splits[short]
                tk = _topk_readout_aucs(Z_tr_l[tr_m], y_tr, Z_te_l[te_m], y_te, ks=(1, 4, 8))
                per_t[short] = tk
                k1s.append(tk["k1"])
                k4s.append(tk["k4"])
                k8s.append(tk["k8"])
            sae_comparison[enc_name][f"b11_{mult}"] = {
                "total_latents": int(Z_tr.shape[1]),
                "live_latents": int(live.sum()),
                "sae_k1_mean": round(float(np.mean(k1s)), 4),
                "sae_k4_mean": round(float(np.mean(k4s)), 4),
                "sae_k8_mean": round(float(np.mean(k8s)), 4),
                "native_k1_mean": models_out[enc_name]["summary_8target"]["native_k1_mean"],
                "native_k4_mean": models_out[enc_name]["summary_8target"]["native_k4_mean"],
                "full_probe_mean": models_out[enc_name]["summary_8target"]["full_probe_mean"],
                "per_target": per_t,
            }
            nat_s8 = models_out[enc_name]["summary_8target"]
            print(
                f"  {enc_name} {mult} (live={int(live.sum())}/{Z_tr.shape[1]}): "
                f"SAE k1={np.mean(k1s):.4f} vs Native k1={nat_s8['native_k1_mean']:.4f} | "
                f"SAE k4={np.mean(k4s):.4f} vs Native k4={nat_s8['native_k4_mean']:.4f}"
            )

    # =========================================================================
    # EXPERIMENT D: Privileged-Basis MLP Hidden Neurons (1,536 GELU) vs Residual
    # =========================================================================
    print("[Phase 7C] Running Exp D: ViT MLP GELU Hidden Neurons (1,536-D) vs Residual...")
    mlp_out: dict[str, dict] = {}
    n_mlp_gal = 512
    for enc_name in ("c4_lejepa_d4", "c2_moco_d4"):
        t_m = time.time()
        acts = _extract_vit_mlp_cpu(enc_name, sel_ids, n_gal=n_mlp_gal)
        vm = acts["valid_mask"]
        sub_te = sub_df.iloc[N_TRAIN : N_TRAIN + n_mlp_gal].iloc[np.where(vm)[0]]
        mlp_out[enc_name] = {"n_galaxies": int(vm.sum()), "layers": {}}
        for layer_key in ("b6_resid", "b6_mlp", "b11_resid", "b11_mlp"):
            A = acts[layer_key]
            # Drop constant/dead GELU units
            sd = A.std(axis=0)
            alive = sd > 1e-6
            Az = (A[:, alive] - A[:, alive].mean(axis=0)) / sd[alive]
            Dm = Az.shape[1]
            Q = _haar_orthogonal(Dm, rng)
            Az_rot = Az @ Q

            nat_k1s, rot_k1s = [], []
            for short, col in HEADLINE_TARGETS:
                if short == "merger":
                    continue
                v = sub_te[f"{col}_fraction"].to_numpy(dtype=np.float32)
                m = (v >= 0.7) | (v <= 0.3)
                y = (v[m] >= 0.5).astype(int)
                if int(y.sum()) < 15 or int((1 - y).sum()) < 15:
                    continue
                nat_k1s.append(float(_signed_max_auc(_fast_col_aucs(Az[m], y)).max()))
                rot_k1s.append(float(_signed_max_auc(_fast_col_aucs(Az_rot[m], y)).max()))

            nat_kurt = float(np.median(kurtosis(Az, axis=0, fisher=True)))
            rot_kurt = float(np.median(kurtosis(Az_rot, axis=0, fisher=True)))
            mlp_out[enc_name]["layers"][layer_key] = {
                "alive_units": int(Dm),
                "total_units": int(A.shape[1]),
                "native_best1_mean_7target": round(float(np.mean(nat_k1s)), 4),
                "rot_best1_mean_7target": round(float(np.mean(rot_k1s)), 4),
                "native_minus_rot": round(float(np.mean(nat_k1s) - np.mean(rot_k1s)), 4),
                "median_kurtosis_native": round(nat_kurt, 3),
                "median_kurtosis_rot": round(rot_kurt, 3),
            }
            L = mlp_out[enc_name]["layers"][layer_key]
            print(
                f"  {enc_name} {layer_key:10s} (D={Dm:4d}): "
                f"nat_k1={L['native_best1_mean_7target']:.4f} "
                f"rot_k1={L['rot_best1_mean_7target']:.4f} "
                f"(Δ={L['native_minus_rot']:+.4f}) kurt={nat_kurt:.2f} vs {rot_kurt:.2f}"
            )
        print(f"    ({enc_name} CPU MLP pass done in {time.time() - t_m:.1f}s)")

    # =========================================================================
    # EXPERIMENT E: Causal Pole Ablation ("Santa Test" for Galaxies)
    # =========================================================================
    print("[Phase 7C] Running Experiment E: Causal Pole Ablation ('Santa Test')...")
    ablation_out = {}
    for enc_name in ("c4_lejepa_d4", "zoobot_convnext_small", "c2_moco_d4"):
        X = _load_embeddings(enc_name, sel_idx)
        ablation_out[enc_name] = _causal_pole_ablation(
            X[:N_TRAIN], X[N_TRAIN:], sub_df, HEADLINE_TARGETS, rng
        )
        for tname, res in ablation_out[enc_name].items():
            k3 = res["ablations"]["k3"]
            print(
                f"  {enc_name:22s} {tname:8s} (base={res['base_prob']:.3f}): "
                f"clamp k=3 native drop={k3['native_drop']:+.4f} "
                f"(off={k3['native_offtarget_drift']:.4f}) | "
                f"rot drop={k3['rotated_drop']:+.4f}"
            )

    payload = {
        "meta": {
            "reference": "https://already-clean.goodfire.com (Cammarata, Goodfire, Oct 2026)",
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "n_rotations": N_ROTATIONS,
            "n_pole_audit_concepts": len(concept_names),
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "models": ALL_MODELS,
        "experiment_ab_models": models_out,
        "experiment_c_sae_vs_native": sae_comparison,
        "experiment_d_vit_mlp_vs_resid": mlp_out,
        "experiment_e_causal_pole_ablation": ablation_out,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    sz = OUT_JSON.stat().st_size / 1024
    print(f"[Phase 7C] Saved {OUT_JSON} ({sz:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
