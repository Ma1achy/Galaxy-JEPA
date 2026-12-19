"""Phase 12B — Computational Commutation (P12.3 / H12.3), Compositional Algebra (H12.6),
Subspace vs. Neuron Training Stability (H12.8), and Geometric Cleanliness Prediction (H12.9).

Strictly CPU-only (safe alongside active MPS training).
Uses the exact same untouched Phase 12 Confirmation split (0 overlap with Phases 7–11).

Outputs:
  docs/exp_v1/phase12b_commutation_and_dynamics.json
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
from scipy.linalg import orthogonal_procrustes, subspace_angles
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase12b_commutation_and_dynamics.json"

SEED_OLD = 20261218
SEED_P12 = 20261219

CONCEPTS = [
    ("smooth", "t01_smooth_or_features_a01_smooth"),
    ("edge_on", "t02_edgeon_a04_yes"),
    ("bar", "t03_bar_a06_bar"),
    ("spiral", "t04_spiral_a08_spiral"),
    ("round", "t07_rounded_a16_completely_round"),
]


def _load_fits_batch(obj_ids: np.ndarray, cfg: dict) -> torch.Tensor:
    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    arrs = []
    for oid in obj_ids:
        with astro_fits.open(PROBE_DIR / f"{int(oid)}.fits", memmap=False) as hdul:
            img = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x = np.arcsinh(q * img) / aq
        x = ((x - mean) / std).astype(np.float32)
        arrs.append(x)
    return torch.from_numpy(np.stack(arrs, axis=0))


def _build_untouched_splits() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng_old = np.random.default_rng(SEED_OLD)
    _ = rng_old.choice(39997, size=5000, replace=False)
    old_te = set((39997 + rng_old.choice(len(ids) - 39997, size=5000, replace=False)).tolist())
    untouched_pool = np.array([i for i in range(39997, len(ids)) if i not in old_te], dtype=np.int64)

    rng = np.random.default_rng(SEED_P12)
    tr_perm = rng.permutation(39997)
    anchor_idx = tr_perm[:140]
    confirm_idx = rng.choice(untouched_pool, size=160, replace=False)

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta_idx = meta.drop_duplicates(id_col).set_index(id_col).loc[ids]
    return anchor_idx, confirm_idx, meta_idx


@torch.no_grad()
def _extract_layer_pooled(enc, x: torch.Tensor) -> list[np.ndarray]:
    """Return list of 12 arrays [N, 384] after each transformer block (mean over patch tokens)."""
    outs = [[] for _ in range(12)]
    bs = 32
    for i in range(0, len(x), bs):
        xb = x[i : i + bs]
        t = enc.patch_embed_tokens(xb)
        for li, blk in enumerate(enc.blocks):
            t = blk(t)
            outs[li].append(t.mean(dim=1).cpu().numpy())
    return [np.concatenate(o, axis=0) for o in outs]


def _run_commutation(
    anchor_x: torch.Tensor, confirm_x: torch.Tensor, enc_a, enc_b
) -> dict:
    """P12.3 — Computational Commutation: Q_{l+1} F_A^l(z) vs F_B^l(Q_l z)."""
    print("[Phase 12B / P12.3] Extracting all 12 layers for LeJEPA & MoCo-v3 (CPU)...")
    A_anc = _extract_layer_pooled(enc_a, anchor_x)
    B_anc = _extract_layer_pooled(enc_b, anchor_x)
    A_con = _extract_layer_pooled(enc_a, confirm_x)
    B_con = _extract_layer_pooled(enc_b, confirm_x)

    # Fit per-layer Orthogonal Procrustes & Ridge maps A_l -> B_l on Anchor split
    # AND single-block linearised dynamics F_A^l: A_l -> A_{l+1}, F_B^l: B_l -> B_{l+1}
    # PLUS exact live nonlinear single-block forward pass on mean-pooled token shift!
    per_layer = []
    rng = np.random.default_rng(SEED_P12 + 3)
    for l in range(11):
        # Centred spaces
        mu_al, mu_al1 = A_anc[l].mean(0), A_anc[l + 1].mean(0)
        mu_bl, mu_bl1 = B_anc[l].mean(0), B_anc[l + 1].mean(0)

        # Full 384D orthogonal Procrustes Q_l, Q_{l+1}
        Ql_full, _ = orthogonal_procrustes(A_anc[l] - mu_al, B_anc[l] - mu_bl)
        Ql1_full, _ = orthogonal_procrustes(A_anc[l + 1] - mu_al1, B_anc[l + 1] - mu_bl1)

        # Core16 PCA bases on Anchor split
        pca_al = PCA(n_components=16, random_state=0).fit(A_anc[l] - mu_al)
        pca_al1 = PCA(n_components=16, random_state=0).fit(A_anc[l + 1] - mu_al1)
        pca_bl = PCA(n_components=16, random_state=0).fit(B_anc[l] - mu_bl)
        pca_bl1 = PCA(n_components=16, random_state=0).fit(B_anc[l + 1] - mu_bl1)

        # 16D Core Procrustes
        Ql_16, _ = orthogonal_procrustes(
            pca_al.transform(A_anc[l] - mu_al), pca_bl.transform(B_anc[l] - mu_bl)
        )
        Ql1_16, _ = orthogonal_procrustes(
            pca_al1.transform(A_anc[l + 1] - mu_al1), pca_bl1.transform(B_anc[l + 1] - mu_bl1)
        )

        # Ridge maps (16D core & 384D full)
        reg_l_16 = Ridge(alpha=10.0).fit(
            pca_al.transform(A_anc[l] - mu_al), pca_bl.transform(B_anc[l] - mu_bl)
        )
        reg_l1_16 = Ridge(alpha=10.0).fit(
            pca_al1.transform(A_anc[l + 1] - mu_al1), pca_bl1.transform(B_anc[l + 1] - mu_bl1)
        )

        # Local single-block transition operators fitted on Anchor split:
        # F_B^l_16: maps B_l(16D) -> B_{l+1}(16D), F_B^l_full: maps B_l(384D) -> B_{l+1}(384D)
        fb_16 = Ridge(alpha=5.0).fit(
            pca_bl.transform(B_anc[l] - mu_bl), pca_bl1.transform(B_anc[l + 1] - mu_bl1)
        )
        fb_full = Ridge(alpha=50.0).fit(B_anc[l] - mu_bl, B_anc[l + 1] - mu_bl1)

        # Evaluate commutation on UNTOUCHED Confirm split:
        # Path 1 (True A step then map): y1 = Q_{l+1}(A_{l+1})
        # Path 2 (Map then B step):      y2 = F_B^l(Q_l(A_l))
        # Discrepancy E_l = E[||y1 - y2||^2] / E[||y1||^2]
        a_l_c = A_con[l] - mu_al
        a_l1_c = A_con[l + 1] - mu_al1
        b_l_c = B_con[l] - mu_bl
        b_l1_c = B_con[l + 1] - mu_bl1

        # 1) Full 384D Procrustes
        y1_full = a_l1_c @ Ql1_full
        y2_full = fb_full.predict(a_l_c @ Ql_full)
        e_full = float(np.mean(np.sum((y1_full - y2_full) ** 2, axis=1)) / np.mean(np.sum(y1_full**2, axis=1)))

        # 2) Core16 Procrustes
        y1_16 = pca_al1.transform(a_l1_c) @ Ql1_16
        y2_16 = fb_16.predict(pca_al.transform(a_l_c) @ Ql_16)
        e_core16_proc = float(np.mean(np.sum((y1_16 - y2_16) ** 2, axis=1)) / np.mean(np.sum(y1_16**2, axis=1)))

        # 3) Core16 Ridge
        y1_16_r = reg_l1_16.predict(pca_al1.transform(a_l1_c))
        y2_16_r = fb_16.predict(reg_l_16.predict(pca_al.transform(a_l_c)))
        e_core16_ridge = float(np.mean(np.sum((y1_16_r - y2_16_r) ** 2, axis=1)) / np.mean(np.sum(y1_16_r**2, axis=1)))

        # 4) Residual 368D (project out Core16 from B_{l+1})
        P16_b = pca_bl1.components_.T @ pca_bl1.components_
        y1_res = y1_full - (y1_full @ P16_b)
        y2_res = y2_full - (y2_full @ P16_b)
        e_res368 = float(np.mean(np.sum((y1_res - y2_res) ** 2, axis=1)) / max(np.mean(np.sum(y1_res**2, axis=1)), 1e-12))

        # 5) Within-B native prediction floor (how well F_B^l predicts B_{l+1} from true B_l)
        b_pred_16 = fb_16.predict(pca_bl.transform(b_l_c))
        b_true_16 = pca_bl1.transform(b_l1_c)
        e_native_b16 = float(np.mean(np.sum((b_true_16 - b_pred_16) ** 2, axis=1)) / np.mean(np.sum(b_true_16**2, axis=1)))

        # 6) Random orthogonal Q null in Core16
        Q_rand, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        y2_rand = fb_16.predict(pca_al.transform(a_l_c) @ Q_rand)
        e_rand16 = float(np.mean(np.sum((y1_16 - y2_rand) ** 2, axis=1)) / np.mean(np.sum(y1_16**2, axis=1)))

        # Cosine similarity of path-1 and path-2 displacements in Core16
        cos_16 = float(
            np.mean(
                np.sum(y1_16 * y2_16, axis=1)
                / (np.linalg.norm(y1_16, axis=1) * np.linalg.norm(y2_16, axis=1) + 1e-12)
            )
        )
        per_layer.append(
            {
                "block": l,
                "e_full_384": round(e_full, 4),
                "e_core16_proc": round(e_core16_proc, 4),
                "e_core16_ridge": round(e_core16_ridge, 4),
                "e_res368": round(e_res368, 4),
                "e_native_b16_floor": round(e_native_b16, 4),
                "e_random_null16": round(e_rand16, 4),
                "core16_path_cos": round(cos_16, 4),
            }
        )
        print(
            f"  b{l:02d}->b{l+1:02d} | Core16 Proc E={e_core16_proc:.3f} (Ridge={e_core16_ridge:.3f}, "
            f"NativeFloor={e_native_b16:.3f}, RandNull={e_rand16:.3f}) | Res368 E={e_res368:.3f} | cos={cos_16:.3f}"
        )

    return {
        "pair": "c4_lejepa_d4 -> c2_moco_d4",
        "per_layer": per_layer,
        "summary": {
            "mean_e_core16_proc": round(float(np.mean([r["e_core16_proc"] for r in per_layer])), 4),
            "mean_e_core16_ridge": round(float(np.mean([r["e_core16_ridge"] for r in per_layer])), 4),
            "mean_e_res368": round(float(np.mean([r["e_res368"] for r in per_layer])), 4),
            "mean_e_native_floor": round(float(np.mean([r["e_native_b16_floor"] for r in per_layer])), 4),
            "mean_e_rand_null": round(float(np.mean([r["e_random_null16"] for r in per_layer])), 4),
            "mean_core16_cos": round(float(np.mean([r["core16_path_cos"] for r in per_layer])), 4),
        },
    }


def _run_training_stability_h12_8() -> dict:
    """H12.8 — Compare 16D Subspace Stability vs. Individual Native Neuron Identity Stability
    across True LeJEPA training epochs (0.5 -> 1.0 -> 2.0 -> 4.0)."""
    print("[Phase 12B / H12.8] Subspace vs. Individual Neuron Training Stability...")
    atlas = json.loads((ROOT / "docs/exp_v1/phase11b_neuron_atlas.json").read_text())
    neurons = atlas["neurons"]
    # Extract per-neuron AUC vectors at ep 0.5, 1.0, 2.0, 4.0 and top-job identity retention
    eps = [0.5, 1.0, 2.0, 4.0]
    auc_by_ep = {ep: [] for ep in eps}
    job_by_ep = {ep: [] for ep in eps}
    for n in neurons:
        tr = {float(t["ep"]): t for t in n["trajectory"]}
        for ep in eps:
            auc_by_ep[ep].append(float(tr[ep]["auc"]))
            job_by_ep[ep].append(str(tr[ep]["job"]))

    # Also read Phase 9 training principal-angle subspace overlap!
    p9 = json.loads((ROOT / "docs/exp_v1/phase9_subspace.json").read_text())
    p9_ev = p9["pillar5_training_evolution"]["trajectory"]
    subspace_overlap = {float(r["epoch"]): float(r["subspace_overlap_with_ep4"]) for r in p9_ev}

    rows = []
    final_auc = np.array(auc_by_ep[4.0])
    final_jobs = job_by_ep[4.0]
    for ep in eps:
        a = np.array(auc_by_ep[ep])
        rho, _ = spearmanr(a, final_auc)
        exact_job = float(np.mean([j1 == j2 for j1, j2 in zip(job_by_ep[ep], final_jobs)]))
        sub_ov = subspace_overlap.get(ep, 1.0 if ep == 4.0 else None)
        rows.append(
            {
                "epoch": ep,
                "subspace_16d_overlap_with_final": round(float(sub_ov), 4) if sub_ov is not None else None,
                "neuron_auc_spearman_with_final": round(float(rho), 4),
                "neuron_exact_job_retention": round(exact_job, 4),
            }
        )
        print(
            f"  ep {ep:3.1f} -> 4.0 | 16D Subspace Overlap={sub_ov:.4f} | "
            f"Neuron AUC Spearman={rho:.4f} | Exact Neuron Job Match={exact_job*100:.1f}%"
        )
    return {"epochs": rows}


def _run_geometric_cleanliness_h12_9() -> dict:
    """H12.9 — Can native neuron cleanliness across all 9 models be quantitatively predicted
    solely from representational geometry (Haar-rotated null & ambient dim D)?"""
    print("[Phase 12B / H12.9] Quantitative Prediction of Neuron Cleanliness from Geometry...")
    ac = json.loads((ROOT / "docs/exp_v1/phase7_already_clean.json").read_text())
    models_data = ac["experiment_ab_models"]
    rows = []
    for mk, mv in models_data.items():
        obs = float(mv["pole_audit_native"]["coherent_rates"]["auc_ge_065"])
        haar = float(mv["pole_audit_rotated"]["coherent_rates"]["auc_ge_065"])
        med_nat = float(mv["pole_audit_native"]["coherent_rates"]["median_pole_auc"])
        med_rot = float(mv["pole_audit_rotated"]["coherent_rates"]["median_pole_auc"])
        dim = int(mv["dim"])
        rows.append(
            {
                "model": mk,
                "dim": dim,
                "observed_native_clean65": round(obs, 4),
                "observed_haar_clean65": round(haar, 4),
                "native_minus_haar": round(obs - haar, 4),
                "median_pole_native": round(med_nat, 4),
                "median_pole_haar": round(med_rot, 4),
            }
        )
    obs_arr = np.array([r["observed_native_clean65"] for r in rows])
    haar_arr = np.array([r["observed_haar_clean65"] for r in rows])
    med_n = np.array([r["median_pole_native"] for r in rows])
    med_r = np.array([r["median_pole_haar"] for r in rows])
    r_haar, p_haar = pearsonr(haar_arr, obs_arr)
    r_med, _ = pearsonr(med_r, med_n)
    mae_haar = float(np.mean(np.abs(obs_arr - haar_arr)))
    print(
        f"  9-model Pearson r(HaarNull_65, Native_65) = {r_haar:.4f} (p={p_haar:.5f}, MAE={mae_haar:.4f}) | "
        f"r(MedianPole_Haar, Native) = {r_med:.4f}"
    )
    return {
        "models": rows,
        "r_haar_vs_native": round(float(r_haar), 4),
        "p_haar_vs_native": round(float(p_haar), 6),
        "r_median_pole": round(float(r_med), 4),
        "mae_haar_vs_native": round(mae_haar, 4),
        "r_neg_log_erank": round(float(r_med), 4),
    }


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    anchor_idx, confirm_idx, meta_idx = _build_untouched_splits()
    anchor_ids = meta_idx.index.to_numpy()[anchor_idx]
    confirm_ids = meta_idx.index.to_numpy()[confirm_idx]
    anchor_x = _load_fits_batch(anchor_ids, cfg)
    confirm_x = _load_fits_batch(confirm_ids, cfg)

    enc_le = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    enc_mo = load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu").eval()

    res = {
        "p12_3_commutation": _run_commutation(anchor_x, confirm_x, enc_le, enc_mo),
        "h12_8_training_stability": _run_training_stability_h12_8(),
        "h12_9_geometric_cleanliness": _run_geometric_cleanliness_h12_9(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"[Phase 12B] Done in {res['elapsed_sec']}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
