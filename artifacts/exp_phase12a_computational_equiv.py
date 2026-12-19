"""Phase 12A — Computational Equivalence: Immediate Highest-Value Experiments
(P12.1 Cross-Layer Transplantation Atlas, P12.2 Transplantation Asymmetry Diagnostics,
P12.5 Layerwise Causal Rank Sweep, and P12.8 Displaced Galaxy Object-Centric Attention).

Strictly CPU-only (safe alongside active MPS training).
Uses a BRAND-NEW UNTOUCHED Phase 12 Confirmation split strictly disjoint from all
5,000 test galaxies used in Phases 7–11 (SHA-256 membership hashes recorded in JSON).

Outputs:
  docs/exp_v1/phase12a_computational_equiv.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase12a_computational_equiv.json"

CONCEPTS = [
    ("smooth", "t01_smooth_or_features_a01_smooth"),
    ("edge_on", "t02_edgeon_a04_yes"),
    ("bar", "t03_bar_a06_bar"),
    ("spiral", "t04_spiral_a08_spiral"),
    ("round", "t07_rounded_a16_completely_round"),
]
CONCEPT_KEYS = [c[0] for c in CONCEPTS]

SEED_OLD = 20261218
SEED_P12 = 20261219


def _sha256_ids(arr: np.ndarray) -> str:
    return hashlib.sha256(arr.astype(np.int64).tobytes()).hexdigest()[:16]


def _erank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = (s**2) / max(float((s**2).sum()), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _bootstrap_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = 500) -> list[float]:
    if len(vals) < 3:
        m = float(np.mean(vals)) if len(vals) else 0.0
        return [round(m, 4), round(m, 4)]
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _build_untouched_splits() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, dict]:
    """Build Anchor (train), Discovery (train), and a 100% UNTOUCHED Phase 12 Confirm split
    strictly disjoint from the 5,000 test galaxies used in Phases 7–11."""
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]

    # Reconstruct exact Phase 7–11 test indices to EXCLUDE them completely
    rng_old = np.random.default_rng(SEED_OLD)
    _ = rng_old.choice(39997, size=5000, replace=False)
    old_te = set((39997 + rng_old.choice(len(ids) - 39997, size=5000, replace=False)).tolist())
    untouched_pool = np.array([i for i in range(39997, len(ids)) if i not in old_te], dtype=np.int64)

    rng = np.random.default_rng(SEED_P12)
    # Disjoint Anchor & Discovery from train split
    tr_perm = rng.permutation(39997)
    anc_idx = np.sort(tr_perm[:2000])
    disc_idx = np.sort(tr_perm[2000:4500])
    conf_idx = np.sort(rng.choice(untouched_pool, size=2000, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)

    hashes = {
        "anchor_sha256": _sha256_ids(ids[anc_idx]),
        "discovery_sha256": _sha256_ids(ids[disc_idx]),
        "confirm_untouched_sha256": _sha256_ids(ids[conf_idx]),
        "overlap_with_phase7_11_test": int(len(set(conf_idx.tolist()) & old_te)),
    }
    assert hashes["overlap_with_phase7_11_test"] == 0
    return anc_idx, disc_idx, conf_idx, meta, hashes


def _load_fits_batch(
    ids_arr: np.ndarray, meta: pd.DataFrame, count: int
) -> tuple[torch.Tensor, np.ndarray, pd.DataFrame, list[np.ndarray]]:
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    sub = meta.loc[ids_arr]
    oids = sub["object_id"].to_numpy() if "object_id" in sub.columns else sub.index.to_numpy()
    norm_imgs, raw_imgs, kept = [], [], []
    for i in range(len(oids)):
        fp = PROBE_DIR / f"{int(oids[i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / asinh_q
        norm_imgs.append(((x - norm_mean) / norm_std).astype(np.float32))
        raw_imgs.append(raw)
        kept.append(i)
        if len(norm_imgs) >= count:
            break
    return torch.from_numpy(np.stack(norm_imgs, axis=0)), np.array(kept), sub.iloc[kept].copy(), raw_imgs


def _fit_probes(
    model_name: str, disc_idx: np.ndarray, ids: np.ndarray, meta: pd.DataFrame
) -> tuple[StandardScaler, dict[str, LogisticRegression]]:
    z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{model_name}/o1_embeddings.npz")
    X_tr = z["real"][disc_idx].astype(np.float32)
    sc = StandardScaler().fit(X_tr)
    Xs = sc.transform(X_tr)
    df = meta.loc[ids[disc_idx]]
    probes = {}
    for short, col in CONCEPTS:
        v = df[f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        probes[short] = LogisticRegression(C=0.5, max_iter=300, solver="lbfgs").fit(Xs[m], y)
    return sc, probes


def _extract_all_layers(enc: torch.nn.Module, imgs: torch.Tensor) -> list[torch.Tensor]:
    """Single cached forward pass returning list of 12 tensors, each (N, 256, 384)."""
    per_layer: list[list[torch.Tensor]] = [[] for _ in range(12)]
    with torch.no_grad():
        for s in range(0, len(imgs), 32):
            layers = enc.layer_tokens(imgs[s : s + 32])
            for li in range(12):
                per_layer[li].append(layers[li].cpu())
    return [torch.cat(lst, dim=0) for lst in per_layer]


def _run_from_layer(enc: torch.nn.Module, tok: torch.Tensor, start_layer: int) -> np.ndarray:
    """Continue frozen blocks[start_layer+1 .. 10] and return pooled (N, 384) at DEFAULT_LAYER=-2."""
    out = []
    with torch.no_grad():
        for s in range(0, len(tok), 32):
            h = tok[s : s + 32]
            for blk in enc.blocks[start_layer + 1 : -1]:
                h = blk(h)
            out.append(h.mean(dim=1).cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def _score_aucs(
    E_pool: np.ndarray, sc: StandardScaler, probes: dict[str, LogisticRegression], df: pd.DataFrame
) -> float:
    Es = sc.transform(E_pool)
    aucs = []
    for short, col in CONCEPTS:
        v = df[f"{col}_fraction"].to_numpy(np.float32)
        m = (v >= 0.7) | (v <= 0.3)
        y = (v[m] >= 0.5).astype(int)
        if int(y.sum()) < 6 or int((1 - y).sum()) < 6:
            continue
        aucs.append(float(roc_auc_score(y, probes[short].predict_proba(Es[m])[:, 1])))
    return float(np.mean(aucs))


# =============================================================================
# P12.8: DISPLACED GALAXY EXPERIMENT (OBJECT-CENTRIC ATTENTION VS POSITIONAL SHORTCUT)
# =============================================================================
def _p12_8_displaced_galaxy(
    encs: dict[str, torch.nn.Module],
    probes_map: dict[str, tuple[StandardScaler, dict[str, LogisticRegression]]],
    raw_imgs: list[np.ndarray],
    rng: np.random.Generator,
) -> dict:
    print("[Phase 12A / P12.8] Displaced Galaxy Experiment (Object-Tracking Coefficient)...")
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    n_disp = 48
    sub_raw = raw_imgs[:n_disp]

    def _shift_with_sky_pad(raw: np.ndarray, dy: int, dx: int) -> np.ndarray:
        """Translate image by (dy, dx) pixels, filling vacated borders with real sky statistics
        (median + MAD Gaussian noise) so there is zero wraparound or black-edge artefact."""
        _, H, W = raw.shape
        out = np.empty_like(raw)
        for b in range(3):
            border = np.concatenate([raw[b, :12, :].ravel(), raw[b, -12:, :].ravel()])
            med = float(np.median(border))
            mad = float(np.median(np.abs(border - med))) * 1.4826 + 1e-5
            out[b] = rng.normal(med, mad, size=(H, W)).astype(np.float32)
        src_y0, src_y1 = max(0, -dy), min(H, H - dy)
        src_x0, src_x1 = max(0, -dx), min(W, W - dx)
        dst_y0, dst_y1 = max(0, dy), min(H, H + dy)
        dst_x0, dst_x1 = max(0, dx), min(W, W + dx)
        out[:, dst_y0:dst_y1, dst_x0:dst_x1] = raw[:, src_y0:src_y1, src_x0:src_x1]
        return out

    def _norm_batch(raw_l: list[np.ndarray]) -> torch.Tensor:
        arr = [((np.arcsinh(q * r) / asinh_q) - norm_mean) / norm_std for r in raw_l]
        return torch.from_numpy(np.stack(arr, axis=0).astype(np.float32))

    # Transformations: clean (0,0), right (+32px = +2 tokens), left (-32px), down (+32px), diag (+24,+24), rot90
    shifts = [
        ("clean", 0, 0),
        ("shift_x_p32", 0, 32),
        ("shift_x_m32", 0, -32),
        ("shift_y_p32", 32, 0),
        ("shift_diag_24", 24, 24),
    ]
    batches = {}
    for sname, dy, dx in shifts:
        if dy == 0 and dx == 0:
            batches[sname] = _norm_batch(sub_raw)
        else:
            batches[sname] = _norm_batch([_shift_with_sky_pad(r, dy, dx) for r in sub_raw])
    batches["rot90"] = _norm_batch([np.rot90(r, k=1, axes=(1, 2)).copy() for r in sub_raw])

    # Token grid centres in pixel coordinates (patch size = 16 -> centres at 8, 24, ..., 248)
    gy, gx = np.mgrid[0:16, 0:16]
    px_y = (gy * 16.0 + 8.0).reshape(-1)
    px_x = (gx * 16.0 + 8.0).reshape(-1)

    def _attn_centroid_and_pool(enc: torch.nn.Module, imgs: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean attention key centroid (N, 2) at b10 in pixels, pooled emb (N, 384))."""
        cents, pools = [], []
        with torch.no_grad():
            for s in range(0, len(imgs), 32):
                h = enc.patch_embed_tokens(imgs[s : s + 32])
                for bi in range(10):
                    h = enc.blocks[bi](h)
                blk = enc.blocks[10]
                x = blk.norm1(h)
                b, n, c = x.shape
                qkv = blk.attn.qkv(x).reshape(b, n, 3, blk.attn.heads, blk.attn.head_dim).permute(2, 0, 3, 1, 4)
                w = F.softmax((qkv[0] @ qkv[1].transpose(-2, -1)) * (blk.attn.head_dim**-0.5), dim=-1)
                # Mean attention received by each key token across all queries & all 6 heads -> (b, 256)
                recv = w.mean(dim=(1, 2)).cpu().numpy()
                cy = recv @ px_y
                cx = recv @ px_x
                cents.append(np.stack([cy, cx], axis=1))
                h10 = blk(h)
                pools.append(h10.mean(dim=1).cpu().numpy().astype(np.float32))
        return np.concatenate(cents, axis=0), np.concatenate(pools, axis=0)

    out = {}
    for mname, enc in encs.items():
        sc, probes = probes_map[mname]
        c0, e0 = _attn_centroid_and_pool(enc, batches["clean"])
        p0 = {k: probes[k].predict_proba(sc.transform(e0))[:, 1] for k in CONCEPT_KEYS}

        # Fit 16D PCA on clean embeddings to measure core vs residual shift η_16
        pca16 = PCA(n_components=16, random_state=SEED_P12).fit(e0)
        U16 = pca16.components_.T  # (384, 16)

        m_res = {}
        track_coeffs = []
        for sname, dy, dx in shifts[1:]:
            cs, es = _attn_centroid_and_pool(enc, batches[sname])
            dc = cs - c0  # (N, 2) in pixels
            true_shift = np.array([float(dy), float(dx)], dtype=np.float32)
            # Object-tracking coefficient per galaxy: projection onto true shift / ||shift||^2
            alphas = (dc @ true_shift) / float(np.sum(true_shift**2))
            mean_alpha = float(np.mean(alphas))
            track_coeffs.append(mean_alpha)

            # Prediction stability
            ps = {k: probes[k].predict_proba(sc.transform(es))[:, 1] for k in CONCEPT_KEYS}
            prob_corrs = [float(np.corrcoef(p0[k], ps[k])[0, 1]) for k in CONCEPT_KEYS]
            prob_mae = float(np.mean([np.abs(p0[k] - ps[k]).mean() for k in CONCEPT_KEYS]))

            # Core16 vs total embedding displacement ratio η_16
            de = es - e0
            eta16 = float(((de @ U16) ** 2).sum() / max(float((de**2).sum()), 1e-8))

            m_res[sname] = {
                "true_shift_px": [dy, dx],
                "attn_centroid_shift_px": [round(float(dc[:, 0].mean()), 2), round(float(dc[:, 1].mean()), 2)],
                "object_tracking_coeff": round(mean_alpha, 4),
                "tracking_ci95": _bootstrap_ci(alphas, rng),
                "pred_corr_mean": round(float(np.mean(prob_corrs)), 4),
                "pred_mae": round(prob_mae, 4),
                "eta_16_core_frac": round(eta16, 4),
            }

        # Rot90 stability
        _, er = _attn_centroid_and_pool(enc, batches["rot90"])
        pr = {k: probes[k].predict_proba(sc.transform(er))[:, 1] for k in CONCEPT_KEYS}
        rot_corr = float(np.mean([np.corrcoef(p0[k], pr[k])[0, 1] for k in CONCEPT_KEYS]))
        m_res["rot90"] = {"pred_corr_mean": round(rot_corr, 4)}
        m_res["mean_object_tracking_coeff"] = round(float(np.mean(track_coeffs)), 4)
        out[mname] = m_res
        print(
            f"  {mname:14s} | Object-Tracking Coeff α={m_res['mean_object_tracking_coeff']:.3f} "
            f"(1.0=object-centric, 0.0=centre shortcut) | +32px shift pred r={m_res['shift_x_p32']['pred_corr_mean']:.3f} "
            f"| rot90 pred r={rot_corr:.3f} | η16={m_res['shift_x_p32']['eta_16_core_frac']:.3f}"
        )
    return out


# =============================================================================
# P12.5: LAYERWISE CAUSAL RANK SWEEP (H12.4: COMPRESSION THROUGH DEPTH)
# =============================================================================
def _p12_5_layerwise_causal_rank(
    encs: dict[str, torch.nn.Module],
    anc_layers: dict[str, list[torch.Tensor]],
    cf_layers: dict[str, list[torch.Tensor]],
    probes_map: dict[str, tuple[StandardScaler, dict[str, LogisticRegression]]],
    cf_df: pd.DataFrame,
) -> dict:
    print("[Phase 12A / P12.5] Layerwise Causal Rank Sweep across blocks {1, 3, 5, 7, 9}...")
    layers_to_test = [1, 3, 5, 7, 9]
    ks = [2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    out = {}

    for mname in ("c4_lejepa_d4", "c2_moco_d4"):
        enc = encs[mname]
        sc, probes = probes_map[mname]
        E_clean = cf_layers[mname][10].mean(dim=1).numpy().astype(np.float32)
        auc_nat = _score_aucs(E_clean, sc, probes, cf_df)
        m_rows = []
        for li in layers_to_test:
            H_anc = anc_layers[mname][li]
            H_cf = cf_layers[mname][li]
            anc_flat = H_anc[:, ::8, :].reshape(-1, 384).numpy()
            mu = anc_flat.mean(axis=0, keepdims=True)
            pca = PCA(n_components=128, random_state=SEED_P12).fit(anc_flat - mu)
            U = torch.from_numpy(pca.components_.T.astype(np.float32))
            mu_t = torch.from_numpy(mu.astype(np.float32))
            Hc = H_cf - mu_t
            er = _erank(anc_flat)

            k_curve = []
            for k in ks:
                Uk = U[:, :k]
                Hk = (Hc @ Uk) @ Uk.T
                auc_keep = _score_aucs(_run_from_layer(enc, Hk + mu_t, li), sc, probes, cf_df)
                auc_rem = _score_aucs(_run_from_layer(enc, H_cf - Hk, li), sc, probes, cf_df)
                S_k = (auc_keep - 0.5) / max(auc_nat - 0.5, 1e-6)
                N_k = (auc_nat - auc_rem) / max(auc_nat - 0.5, 1e-6)
                k_curve.append({"k": k, "S": round(S_k, 4), "N": round(N_k, 4), "auc_keep": round(auc_keep, 4)})

            d80 = next((r["k"] for r in k_curve if r["S"] >= 0.80), None)
            d90 = next((r["k"] for r in k_curve if r["S"] >= 0.90), None)
            d95 = next((r["k"] for r in k_curve if r["S"] >= 0.95), None)
            m_rows.append(
                {
                    "layer": li,
                    "token_erank": round(er, 2),
                    "d_causal_80": d80,
                    "d_causal_90": d90,
                    "d_causal_95": d95,
                    "curve": k_curve,
                }
            )
            print(f"  {mname:14s} b{li}: erank={er:5.1f} | d_causal(80/90/95%) = {d80}/{d90}/{d95}")
        out[mname] = {"native_auc": round(auc_nat, 4), "layers": m_rows}
    return out


# =============================================================================
# P12.1 & P12.2: CROSS-LAYER TRANSPLANTATION ATLAS & ASYMMETRY DIAGNOSTICS
# =============================================================================
def _p12_1_and_2_cross_layer_and_asymmetry(
    encs: dict[str, torch.nn.Module],
    anc_layers: dict[str, list[torch.Tensor]],
    cf_layers: dict[str, list[torch.Tensor]],
    probes_map: dict[str, tuple[StandardScaler, dict[str, LogisticRegression]]],
    anc_df: pd.DataFrame,
    cf_df: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[dict, dict]:
    print("[Phase 12A / P12.1] Cross-Layer Semantic Transplantation Atlas (6x6 depths)...")
    grid_layers = [1, 3, 5, 7, 9, 10]
    target_concepts = [("edge_on", "t02_edgeon_a04_yes"), ("round", "t07_rounded_a16_completely_round")]

    # Precompute concept directions at every grid layer for LeJEPA & MoCo on ANCHOR split
    layer_dirs: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for mname in ("c4_lejepa_d4", "c2_moco_d4"):
        layer_dirs[mname] = {}
        for li in grid_layers:
            X_a = anc_layers[mname][li].mean(dim=1).numpy().astype(np.float32)
            sc = StandardScaler().fit(X_a)
            Xs = sc.transform(X_a)
            layer_dirs[mname][li] = {}
            for short, col in target_concepts:
                v = anc_df[f"{col}_fraction"].to_numpy(np.float32)
                m = (v >= 0.65) | (v <= 0.30)
                y = (v[m] >= 0.65).astype(int)
                clf = LogisticRegression(C=0.2, max_iter=300, class_weight="balanced").fit(Xs[m], y)
                w = (clf.coef_[0] / (sc.scale_ + 1e-8)).astype(np.float32)
                w = w / (np.linalg.norm(w) + 1e-8)
                layer_dirs[mname][li][short] = torch.from_numpy(w)

    # Precompute clean probabilities on Confirm split
    base_probs = {}
    for mname in ("c4_lejepa_d4", "c2_moco_d4"):
        sc, probes = probes_map[mname]
        E_cl = cf_layers[mname][10].mean(dim=1).numpy().astype(np.float32)
        base_probs[mname] = {k: probes[k].predict_proba(sc.transform(E_cl))[:, 1] for k in CONCEPT_KEYS}

    # Build 6x6 matrices for LeJEPA -> MoCo and MoCo -> LeJEPA on edge_on & round
    atlas_out = {}
    for src, tgt in [("c4_lejepa_d4", "c2_moco_d4"), ("c2_moco_d4", "c4_lejepa_d4")]:
        pkey = f"{src}_to_{tgt}"
        atlas_out[pkey] = {}
        sc_t, probes_t = probes_map[tgt]
        enc_t = encs[tgt]
        for short, col in target_concepts:
            v = cf_df[f"{col}_fraction"].to_numpy(np.float32)
            donors = np.where(v >= 0.70)[0]
            recips = np.where(v <= 0.25)[0]
            n_p = min(len(donors), len(recips), 40)
            d_idx, r_idx = donors[:n_p], recips[:n_p]
            gap = float(np.mean(base_probs[tgt][short][d_idx] - base_probs[tgt][short][r_idx]))

            mat_gap = np.zeros((len(grid_layers), len(grid_layers)), dtype=np.float32)
            mat_dp = np.zeros((len(grid_layers), len(grid_layers)), dtype=np.float32)
            for si, ls in enumerate(grid_layers):
                A_anc = anc_layers[src][ls][:, ::8, :].reshape(-1, 384).numpy()
                Ac = A_anc - A_anc.mean(axis=0, keepdims=True)
                vc = layer_dirs[src][ls][short]
                diff_s = cf_layers[src][ls][d_idx] - cf_layers[src][ls][r_idx]
                delta_s = torch.einsum("ptd,d->pt", diff_s, vc).unsqueeze(-1) * vc.view(1, 1, -1)

                for ti, lt in enumerate(grid_layers):
                    B_anc = anc_layers[tgt][lt][:, ::8, :].reshape(-1, 384).numpy()
                    Bc = B_anc - B_anc.mean(axis=0, keepdims=True)
                    Q, s_sum = orthogonal_procrustes(Ac, Bc)
                    sc_al = float(s_sum / max(float((Ac**2).sum()), 1e-8))
                    delta_t = sc_al * (delta_s @ torch.from_numpy(Q.astype(np.float32)))

                    H_inj = cf_layers[tgt][lt][r_idx] + delta_t
                    E_out = (
                        H_inj.mean(dim=1).numpy().astype(np.float32)
                        if lt == 10
                        else _run_from_layer(enc_t, H_inj, lt)
                    )
                    p_after = probes_t[short].predict_proba(sc_t.transform(E_out))[:, 1]
                    dp = float(np.mean(p_after - base_probs[tgt][short][r_idx]))
                    mat_dp[si, ti] = round(dp, 4)
                    mat_gap[si, ti] = round(dp / max(gap, 1e-4), 4)

            best_flat = int(np.argmax(mat_gap))
            bs, bt = divmod(best_flat, len(grid_layers))
            atlas_out[pkey][short] = {
                "grid_layers": grid_layers,
                "n_pairs": n_p,
                "donor_recip_gap": round(gap, 4),
                "best_pair": [grid_layers[bs], grid_layers[bt]],
                "best_gap_frac": round(float(mat_gap[bs, bt]), 4),
                "diag_mean_gap_frac": round(float(np.mean(np.diag(mat_gap))), 4),
                "mat_gap_frac": mat_gap.tolist(),
                "mat_delta_p": mat_dp.tolist(),
            }
            print(
                f"  Atlas {pkey:28s} {short:7s}: peak (b{grid_layers[bs]}->b{grid_layers[bt]}) "
                f"= {mat_gap[bs, bt]*100:5.1f}% gap (diag mean={np.mean(np.diag(mat_gap))*100:5.1f}%)"
            )

    # =========================================================================
    # P12.2: EXPLAINING TRANSPLANTATION ASYMMETRY (at b6 -> b7..b10 on edge_on)
    # =========================================================================
    print("[Phase 12A / P12.2] Explaining Transplantation Asymmetry (Strength Sweep, Survival, Alignment)...")
    v_e = cf_df["t02_edgeon_a04_yes_fraction"].to_numpy(np.float32)
    d_idx = np.where(v_e >= 0.70)[0][:40]
    r_idx = np.where(v_e <= 0.25)[0][:40]
    n_p = min(len(d_idx), len(r_idx))
    d_idx, r_idx = d_idx[:n_p], r_idx[:n_p]

    # Use layer 5 (mid-depth) -> track survival through blocks 6, 7, 8, 9, 10!
    li = 5
    A_anc = anc_layers["c4_lejepa_d4"][li][:, ::8, :].reshape(-1, 384).numpy()
    B_anc = anc_layers["c2_moco_d4"][li][:, ::8, :].reshape(-1, 384).numpy()
    Ac = A_anc - A_anc.mean(axis=0, keepdims=True)
    Bc = B_anc - B_anc.mean(axis=0, keepdims=True)

    asym_out = {}
    alphas = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

    for direction, src, tgt, X_s, X_t in [
        ("LeJEPA_to_MoCo", "c4_lejepa_d4", "c2_moco_d4", Ac, Bc),
        ("MoCo_to_LeJEPA", "c2_moco_d4", "c4_lejepa_d4", Bc, Ac),
    ]:
        enc_t = encs[tgt]
        sc_t, probes_t = probes_map[tgt]
        vc = layer_dirs[src][li]["edge_on"]
        diff_s = cf_layers[src][li][d_idx] - cf_layers[src][li][r_idx]
        delta_s = torch.einsum("ptd,d->pt", diff_s, vc).unsqueeze(-1) * vc.view(1, 1, -1)

        # Compare Raw Procrustes vs Ridge Alignment
        Q_p, s_sum = orthogonal_procrustes(X_s, X_t)
        sc_p = float(s_sum / max(float((X_s**2).sum()), 1e-8))
        reg_al = Ridge(alpha=50.0, fit_intercept=False).fit(X_s, X_t)
        W_ridge = torch.from_numpy(reg_al.coef_.T.astype(np.float32))

        delta_proc = sc_p * (delta_s @ torch.from_numpy(Q_p.astype(np.float32)))
        delta_ridge = delta_s @ W_ridge
        gap = float(np.mean(base_probs[tgt]["edge_on"][d_idx] - base_probs[tgt]["edge_on"][r_idx]))

        # 1. Strength sweep alpha in [-2 .. +8] (Procrustes + Ridge at alpha=1)
        sweep = []
        for a in alphas:
            H_inj = cf_layers[tgt][li][r_idx] + a * delta_proc
            E_out = _run_from_layer(enc_t, H_inj, li)
            p_after = probes_t["edge_on"].predict_proba(sc_t.transform(E_out))[:, 1]
            dps = p_after - base_probs[tgt]["edge_on"][r_idx]
            sweep.append(
                {
                    "alpha": a,
                    "delta_p": round(float(dps.mean()), 4),
                    "ci95": _bootstrap_ci(dps, rng),
                    "gap_frac": round(float(dps.mean() / max(gap, 1e-4)), 4),
                }
            )

        # Ridge alignment at alpha=1.0
        E_ridge = _run_from_layer(enc_t, cf_layers[tgt][li][r_idx] + delta_ridge, li)
        dp_ridge = float(np.mean(probes_t["edge_on"].predict_proba(sc_t.transform(E_ridge))[:, 1] - base_probs[tgt]["edge_on"][r_idx]))

        # 2. Layer-by-layer signal survival ratio ||H'_l - H_l|| / ||H'_5 - H_5|| through b6..b10!
        h_clean = cf_layers[tgt][li][r_idx].clone()
        h_pert = h_clean + delta_proc
        norm0 = float(torch.linalg.norm(h_pert - h_clean)) + 1e-8
        survival = [{"layer": li, "rel_norm": 1.0}]
        with torch.no_grad():
            for blk_i in range(li + 1, 11):
                h_clean = enc_t.blocks[blk_i](h_clean)
                h_pert = enc_t.blocks[blk_i](h_pert)
                rel = float(torch.linalg.norm(h_pert - h_clean)) / norm0
                survival.append({"layer": blk_i, "rel_norm": round(rel, 4)})

        # 3. Relative perturbation magnitude ||delta_proc|| / ||H_tgt||
        rel_inj_mag = float(torch.linalg.norm(delta_proc) / (torch.linalg.norm(cf_layers[tgt][li][r_idx]) + 1e-8))

        asym_out[direction] = {
            "rel_injection_norm": round(rel_inj_mag, 4),
            "ridge_alpha1_delta_p": round(dp_ridge, 4),
            "ridge_alpha1_gap_frac": round(dp_ridge / max(gap, 1e-4), 4),
            "strength_sweep": sweep,
            "layer_survival": survival,
        }
        a1 = next(r for r in sweep if r["alpha"] == 1.0)
        a4 = next(r for r in sweep if r["alpha"] == 4.0)
        print(
            f"  Asymmetry {direction:15s} | inj_norm={rel_inj_mag:.3f} | "
            f"α=1: {a1['gap_frac']*100:+5.1f}% (Ridge: {dp_ridge/max(gap,1e-4)*100:+5.1f}%) | "
            f"α=4: {a4['gap_frac']*100:+5.1f}% | b10 survival={survival[-1]['rel_norm']:.2f}x"
        )

    return atlas_out, asym_out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED_P12 + 12)
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]

    anc_idx, disc_idx, conf_idx, meta, hashes = _build_untouched_splits()
    print(f"[Phase 12A] Untouched Confirm split verified (overlap w/ Phase 7-11 = {hashes['overlap_with_phase7_11_test']}).")

    X_anc_img, _, anc_df, _ = _load_fits_batch(ids[anc_idx], meta, count=140)
    X_cf_img, _, cf_df, cf_raw = _load_fits_batch(ids[conf_idx], meta, count=180)
    print(f"[Phase 12A] Loaded {len(X_anc_img)} Anchor + {len(X_cf_img)} Untouched Confirm FITS stamps.")

    encs = {
        "c4_lejepa_d4": load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu"),
        "c2_moco_d4": load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu"),
        "b1_beta0": load_frozen_encoder(ROOT / "runs/exp_v1/b1_beta0/encoder.pt", map_location="cpu"),
    }
    for e in encs.values():
        e.eval()

    probes_map = {m: _fit_probes(m, disc_idx, ids, meta) for m in encs}

    # Single cached all-12-layer extraction for LeJEPA & MoCo (reused across P12.1, P12.2, P12.5!)
    print("[Phase 12A] Caching all 12 layers for LeJEPA & MoCo-v3 (CPU)...")
    anc_layers = {m: _extract_all_layers(encs[m], X_anc_img) for m in ("c4_lejepa_d4", "c2_moco_d4")}
    cf_layers = {m: _extract_all_layers(encs[m], X_cf_img) for m in ("c4_lejepa_d4", "c2_moco_d4")}

    p12_8 = _p12_8_displaced_galaxy(encs, probes_map, cf_raw, rng)
    p12_5 = _p12_5_layerwise_causal_rank(encs, anc_layers, cf_layers, probes_map, cf_df)
    p12_1, p12_2 = _p12_1_and_2_cross_layer_and_asymmetry(
        encs, anc_layers, cf_layers, probes_map, anc_df, cf_df, rng
    )

    payload = {
        "meta": {
            "protocol": "Phase 12A (100% Untouched Confirm Split, strictly disjoint from Phases 7-11)",
            "split_hashes": hashes,
            "n_anchor_fits": len(X_anc_img),
            "n_confirm_fits": len(X_cf_img),
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "p12_8_displaced_galaxy": p12_8,
        "p12_5_layerwise_causal_rank": p12_5,
        "p12_1_cross_layer_atlas": p12_1,
        "p12_2_asymmetry_diagnostics": p12_2,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 12A] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
