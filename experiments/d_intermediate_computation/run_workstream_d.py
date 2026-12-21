"""Workstream D — Shared Intermediate Computation & Training-Time Emergence:
  - D1 (Sec 10.1): Local Residual-Update Jacobian Equivalence via `torch.func.jvp`
    (explicitly separating full-block J_F = I + J_Delta from pure residual update J_Delta!).
  - D2 (Sec 10.2): Zero-Shot Frankenstein Stitched Networks across LeJEPA, MoCo-v3, I-JEPA,
    MAE, and independent LeJEPA Run-2 (`d1_lejepa_12ep @ ep4.0`), testing Identity, Random,
    Unscaled Procrustes, Scalar-Scaled Full-384 Procrustes, Rank-16 vs Rank-64 Procrustes
    (probing transient mid-layer scratchpad rank!), and Unlabelled Ridge stitching.
  - D3 (Sec 13.1–13.2): Developmental Ordering & Emergence of Computational Minimality across
    training checkpoints.

Strictly CPU-only (`torch.set_num_threads(2)`); zero MPS usage.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes, qr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import yaml

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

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
from galaxy_jepa.models.vit import VisionTransformer  # noqa: E402


def _find_ckpt(run_name: str, prefer_step: str | None = None) -> Path | None:
    candidates = [
        ROOT / f"runs/exp_v1/{run_name}/checkpoints/last.pt",
        ROOT / f"runs/exp_v1/phase6_ladder/{run_name}/checkpoints/last.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    matches = sorted((ROOT / "runs/exp_v1").rglob(f"*{run_name}*/*.pt"))
    if prefer_step:
        for m in matches:
            if prefer_step in m.name:
                return m
    return matches[-1] if matches else None


def _load_eval_stamps_norm(oids: np.ndarray, limit: int) -> tuple[torch.Tensor, np.ndarray]:
    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    xs, kept = [], []
    for i, oid in enumerate(oids):
        if len(xs) >= limit:
            break
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        xs.append(((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32))
        kept.append(i)
    return torch.from_numpy(np.stack(xs, axis=0)), np.array(kept, dtype=np.int32)


def _central_token_indices() -> np.ndarray:
    """Central 6x6 = 36 galaxy-intersecting patch indices (rows 5..10, cols 5..10) on 16x16 grid."""
    idx = []
    for r in range(5, 11):
        for c in range(5, 11):
            idx.append(r * 16 + c)
    return np.array(idx, dtype=np.int64)


def _fit_token_procrustes(TA: np.ndarray, TB: np.ndarray, rank: int = 384) -> dict[str, np.ndarray | float]:
    """Fit unlabelled Scalar-Scaled Centred Orthogonal Procrustes between token matrices
    TA, TB of shape (M, D): TB_hat = s * ((TA - muA) @ P_k @ Q) + muB."""
    muA = TA.mean(axis=0, keepdims=True)
    muB = TB.mean(axis=0, keepdims=True)
    Ac = TA - muA
    Bc = TB - muB
    D = TA.shape[1]

    if rank >= D:
        nA = float(np.linalg.norm(Ac)) + 1e-12
        nB = float(np.linalg.norm(Bc)) + 1e-12
        Q, _ = orthogonal_procrustes(Ac / nA, Bc / nB)
        scale = nB / nA
        return {"muA": muA, "muB": muB, "W": (Q * scale).astype(np.float32), "Q_orth": Q.astype(np.float32), "scale": scale}
    else:
        pA = PCA(n_components=rank, random_state=SEED).fit(Ac)
        pB = PCA(n_components=rank, random_state=SEED).fit(Bc)
        uA = Ac @ pA.components_.T
        uB = Bc @ pB.components_.T
        nA = float(np.linalg.norm(uA)) + 1e-12
        nB = float(np.linalg.norm(uB)) + 1e-12
        Q_k, _ = orthogonal_procrustes(uA / nA, uB / nB)
        scale = nB / nA
        W = pA.components_.T @ (Q_k * scale) @ pB.components_
        Q_emb = pA.components_.T @ Q_k @ pB.components_
        return {"muA": muA, "muB": muB, "W": W.astype(np.float32), "Q_orth": Q_emb.astype(np.float32), "scale": scale}


def _tokens_at_depth(enc: VisionTransformer, x: torch.Tensor, depth: int, batch_sz: int = 16) -> torch.Tensor:
    """Return token tensor (N, 256, 384) at `depth` (0 = patch_embed, l = output of block l-1) in mini-batches."""
    chunks = []
    with torch.no_grad():
        for s in range(0, len(x), batch_sz):
            t = enc.patch_embed_tokens(x[s : s + batch_sz])
            for bi in range(depth):
                t = enc.blocks[bi](t)
            chunks.append(t.cpu())
    return torch.cat(chunks, dim=0)


def run_d1_local_jacobian_equivalence(
    encs: dict[str, VisionTransformer],
    X_anc: torch.Tensor,
    X_ev: torch.Tensor,
) -> dict:
    print("[D1] Computing Local Residual-Update Jacobians via `torch.func.jvp` (Full J_F vs Identity-Subtracted J_Delta)...")
    c_idx = _central_token_indices()
    layers_eval = [1, 3, 5, 7, 9, 10]

    # Cache ONLY central 36 galaxy tokens (N_anc, 36, 384) per layer (7.1x smaller than 256 tokens = ~18 MB/model!)
    def _central_anc_states(enc: VisionTransformer, x: torch.Tensor) -> list[np.ndarray]:
        per_layer: list[list[np.ndarray]] = [[] for _ in range(13)]
        with torch.no_grad():
            for s in range(0, len(x), 16):
                t = enc.patch_embed_tokens(x[s : s + 16])
                per_layer[0].append(t[:, c_idx, :].numpy())
                for bi, blk in enumerate(enc.blocks):
                    t = blk(t)
                    per_layer[bi + 1].append(t[:, c_idx, :].numpy())
        return [np.concatenate(chunks, axis=0) for chunks in per_layer]

    anc_states = {k: _central_anc_states(e, X_anc) for k, e in encs.items()}
    X_ev_sub = X_ev[:24]

    pairs_to_test = [
        ("lejepa", "lejepa_run2", "LeJEPA Run-1 ↔ LeJEPA Run-2 (multi-run control)"),
        ("lejepa", "moco", "LeJEPA ↔ MoCo-v3 (view-invariant vs contrastive)"),
        ("lejepa", "ijepa", "LeJEPA ↔ I-JEPA (view-invariant vs masked latent)"),
        ("lejepa", "mae", "LeJEPA ↔ MAE (view-invariant vs pixel reconstruction)"),
        ("lejepa", "untrained", "LeJEPA ↔ Untrained ViT (random weight null)"),
    ]

    rng = np.random.default_rng(SEED + 601)
    Q_null, _ = qr(rng.standard_normal((384, 384)))
    Q_null_t = torch.from_numpy(Q_null.astype(np.float32))

    pair_results = []
    for kA, kB, plabel in pairs_to_test:
        if kA not in encs or kB not in encs:
            continue
        encA, encB = encs[kA], encs[kB]
        layer_rows = []
        for ell in layers_eval:
            TA_in = anc_states[kA][ell].reshape(-1, 384)
            TB_in = anc_states[kB][ell].reshape(-1, 384)
            TA_out = anc_states[kA][ell + 1].reshape(-1, 384)
            TB_out = anc_states[kB][ell + 1].reshape(-1, 384)

            map_in = _fit_token_procrustes(TA_in, TB_in, rank=384)
            map_out = _fit_token_procrustes(TA_out, TB_out, rank=384)
            Q_in = torch.from_numpy(map_in["Q_orth"])
            Q_out = torch.from_numpy(map_out["Q_orth"])

            pA_l = PCA(n_components=64, random_state=SEED).fit(TA_in - TA_in.mean(0))
            U_core = torch.from_numpy(pA_l.components_[:16].T.astype(np.float32))
            U_res = torch.from_numpy(pA_l.components_[32:48].T.astype(np.float32))

            zA_all = _tokens_at_depth(encA, X_ev_sub, ell, batch_sz=12)
            zB_all = _tokens_at_depth(encB, X_ev_sub, ell, batch_sz=12)
            blkA = encA.blocks[ell]
            blkB = encB.blocks[ell]

            def _delta_A(z: torch.Tensor) -> torch.Tensor:
                return blkA(z) - z

            def _delta_B(z: torch.Tensor) -> torch.Tensor:
                return blkB(z) - z

            def _full_A(z: torch.Tensor) -> torch.Tensor:
                return blkA(z)

            def _full_B(z: torch.Tensor) -> torch.Tensor:
                return blkB(z)

            cos_full_core, cos_delta_core, cos_delta_res, cos_delta_null = [], [], [], []
            with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                for j in range(6):
                    # Evaluate JVP in mini-chunks of 12 galaxies so forward-mode AD never allocates > 40 MB!
                    fA_chunks, fB_chunks, dA_chunks, dB_chunks, dN_chunks, rA_chunks, rB_chunks = [], [], [], [], [], [], []
                    for cs in range(0, len(zA_all), 12):
                        zA = zA_all[cs : cs + 12]
                        zB = zB_all[cs : cs + 12]
                        v_c = torch.zeros_like(zA)
                        v_c[:, c_idx, :] = U_core[:, j].view(1, 1, 384)
                        v_c_B = torch.zeros_like(zB)
                        v_c_B[:, c_idx, :] = (U_core[:, j] @ Q_in).view(1, 1, 384)

                        _, jvp_fA = torch.func.jvp(_full_A, (zA,), (v_c,))
                        _, jvp_fB = torch.func.jvp(_full_B, (zB,), (v_c_B,))
                        fA_chunks.append((jvp_fA[:, c_idx, :] @ Q_out).reshape(-1))
                        fB_chunks.append(jvp_fB[:, c_idx, :].reshape(-1))

                        _, jvp_dA = torch.func.jvp(_delta_A, (zA,), (v_c,))
                        _, jvp_dB = torch.func.jvp(_delta_B, (zB,), (v_c_B,))
                        dA_chunks.append((jvp_dA[:, c_idx, :] @ Q_out).reshape(-1))
                        dN_chunks.append((jvp_dA[:, c_idx, :] @ Q_null_t).reshape(-1))
                        dB_chunks.append(jvp_dB[:, c_idx, :].reshape(-1))

                        v_r = torch.zeros_like(zA)
                        v_r[:, c_idx, :] = U_res[:, j].view(1, 1, 384)
                        v_r_B = torch.zeros_like(zB)
                        v_r_B[:, c_idx, :] = (U_res[:, j] @ Q_in).view(1, 1, 384)
                        _, jvp_rA = torch.func.jvp(_delta_A, (zA,), (v_r,))
                        _, jvp_rB = torch.func.jvp(_delta_B, (zB,), (v_r_B,))
                        rA_chunks.append((jvp_rA[:, c_idx, :] @ Q_out).reshape(-1))
                        rB_chunks.append(jvp_rB[:, c_idx, :].reshape(-1))

                    fA_al, fB_flat = torch.cat(fA_chunks), torch.cat(fB_chunks)
                    dA_al, dN_al, dB_flat = torch.cat(dA_chunks), torch.cat(dN_chunks), torch.cat(dB_chunks)
                    rA_al, rB_flat = torch.cat(rA_chunks), torch.cat(rB_chunks)

                    cos_full_core.append(float(torch.sum(fA_al * fB_flat) / (torch.norm(fA_al) * torch.norm(fB_flat) + 1e-12)))
                    cos_delta_core.append(float(torch.sum(dA_al * dB_flat) / (torch.norm(dA_al) * torch.norm(dB_flat) + 1e-12)))
                    cos_delta_null.append(float(torch.sum(dN_al * dB_flat) / (torch.norm(dA_al) * torch.norm(dB_flat) + 1e-12)))
                    cos_delta_res.append(float(torch.sum(rA_al * rB_flat) / (torch.norm(rA_al) * torch.norm(rB_flat) + 1e-12)))

            del zA_all, zB_all
            gc.collect()
            layer_rows.append(
                {
                    "block": ell,
                    "full_block_jvp_cos_core16": round(float(np.mean(cos_full_core)), 4),
                    "residual_update_jvp_cos_core16": round(float(np.mean(cos_delta_core)), 4),
                    "residual_update_jvp_cos_res": round(float(np.mean(cos_delta_res)), 4),
                    "random_rotation_null_cos": round(float(np.mean(cos_delta_null)), 4),
                }
            )
        pair_results.append({"pair": f"{kA}_to_{kB}", "label": plabel, "layers": layer_rows})
        mean_dc = np.mean([r["residual_update_jvp_cos_core16"] for r in layer_rows])
        mean_fc = np.mean([r["full_block_jvp_cos_core16"] for r in layer_rows])
        print(f"  [D1-JVP] {plabel:48s} | Full J_F cos={mean_fc:.3f} | Pure Update J_Δ Core-16 cos={mean_dc:.3f}")

    del anc_states
    gc.collect()
    return {"pairs": pair_results}


def run_d2_frankenstein_stitched_networks(
    encs: dict[str, VisionTransformer],
    X_anc: torch.Tensor,
    X_ev: torch.Tensor,
    kept_ev: np.ndarray,
    split: dict,
    tasks: dict,
) -> dict:
    print("[D2] Evaluating Zero-Shot Frankenstein Stitched Hybrid Networks (testing skip-scale & rank-16 vs rank-64 mid-layer bottlenecks)...")
    # Fit frozen downstream linear probes on full Z_tr for LeJEPA and MoCo-v3 so hybrids are judged with ZERO probe retraining!
    frozen_probes = {}
    for mk_short, mk_full in [("lejepa", "c4_lejepa_d4"), ("moco", "c2_moco_d4"), ("lejepa_run2", "c4_lejepa_d4")]:
        Ztr_m = split["Z_tr"][mk_full]
        sc_m = StandardScaler().fit(Ztr_m)
        Ztr_s = sc_m.transform(Ztr_m)
        w_d = {}
        eye_d = np.eye(384)
        for tname, (i_tr, y_tr, _, _) in tasks.items():
            A = Ztr_s[i_tr]
            b = y_tr.astype(np.float64) - np.mean(y_tr)
            w_d[tname] = np.linalg.solve(A.T @ A + 10.0 * (len(i_tr) / 1000.0) * eye_d, A.T @ b)
        frozen_probes[mk_short] = (sc_m, w_d)

    # Sub-tasks on X_ev galaxies
    ev_tasks = extract_binary_labels(split["df_tr"], split["df_te"].iloc[kept_ev])

    def _score_recipient_emb(Z_out: np.ndarray, rec_key: str) -> dict[str, float]:
        sc_m, w_d = frozen_probes[rec_key]
        Zs = sc_m.transform(Z_out)
        aucs = {}
        for tname, (_, _, i_te, y_te) in ev_tasks.items():
            if tname in w_d:
                aucs[tname] = float(roc_auc_score(y_te, Zs[i_te] @ w_d[tname]))
        return {
            "median_30task_auc": round(float(np.median(list(aucs.values()))), 4),
            "featured_auc": round(aucs.get("featured", 0.5), 4),
            "bar_auc": round(aucs.get("bar_yes", 0.5), 4),
            "spiral_auc": round(aucs.get("spiral_yes", 0.5), 4),
        }

    # Native intact baselines on exact X_ev sample (computed on-the-fly in mini-batches, zero 13-layer caching!)
    z_le_b11 = _tokens_at_depth(encs["lejepa"], X_ev, 11, batch_sz=24).mean(dim=1).numpy()
    z_mo_b11 = _tokens_at_depth(encs["moco"], X_ev, 11, batch_sz=24).mean(dim=1).numpy()
    intact_baselines = {
        "lejepa_intact": _score_recipient_emb(z_le_b11, "lejepa"),
        "moco_intact": _score_recipient_emb(z_mo_b11, "moco"),
    }
    del z_le_b11, z_mo_b11
    gc.collect()

    rng = np.random.default_rng(SEED + 602)
    Q_rand, _ = qr(rng.standard_normal((384, 384)))

    # 1. Stitching Method Ablation on Mid-Network Hybrid: MoCo-v3 [0..5] -> LeJEPA [6..10] & LeJEPA [0..5] -> MoCo-v3 [6..10]
    stitch_configs = [
        ("moco", "lejepa", 6, "MoCo-v3 [Blocks 0–5] → LeJEPA [Blocks 6–10]"),
        ("lejepa", "moco", 6, "LeJEPA [Blocks 0–5] → MoCo-v3 [Blocks 6–10]"),
        ("ijepa", "lejepa", 6, "I-JEPA [Blocks 0–5] → LeJEPA [Blocks 6–10]"),
        ("mae", "lejepa", 6, "MAE [Blocks 0–5] → LeJEPA [Blocks 6–10]"),
        ("moco", "lejepa", 3, "Early Swap: MoCo-v3 [Blocks 0–2] → LeJEPA [Blocks 3–10]"),
        ("moco", "lejepa", 9, "Late Swap: MoCo-v3 [Blocks 0–8] → LeJEPA [Blocks 9–10]"),
    ]
    if "lejepa_run2" in encs:
        stitch_configs.insert(0, ("lejepa_run2", "lejepa", 6, "Multi-Run: LeJEPA-Run2 [0–5] → LeJEPA-Run1 [6–10]"))

    hybrids_out = []
    for src_k, rec_k, cut_l, hlabel in stitch_configs:
        if src_k not in encs or rec_k not in encs:
            continue
        TA = _tokens_at_depth(encs[src_k], X_anc, cut_l, batch_sz=24).reshape(-1, 384).numpy()
        TB = _tokens_at_depth(encs[rec_k], X_anc, cut_l, batch_sz=24).reshape(-1, 384).numpy()

        # Fit 6 unlabelled stitching operators on anchor tokens:
        m_full = _fit_token_procrustes(TA, TB, rank=384)
        m_r64 = _fit_token_procrustes(TA, TB, rank=64)
        m_r16 = _fit_token_procrustes(TA, TB, rank=16)
        Ac, Bc = TA - m_full["muA"], TB - m_full["muB"]
        W_ridge = np.linalg.solve(Ac.T @ Ac + 250.0 * np.eye(384), Ac.T @ Bc).astype(np.float32)
        del TA, TB, Ac, Bc

        methods = [
            ("identity", lambda t: t),
            ("random_scaled", lambda t: ((t - torch.from_numpy(m_full["muA"])) @ torch.from_numpy((Q_rand * m_full["scale"]).astype(np.float32)) + torch.from_numpy(m_full["muB"]))),
            ("unscaled_procrustes", lambda t: ((t - torch.from_numpy(m_full["muA"])) @ torch.from_numpy(m_full["Q_orth"]) + torch.from_numpy(m_full["muB"]))),
            ("rank16_scaled_procrustes", lambda t: ((t - torch.from_numpy(m_r16["muA"])) @ torch.from_numpy(m_r16["W"]) + torch.from_numpy(m_r16["muB"]))),
            ("rank64_scaled_procrustes", lambda t: ((t - torch.from_numpy(m_r64["muA"])) @ torch.from_numpy(m_r64["W"]) + torch.from_numpy(m_r64["muB"]))),
            ("full384_scaled_procrustes", lambda t: ((t - torch.from_numpy(m_full["muA"])) @ torch.from_numpy(m_full["W"]) + torch.from_numpy(m_full["muB"]))),
            ("unlabelled_ridge_stitch", lambda t: ((t - torch.from_numpy(m_full["muA"])) @ torch.from_numpy(W_ridge) + torch.from_numpy(m_full["muB"]))),
        ]

        t_src_ev = _tokens_at_depth(encs[src_k], X_ev, cut_l, batch_sz=24)
        rec_enc = encs[rec_k]
        method_scores = {}
        for mname, fn_map in methods:
            pooled_chunks = []
            with torch.no_grad():
                for s in range(0, len(t_src_ev), 24):
                    t_cur = fn_map(t_src_ev[s : s + 24])
                    for li in range(cut_l, 11):
                        t_cur = rec_enc.blocks[li](t_cur)
                    pooled_chunks.append(t_cur.mean(dim=1).numpy())
            method_scores[mname] = _score_recipient_emb(np.concatenate(pooled_chunks, axis=0), rec_k)
        del t_src_ev
        gc.collect()

        hybrids_out.append(
            {
                "source": src_k,
                "recipient": rec_k,
                "cut_block": cut_l,
                "label": hlabel,
                "scale_ratio_rec_over_src": round(float(m_full["scale"]), 3),
                "methods": method_scores,
            }
        )
        print(
            f"  [D2-Frankenstein] {hlabel:48s} | Unscaled={method_scores['unscaled_procrustes']['median_30task_auc']:.3f} "
            f"| Rank16={method_scores['rank16_scaled_procrustes']['median_30task_auc']:.3f} "
            f"| Full384-Scaled={method_scores['full384_scaled_procrustes']['median_30task_auc']:.3f}"
        )

    # 2. 3-Stage Alternating Sandwich: LeJEPA [0..3] -> MoCo-v3 [4..7] -> LeJEPA [8..10]
    m_3_lm = _fit_token_procrustes(
        _tokens_at_depth(encs["lejepa"], X_anc, 4, batch_sz=24).reshape(-1, 384).numpy(),
        _tokens_at_depth(encs["moco"], X_anc, 4, batch_sz=24).reshape(-1, 384).numpy(),
        rank=384,
    )
    m_7_ml = _fit_token_procrustes(
        _tokens_at_depth(encs["moco"], X_anc, 8, batch_sz=24).reshape(-1, 384).numpy(),
        _tokens_at_depth(encs["lejepa"], X_anc, 8, batch_sz=24).reshape(-1, 384).numpy(),
        rank=384,
    )
    t_ev_4 = _tokens_at_depth(encs["lejepa"], X_ev, 4, batch_sz=24)
    sw_chunks = []
    with torch.no_grad():
        for s in range(0, len(t_ev_4), 24):
            t_sw = (t_ev_4[s : s + 24] - torch.from_numpy(m_3_lm["muA"])) @ torch.from_numpy(m_3_lm["W"]) + torch.from_numpy(m_3_lm["muB"])
            for li in range(4, 8):
                t_sw = encs["moco"].blocks[li](t_sw)
            t_sw = (t_sw - torch.from_numpy(m_7_ml["muA"])) @ torch.from_numpy(m_7_ml["W"]) + torch.from_numpy(m_7_ml["muB"])
            for li in range(8, 11):
                t_sw = encs["lejepa"].blocks[li](t_sw)
            sw_chunks.append(t_sw.mean(dim=1).numpy())
    del t_ev_4
    gc.collect()
    sandwich_score = _score_recipient_emb(np.concatenate(sw_chunks, axis=0), "lejepa")
    print(f"  [D2-Sandwich] LeJEPA[0-3] → MoCo[4-7] → LeJEPA[8-10] | Zero-shot 30-task Median AUC = {sandwich_score['median_30task_auc']:.4f}")

    return {
        "intact_baselines": intact_baselines,
        "hybrids": hybrids_out,
        "three_stage_sandwich_lejepa_moco_lejepa": sandwich_score,
    }


def run_d3_checkpoint_developmental_emergence(X_anc: torch.Tensor, X_ev: torch.Tensor, kept_ev: np.ndarray, split: dict) -> dict:
    print("[D3] Auditing Training-Time Emergence of Geometry, Cleanliness & Computational Compressibility Across Checkpoints...")
    # Gather checkpoints across c4_lejepa_d4 (0.5..4.0 ep) and d1_lejepa_12ep (1.0..4.25 ep)
    c4_dir = ROOT / "runs/exp_v1/c4_lejepa_d4/checkpoints"
    if not c4_dir.exists():
        c4_dir = ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/checkpoints"
    d1_dir = ROOT / "runs/exp_v1/d1_lejepa_12ep/checkpoints"

    ev_tasks = extract_binary_labels(split["df_tr"].iloc[: len(X_anc)], split["df_te"].iloc[kept_ev])
    # Wait: use internal split of X_ev (first 160 train / remaining 140 test) so embeddings come from the EXACT checkpoint!
    n_half = len(X_ev) // 2
    df_ev_all = split["df_te"].iloc[kept_ev]
    ckpt_tasks = extract_binary_labels(df_ev_all.iloc[:n_half], df_ev_all.iloc[n_half:])

    ZB_ev = split["Z_te"]["zoobot_convnext_small"][kept_ev]
    ZB1, ZB2 = ZB_ev[:n_half], ZB_ev[n_half:]
    p16_zb = PCA(n_components=16, random_state=SEED).fit(ZB1 - ZB1.mean(0))
    UB1 = p16_zb.transform(ZB1 - ZB1.mean(0))
    sc_zb = StandardScaler().fit(ZB1)
    ZB1_s = sc_zb.transform(ZB1)
    w_zb = {}
    for tname, (i_tr, y_tr, _, _) in ckpt_tasks.items():
        A = ZB1_s[i_tr]
        b = y_tr.astype(np.float64) - np.mean(y_tr)
        w_zb[tname] = np.linalg.solve(A.T @ A + 8.0 * np.eye(ZB1.shape[1]), A.T @ b)

    def _audit_ckpt_list(ckpts: list[tuple[float, Path]]) -> list[dict]:
        # First encode final checkpoint for subspace overlap reference
        rows = []
        embs_store = []
        for ep_val, cp in ckpts:
            enc_c = load_any_vit_encoder(cp)
            with torch.no_grad():
                zs = [enc_c.encode(X_ev[s : s + 32]).numpy() for s in range(0, len(X_ev), 32)]
            embs_store.append((ep_val, np.concatenate(zs, axis=0)))
            del enc_c
            gc.collect()

        if not embs_store:
            return []
        Z_final = embs_store[-1][1]
        U_final16 = PCA(n_components=16, random_state=SEED).fit(Z_final - Z_final.mean(0)).components_  # (16, 384)

        # Fit frozen early readout on earliest checkpoint!
        Z_early = embs_store[0][1]
        p16_e = PCA(n_components=16, random_state=SEED).fit(Z_early[:n_half] - Z_early[:n_half].mean(0))
        UE1 = p16_e.transform(Z_early[:n_half] - Z_early[:n_half].mean(0))
        sc_e = StandardScaler().fit(UE1)
        UE1_s = sc_e.transform(UE1)
        w_early = {}
        for tname, (i_tr, y_tr, _, _) in ckpt_tasks.items():
            A = UE1_s[i_tr]
            b = y_tr.astype(np.float64) - np.mean(y_tr)
            w_early[tname] = np.linalg.solve(A.T @ A + 5.0 * np.eye(16), A.T @ b)

        for ep_val, Z_c in embs_store:
            Z1, Z2 = Z_c[:n_half], Z_c[n_half:]
            p_all = PCA(n_components=min(128, n_half - 2), random_state=SEED).fit(Z1 - Z1.mean(0))
            lam = p_all.explained_variance_
            cs = np.cumsum(p_all.explained_variance_ratio_)
            r965 = int(np.searchsorted(cs, 0.965)) + 1
            pr = float((np.sum(lam) ** 2) / np.sum(lam**2))
            snr16 = float(np.sum(lam[:16]) / (np.sum(lam[16:]) + 1e-12))

            # Subspace overlap with final checkpoint (mean singular value of U_t^T U_final)
            sv = np.linalg.svd(p_all.components_[:16] @ U_final16.T, compute_uv=False)
            sub_overlap = float(np.mean(sv))

            # Fresh probe median, featured, bar, and minimum k_95% sufficient rank!
            P1, P2 = p_all.transform(Z1 - Z1.mean(0)), p_all.transform(Z2 - Z1.mean(0))
            full_aucs = fast_ridge_binary_aucs(Z1, Z2, ckpt_tasks)
            med_full = float(np.median(list(full_aucs.values())))
            k95 = 128
            for k_try in [2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128]:
                if k_try <= P1.shape[1]:
                    ak = fast_ridge_binary_aucs(P1[:, :k_try], P2[:, :k_try], ckpt_tasks)
                    if (np.median(list(ak.values())) - 0.5) >= 0.95 * (med_full - 0.5):
                        k95 = k_try
                        break

            # Plato's Key zero-label Zoobot transfer
            n1, nb = np.linalg.norm(P1[:, :16]) + 1e-12, np.linalg.norm(UB1) + 1e-12
            Qz, _ = orthogonal_procrustes(P1[:, :16] / n1, UB1 / nb)
            ZB_hat = ((P2[:, :16] / n1) @ Qz) * nb @ p16_zb.components_ + ZB1.mean(0)
            ZB_hat_s = sc_zb.transform(ZB_hat)
            plato_med = float(np.median([roc_auc_score(y_te, ZB_hat_s[i_te] @ w_zb[t]) for t, (_, _, i_te, y_te) in ckpt_tasks.items()]))

            # Frozen earliest-checkpoint probe transported via unlabelled Procrustes
            ne = np.linalg.norm(UE1) + 1e-12
            Qe, _ = orthogonal_procrustes(P1[:, :16] / n1, UE1 / ne)
            UE_hat_s = sc_e.transform(((P2[:, :16] / n1) @ Qe) * ne)
            early_med = float(np.median([roc_auc_score(y_te, UE_hat_s[i_te] @ w_early[t]) for t, (_, _, i_te, y_te) in ckpt_tasks.items()]))

            rows.append(
                {
                    "epoch": ep_val,
                    "participation_ratio": round(pr, 2),
                    "pca_rank_965pct": r965,
                    "core16_tail_snr": round(snr16, 2),
                    "subspace_overlap_with_final": round(sub_overlap, 4),
                    "fresh_median_auc": round(med_full, 4),
                    "fresh_featured_auc": round(full_aucs.get("featured", 0.5), 4),
                    "fresh_bar_auc": round(full_aucs.get("bar_yes", 0.5), 4),
                    "plato_zoobot_median_auc": round(plato_med, 4),
                    "transported_early_probe_auc": round(early_med, 4),
                    "k_95pct_sufficient_rank": k95,
                }
            )
        return rows

    # Build checkpoint lists (25,300 steps = 1.0 epoch)
    c4_ckpts = []
    if c4_dir.exists():
        for p in sorted(c4_dir.glob("ckpt_*.pt")):
            st = int(p.stem.split("_")[1])
            ep = round(st / 25300.0, 2)
            if ep in {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0}:
                c4_ckpts.append((ep, p))
    d1_ckpts = []
    if d1_dir.exists():
        for p in sorted(d1_dir.glob("ckpt_*.pt")):
            st = int(p.stem.split("_")[1])
            ep = round(st / 25300.0, 2)
            if ep in {0.5, 1.0, 2.0, 3.0, 4.0, 4.25}:
                d1_ckpts.append((ep, p))

    c4_timeline = _audit_ckpt_list(c4_ckpts)
    d1_timeline = _audit_ckpt_list(d1_ckpts)
    print(f"  [D3] Audited {len(c4_timeline)} checkpoints on 4-ep run and {len(d1_timeline)} checkpoints on live 12-ep run.")
    return {"lejepa_4ep_timeline": c4_timeline, "lejepa_12ep_scaling_timeline": d1_timeline}


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    tasks = extract_binary_labels(split["df_tr"], split["df_te"])

    X_anc, _ = _load_eval_stamps_norm(split["oids_tr"], limit=80)
    X_ev, kept_ev = _load_eval_stamps_norm(split["oids_te"], limit=200)

    encs: dict[str, VisionTransformer] = {}
    for short_k, run_k, step_pref in [
        ("lejepa", "c4_lejepa_d4", None),
        ("moco", "c2_moco_d4", None),
        ("ijepa", "c1_ijepa_d4", None),
        ("mae", "c3_mae_d4", None),
        ("lejepa_run2", "d1_lejepa_12ep", "101200"),
    ]:
        try:
            cp = find_vit_ckpt(run_k, step_pref)
            encs[short_k] = load_any_vit_encoder(cp)
        except Exception:
            pass
    torch.manual_seed(SEED + 999)
    e_untr = VisionTransformer(name="untrained_vit")
    e_untr.eval()
    e_untr.requires_grad_(False)
    encs["untrained"] = e_untr

    d1 = run_d1_local_jacobian_equivalence(encs, X_anc, X_ev)
    d2 = run_d2_frankenstein_stitched_networks(encs, X_anc, X_ev, kept_ev, split, tasks)
    del encs
    gc.collect()
    d3 = run_d3_checkpoint_developmental_emergence(X_anc, X_ev, kept_ev, split)

    payload = {
        "workstream": "Workstream D — Residual-Update Local Jacobians, Zero-Shot Frankenstein Stitched Networks & Developmental Compressibility",
        "elapsed_sec": round(time.time() - t0, 1),
        "d1_local_jacobians": d1,
        "d2_frankenstein_networks": d2,
        "d3_developmental_emergence": d3,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_d_intermediate_computation.json",
        DOCS_DIR / "ext_workstream_d.json",
        SITE_DATA_DIR / "ext_workstream_d.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_d",
        {
            "title": "Residual-Update JVP Jacobians, Zero-Shot Frankenstein Stitched Hybrids & Checkpoint Compressibility Emergence",
            "sections": ["10.1", "10.2", "13.1", "13.2"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_d.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream D] Completed in {payload['elapsed_sec']}s -> ext_workstream_d.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
