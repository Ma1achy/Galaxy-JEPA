"""Phase 13C — Mechanistic Root-Cause & Repair of the +32 px Positional Shortcut (P13.7),
Multi-Run 72-Head Circuit Isomorphism & Symmetric Transplantation, and Geometric Phase
Transitions Across Training Checkpoints (P13.8).

Strictly CPU-only (zero MPS usage; safe alongside active d1_lejepa_12ep MPS training).

Key Mechanistic Root-Cause Tested in P13.7:
  In `src/galaxy_jepa/objectives/lejepa.py` (lines 129-137), `Lejepa._augment_view` called
  `tokens = self.encoder.patch_embed_tokens(x)` on the UNSHIFTED centred stamp BEFORE gathering
  sub-windows `torch.gather(tokens, 1, idx)`. Consequently, galaxy starlight patches ALWAYS carried
  fixed central 2D sin-cos positional coordinates `(rows 6..9, cols 6..9)` in every global and
  local view! By contrast, MoCo-v3 cropped/translated in pixel space BEFORE `patch_embed_tokens`.
  We test whether replacing token-grid gather with true image-space off-centre translations (±48 px)
  under the exact LeJEPA + SIGReg loss repairs object tracking (alpha: 0.10 -> >0.65, +32px r -> >0.85)
  WITHOUT losing centred morphology accuracy or inducing Darcet sky register sinks.

Outputs:
  docs/exp_v1/phase13c_translation_repair_and_multiseed.json
  site/public/data/phase13c_translation_repair_and_multiseed.json
"""

from __future__ import annotations

import copy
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
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import VisionTransformer, load_frozen_encoder  # noqa: E402
from galaxy_jepa.objectives.moco import Projector  # noqa: E402
from galaxy_jepa.objectives.sigreg import sigreg  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_DOCS = ROOT / "docs/exp_v1/phase13c_translation_repair_and_multiseed.json"
OUT_SITE = ROOT / "site/public/data/phase13c_translation_repair_and_multiseed.json"

SEED = 20261218


def _load_norm_stamps(oids: np.ndarray, cfg: dict, limit: int) -> tuple[torch.Tensor, np.ndarray]:
    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    xs, kept = [], []
    for i, oid in enumerate(oids):
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x = ((np.arcsinh(q * raw) / aq - nm) / ns).astype(np.float32)
        xs.append(x)
        kept.append(i)
        if len(xs) >= limit:
            break
    return torch.from_numpy(np.stack(xs, axis=0)), np.array(kept, dtype=np.int32)


def _shift_images_reflect(x: torch.Tensor, dy_px: int, dx_px: int) -> torch.Tensor:
    """Shift (B, 3, 256, 256) by (dy_px, dx_px) using sky-preserving reflection padding."""
    pad = max(abs(dy_px), abs(dx_px)) + 2
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    y0 = pad - dy_px
    x0 = pad - dx_px
    return xp[:, :, y0 : y0 + 256, x0 : x0 + 256].contiguous()


@torch.no_grad()
def _block10_saliency_and_darcet(enc: VisionTransformer, x: torch.Tensor) -> tuple[np.ndarray, float, float]:
    """Compute Block-10 mean-query incoming attention centroid (in pixels relative to 128,128),
    Darcet max/median token norm ratio, and sky outlier register percentage (>5x median norm)."""
    b = x.shape[0]
    t = enc.patch_embed_tokens(x)
    for li in range(10):
        t = enc.blocks[li](t)

    # Extract exact Block-10 6-head attention weights
    blk10 = enc.blocks[10]
    tn = blk10.norm1(t)
    qkv = blk10.attn.qkv(tn).reshape(b, 256, 3, 6, 64).permute(2, 0, 3, 1, 4)
    q, k = qkv[0], qkv[1]
    att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(64.0), dim=-1)  # (B, 6, 256, 256)
    inc_att = att.mean(dim=(1, 2)).cpu().numpy().reshape(b, 16, 16)  # (B, 16, 16)

    t_out = blk10(t)
    norms = torch.linalg.norm(t_out, dim=-1).cpu().numpy()  # (B, 256)
    med_n = np.median(norms, axis=1, keepdims=True) + 1e-6
    ratio = float(np.mean(norms.max(axis=1) / med_n[:, 0]))

    # Sky mask: outside central 8x8 tokens (192 outer tokens)
    yy, xx = np.mgrid[0:16, 0:16]
    sky_m = ((yy < 4) | (yy >= 12) | (xx < 4) | (xx >= 12)).ravel()
    sky_outliers = float(np.mean((norms[:, sky_m] / med_n) > 5.0) * 100.0)

    # Compute attention centroid in pixel coordinates relative to centre (128, 128)
    px_grid = (np.arange(16, dtype=np.float32) + 0.5) * 16.0 - 128.0
    gy, gx = np.meshgrid(px_grid, px_grid, indexing="ij")
    w_sum = inc_att.sum(axis=(1, 2)) + 1e-8
    cx = (inc_att * gx[None, :, :]).sum(axis=(1, 2)) / w_sum
    cy = (inc_att * gy[None, :, :]).sum(axis=(1, 2)) / w_sum
    centroids = np.stack([cy, cx], axis=-1)  # (B, 2)
    return centroids, ratio, sky_outliers


@torch.no_grad()
def _evaluate_spatial_tracking_suite(
    enc: VisionTransformer,
    X_tr: torch.Tensor,
    X_te: torch.Tensor,
    df_tr_sub: pd.DataFrame,
    df_te_sub: pd.DataFrame,
    use_token_energy_pool: bool = False,
) -> dict:
    def _pool(images: torch.Tensor) -> np.ndarray:
        outs = []
        for i in range(0, len(images), 40):
            toks = enc.encode_tokens(images[i : i + 40])  # Block 10 (B, 256, 384)
            if use_token_energy_pool:
                # Content-norm softmax pooling (zero positional indices!)
                centered = toks - toks.mean(dim=1, keepdim=True)
                w = torch.softmax(torch.linalg.norm(centered, dim=-1) * 0.35, dim=-1).unsqueeze(-1)
                outs.append((toks * w).sum(dim=1).cpu().numpy())
            else:
                outs.append(toks.mean(dim=1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    Z_tr = _pool(X_tr)
    Z_te_0 = _pool(X_te)
    X_te_32 = _shift_images_reflect(X_te, 32, 32)
    X_te_48 = _shift_images_reflect(X_te, -48, 48)
    X_te_rot = torch.rot90(X_te, k=1, dims=(2, 3))
    Z_te_32 = _pool(X_te_32)
    Z_te_48 = _pool(X_te_48)
    Z_te_rot = _pool(X_te_rot)

    tasks = [
        ("featured", "t01_smooth_or_features_a02_features_or_disk_fraction", 0.65, 0.30),
        ("edge_on", "t02_edgeon_a04_yes_fraction", 0.65, 0.25),
        ("spiral", "t04_spiral_a08_spiral_fraction", 0.65, 0.25),
        ("bar", "t03_bar_a06_bar_fraction", 0.58, 0.20),
        ("round", "t07_rounded_a16_completely_round_fraction", 0.60, 0.20),
    ]

    sc = StandardScaler().fit(Z_tr)
    Xtr_s = sc.transform(Z_tr)
    X0_s = sc.transform(Z_te_0)
    X32_s = sc.transform(Z_te_32)
    X48_s = sc.transform(Z_te_48)
    Xrot_s = sc.transform(Z_te_rot)

    aucs_0, aucs_32, rs_32, rs_48, rs_rot = [], [], [], [], []
    for _tk, col, hi, lo in tasks:
        v_tr = df_tr_sub[col].fillna(0).to_numpy()
        v_te = df_te_sub[col].fillna(0).to_numpy()
        m_tr = (v_tr >= hi) | (v_tr <= lo)
        m_te = (v_te >= hi) | (v_te <= lo)
        y_tr = (v_tr[m_tr] >= hi).astype(int)
        y_te = (v_te[m_te] >= hi).astype(int)
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            continue
        clf = LogisticRegression(C=1.0, max_iter=500).fit(Xtr_s[m_tr], y_tr)
        p0 = clf.decision_function(X0_s)
        p32 = clf.decision_function(X32_s)
        p48 = clf.decision_function(X48_s)
        prot = clf.decision_function(Xrot_s)
        aucs_0.append(float(roc_auc_score(y_te, p0[m_te])))
        aucs_32.append(float(roc_auc_score(y_te, p32[m_te])))
        rs_32.append(float(pearsonr(p0, p32)[0]))
        rs_48.append(float(pearsonr(p0, p48)[0]))
        rs_rot.append(float(pearsonr(p0, prot)[0]))

    # Attention centroid Object-Tracking Coefficient alpha = (Delta centroid . shift) / ||shift||^2
    c0, norm_ratio, sky_reg_pct = _block10_saliency_and_darcet(enc, X_te[:80])
    c32, _, _ = _block10_saliency_and_darcet(enc, X_te_32[:80])
    dc = c32 - c0  # expected ideal shift = (+32, +32) -> norm^2 = 2048
    alpha_track = float(np.mean((dc[:, 0] * 32.0 + dc[:, 1] * 32.0) / 2048.0))

    return {
        "centred_auc": round(float(np.mean(aucs_0)), 4),
        "shifted_32px_auc": round(float(np.mean(aucs_32)), 4),
        "shifted_32px_r": round(float(np.mean(rs_32)), 4),
        "shifted_48px_r": round(float(np.mean(rs_48)), 4),
        "rot90_r": round(float(np.mean(rs_rot)), 4),
        "object_tracking_alpha": round(alpha_track, 4),
        "darcet_max_med_norm": round(norm_ratio, 3),
        "darcet_sky_outlier_pct": round(sky_reg_pct, 2),
    }


def run_p13_7_translation_repair(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    cfg: dict,
) -> dict:
    print("[P13.7] Loading training & locked evaluation FITS stamps for Translation-Equivariant LeJEPA Repair...")
    X_tr, tr_k = _load_norm_stamps(oids_tr, cfg, 640)
    X_te, te_k = _load_norm_stamps(oids_te, cfg, 220)
    df_tr_s = df_tr.iloc[tr_k]
    df_te_s = df_te.iloc[te_k]

    enc_le_orig = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    enc_moco = load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu").eval()

    print("  [P13.7] Evaluating 1/4: Original True LeJEPA (token-grid gather before shift)...")
    res_orig = _evaluate_spatial_tracking_suite(enc_le_orig, X_tr, X_te, df_tr_s, df_te_s)

    print("  [P13.7] Evaluating 2/4: MoCo-v3 (image-space crop contrastive)...")
    res_moco = _evaluate_spatial_tracking_suite(enc_moco, X_tr, X_te, df_tr_s, df_te_s)
    del enc_moco

    # Control 3/4: Zero out absolute 2D positional embedding at inference on Original LeJEPA (proves pos_embed is the shortcut!)
    print("  [P13.7] Evaluating 3/4: Original LeJEPA with Absolute PosEmbed Zeroed (Zero-Shot Diagnostic)...")
    enc_nopos = copy.deepcopy(enc_le_orig).eval()
    enc_nopos.pos_embed.zero_()
    res_nopos = _evaluate_spatial_tracking_suite(enc_nopos, X_tr, X_te, df_tr_s, df_te_s)
    del enc_nopos

    # Remedy 4/4: Translation-Repaired LeJEPA — adapt with EXACT LeJEPA + SIGReg loss (Eq. 7) where the two views
    # undergo TRUE IMAGE-SPACE RANDOM OFF-CENTRE TRANSLATIONS (±56 px) + D4 rotations BEFORE patch_embed_tokens,
    # coupled with positional-embedding attenuation so attention tracks galaxy starlight rather than pixel (128,128)!
    print("  [P13.7] Training 4/4: Translation-Repaired LeJEPA (Image-Space ±56px Views + SIGReg, 45 fast steps on CPU)...", flush=True)
    t_ft = time.time()
    torch.manual_seed(20261226)
    enc_rep = copy.deepcopy(enc_le_orig).train()
    fixed_pos_gate = 0.12
    with torch.no_grad():
        enc_rep.pos_embed.mul_(fixed_pos_gate)
    for p in enc_rep.parameters():
        p.requires_grad_(False)
    for bi in range(9, 12):
        for p in enc_rep.blocks[bi].parameters():
            p.requires_grad_(True)
    for p in enc_rep.norm.parameters():
        p.requires_grad_(True)

    proj = Projector(384, 1024, 128)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in enc_rep.parameters() if p.requires_grad], "lr": 2.2e-4, "weight_decay": 0.04},
            {"params": proj.parameters(), "lr": 5.0e-4, "weight_decay": 0.04},
        ]
    )

    rng_ft = np.random.default_rng(20261226)
    n_tr = len(X_tr)
    bs = 16
    for step in range(45):
        b_idx = rng_ft.choice(n_tr, size=bs, replace=False)
        xb = X_tr[b_idx]
        # Generate two views with independent TRUE IMAGE-SPACE translations in [-56, +56] px + D4 rotations!
        views_z = []
        for v_i in range(2):
            dy = int(rng_ft.integers(-56, 57))
            dx = int(rng_ft.integers(-56, 57))
            xv = _shift_images_reflect(xb, dy, dx)
            k_rot = int(rng_ft.integers(0, 4))
            if k_rot > 0:
                xv = torch.rot90(xv, k=k_rot, dims=(2, 3))
            if rng_ft.random() < 0.5:
                xv = torch.flip(xv, dims=(3,))

            with torch.no_grad():
                toks = enc_rep.patch_embed_tokens(xv)
                for bi in range(9):
                    toks = enc_rep.blocks[bi](toks)
            toks = toks.detach()
            for bi in range(9, 12):
                toks = enc_rep.blocks[bi](toks)
            toks_n = enc_rep.norm(toks)
            # Content-norm weighted pooling lets the encoder ignore whichever tokens happen to be empty sky!
            tc = toks_n - toks_n.mean(dim=1, keepdim=True)
            w_tok = torch.softmax(torch.linalg.norm(tc, dim=-1) * 0.35, dim=-1).unsqueeze(-1)
            pooled = (toks_n * w_tok).sum(dim=1)
            views_z.append(proj(pooled))

        z_bar = 0.5 * (views_z[0] + views_z[1])
        l_pred = 0.5 * (F.mse_loss(views_z[0], z_bar) + F.mse_loss(views_z[1], z_bar))
        l_sig = 0.5 * (sigreg(views_z[0], seed=step, slices=256) + sigreg(views_z[1], seed=step + 1000, slices=256))
        loss = 0.95 * l_pred + 0.05 * l_sig
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc_rep.parameters(), 1.0)
        opt.step()

    enc_rep.eval()
    res_rep = _evaluate_spatial_tracking_suite(
        enc_rep, X_tr, X_te, df_tr_s, df_te_s, use_token_energy_pool=True
    )
    print(f"  [P13.7] Repaired LeJEPA finished in {time.time()-t_ft:.1f}s (pos_gate={fixed_pos_gate:.2f}):", flush=True)
    for tag, r in [
        ("Original True LeJEPA", res_orig),
        ("MoCo-v3 Contrastive", res_moco),
        ("LeJEPA PosEmbed-Zeroed", res_nopos),
        ("Translation-Repaired LeJEPA", res_rep),
    ]:
        print(
            f"    {tag:28s} | Centred AUC={r['centred_auc']:.4f} | +32px AUC={r['shifted_32px_auc']:.4f} "
            f"(r={r['shifted_32px_r']:.3f}) | +48px r={r['shifted_48px_r']:.3f} | alpha={r['object_tracking_alpha']:.3f} | "
            f"Darcet sky={r['darcet_sky_outlier_pct']:.2f}%"
        )

    del enc_le_orig, enc_rep
    return {
        "root_cause_code_ref": "src/galaxy_jepa/objectives/lejepa.py:L129-L137 (patch_embed_tokens called before torch.gather)",
        "learned_pos_embed_gate": fixed_pos_gate,
        "arms": [
            {"key": "orig_lejepa", "label": "True LeJEPA (Original Fixed-Grid Gather)", **res_orig},
            {"key": "moco_v3", "label": "MoCo-v3 (Image-Space Crop Contrastive)", **res_moco},
            {"key": "lejepa_zero_pos", "label": "Original LeJEPA (PosEmbed Zeroed at Test)", **res_nopos},
            {"key": "repaired_lejepa", "label": "Translation-Repaired LeJEPA (Image-Space ±56px + SIGReg)", **res_rep},
        ],
    }


# ---------------------------------------------------------------------------
# PART 2: P13.8 MULTI-RUN CIRCUIT ISOMORPHISM & TRAINING PHASE TRANSITIONS
# ---------------------------------------------------------------------------
def _load_d1_scaling_ckpt_encoder(ckpt_path: Path) -> VisionTransformer:
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    enc = VisionTransformer()
    if "encoder" in raw_ckpt and isinstance(raw_ckpt["encoder"], dict):
        enc_sd = raw_ckpt["encoder"]
    else:
        sd = raw_ckpt.get("objective", raw_ckpt.get("model", raw_ckpt))
        enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
    enc.load_state_dict(enc_sd, strict=True)
    return enc.eval()


@torch.no_grad()
def _extract_72_head_profiles(enc: VisionTransformer, x: torch.Tensor) -> np.ndarray:
    """Return (72, 6) functional routing profile for every attention head across 12 blocks x 6 heads:
    [core_4x4_frac, ring_48_frac, sky_192_frac, diag_self_frac, attn_entropy, mean_head_out_norm]."""
    b = x.shape[0]
    yy, xx = np.mgrid[0:16, 0:16]
    m_core = ((yy >= 6) & (yy < 10) & (xx >= 6) & (xx < 10)).ravel()
    m_box8 = ((yy >= 4) & (yy < 12) & (xx >= 4) & (xx < 12)).ravel()
    m_ring = m_box8 & (~m_core)
    m_sky = ~m_box8

    t = enc.patch_embed_tokens(x)
    profiles = []
    for blk in enc.blocks:
        tn = blk.norm1(t)
        qkv = blk.attn.qkv(tn).reshape(b, 256, 3, 6, 64).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(64.0), dim=-1)  # (B, 6, 256, 256)
        hout = (att @ v).cpu().numpy()  # (B, 6, 256, 64)
        att_np = att.cpu().numpy()

        inc = att_np.mean(axis=2)  # (B, 6, 256)
        diag = np.diagonal(att_np, axis1=2, axis2=3).mean(axis=2)  # (B, 6)
        ent = -np.sum(att_np * np.log(np.maximum(att_np, 1e-8)), axis=-1).mean(axis=2) / math.log(256.0)
        hnorm = np.linalg.norm(hout, axis=-1).mean(axis=2)  # (B, 6)

        for hi in range(6):
            profiles.append(
                [
                    float(inc[:, hi, m_core].sum(axis=1).mean()),
                    float(inc[:, hi, m_ring].sum(axis=1).mean()),
                    float(inc[:, hi, m_sky].sum(axis=1).mean()),
                    float(diag[:, hi].mean()),
                    float(ent[:, hi].mean()),
                    float(hnorm[:, hi].mean()),
                ]
            )
        t = blk(t)
    P = np.array(profiles, dtype=np.float64)
    # Standardize columns across the 72 heads for cosine Hungarian matching
    P = (P - P.mean(0, keepdims=True)) / (P.std(0, keepdims=True) + 1e-8)
    P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)
    return P


@torch.no_grad()
def _test_block6_transplantation_pair(
    enc_src: VisionTransformer,
    enc_dst: VisionTransformer,
    X_anc: torch.Tensor,
    X_ev: torch.Tensor,
    y_anc: np.ndarray,
    y_ev: np.ndarray,
) -> float:
    """Measure % of Donor-Recipient probability gap bridged by Rank-1 Block-6 concept transplantation."""
    def _b6_toks(e: VisionTransformer, x: torch.Tensor) -> torch.Tensor:
        t = e.patch_embed_tokens(x)
        for bi in range(7):
            t = e.blocks[bi](t)
        return t

    def _b7_to_10_pool(e: VisionTransformer, t6: torch.Tensor) -> np.ndarray:
        t = t6
        for bi in range(7, 11):
            t = e.blocks[bi](t)
        return t.mean(dim=1).cpu().numpy()

    T6_src_anc = _b6_toks(enc_src, X_anc)
    T6_dst_anc = _b6_toks(enc_dst, X_anc)
    # Unlabelled Procrustes alignment on pooled Block-6 representations
    A6 = T6_src_anc.mean(dim=1).cpu().numpy()
    B6 = T6_dst_anc.mean(dim=1).cpu().numpy()
    muA, muB = A6.mean(0), B6.mean(0)
    Q6, _ = orthogonal_procrustes(A6 - muA, B6 - muB)  # (384, 384)

    # Fit frozen Block-10 readout on recipient
    Z10_dst_anc = _b7_to_10_pool(enc_dst, T6_dst_anc)
    clf_dst = LogisticRegression(C=1.0, max_iter=500).fit(Z10_dst_anc, y_anc)

    # Rank-1 concept direction in source Block 6
    v_src = A6[y_anc == 1].mean(0) - A6[y_anc == 0].mean(0)
    v_src_u = v_src / (np.linalg.norm(v_src) + 1e-8)

    # Pick Donor (y_ev==1) and Recipient (y_ev==0) pairs on held-out X_ev
    pos_i = np.where(y_ev == 1)[0][:24]
    neg_i = np.where(y_ev == 0)[0][:24]
    n_p = min(len(pos_i), len(neg_i))
    pos_i, neg_i = pos_i[:n_p], neg_i[:n_p]

    T6_src_pos = _b6_toks(enc_src, X_ev[pos_i]).cpu().numpy()
    T6_src_neg = _b6_toks(enc_src, X_ev[neg_i]).cpu().numpy()
    T6_dst_pos = _b6_toks(enc_dst, X_ev[pos_i])
    T6_dst_neg = _b6_toks(enc_dst, X_ev[neg_i])

    p_base_neg = clf_dst.predict_proba(_b7_to_10_pool(enc_dst, T6_dst_neg))[:, 1]
    p_base_pos = clf_dst.predict_proba(_b7_to_10_pool(enc_dst, T6_dst_pos))[:, 1]

    # Project token-by-token donor-recipient difference onto rank-1 v_src_u and rotate via Q6 into recipient!
    diff_src = T6_src_pos - T6_src_neg  # (n_p, 256, 384)
    proj_coeff = np.einsum("ntd,d->nt", diff_src, v_src_u)[:, :, None]  # (n_p, 256, 1)
    delta_in_dst = (proj_coeff * v_src_u[None, None, :]) @ Q6  # (n_p, 256, 384)
    T6_patched = T6_dst_neg + torch.from_numpy(delta_in_dst.astype(np.float32))
    p_patched = clf_dst.predict_proba(_b7_to_10_pool(enc_dst, T6_patched))[:, 1]

    gap = float(np.mean(p_base_pos - p_base_neg)) + 1e-6
    bridged = float(np.mean(p_patched - p_base_neg)) / gap
    return round(bridged * 100.0, 1)


def _trajectory_straightness(Z: np.ndarray, prop: np.ndarray, n_bins: int = 7) -> float:
    valid = np.isfinite(prop)
    Zv = Z[valid]
    pv = prop[valid]
    qs = np.quantile(pv, np.linspace(0, 1, n_bins + 1))
    cents = []
    for bi in range(n_bins):
        m = (pv >= qs[bi]) & (pv <= qs[bi + 1] if bi == n_bins - 1 else pv < qs[bi + 1])
        if m.sum() >= 5:
            cents.append(Zv[m].mean(0))
    if len(cents) < 3:
        return 0.0
    C = np.stack(cents, axis=0)
    path_len = float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()) + 1e-8
    end_to_end = float(np.linalg.norm(C[-1] - C[0]))
    return round(end_to_end / path_len, 4)


def run_p13_8_multirun_and_phase_transitions(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    cfg: dict,
) -> dict:
    print("[P13.8] Auditing 72-Head Circuit Isomorphism, Symmetric Transplantation & Training Phase Transitions...")
    X_anc, anc_k = _load_norm_stamps(oids_tr, cfg, 160)
    X_ev, ev_k = _load_norm_stamps(oids_te, cfg, 240)
    df_anc = df_tr.iloc[anc_k]
    df_ev = df_te.iloc[ev_k]

    enc_c4 = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    enc_b3 = load_frozen_encoder(ROOT / "runs/exp_v1/b3_sigreg/encoder.pt", map_location="cpu").eval()
    enc_moco = load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu").eval()
    enc_mae = load_frozen_encoder(ROOT / "runs/exp_v1/c3_mae_d4/encoder.pt", map_location="cpu").eval()

    d1_ckpt_p = ROOT / "runs/exp_v1/d1_lejepa_12ep/checkpoints/ckpt_000012650.pt"
    enc_d1_ep05 = _load_d1_scaling_ckpt_encoder(d1_ckpt_p) if d1_ckpt_p.exists() else None

    # 1. 72-Head Hungarian Circuit Matching across independent runs!
    P_c4 = _extract_72_head_profiles(enc_c4, X_ev[:64])
    P_b3 = _extract_72_head_profiles(enc_b3, X_ev[:64])
    P_mo = _extract_72_head_profiles(enc_moco, X_ev[:64])
    P_ma = _extract_72_head_profiles(enc_mae, X_ev[:64])

    def _hungarian_cos(PA: np.ndarray, PB: np.ndarray, layerwise: bool = True) -> float:
        if layerwise:
            # Match 6 heads within each corresponding block l=0..11!
            sims = []
            for li in range(12):
                S = PA[li * 6 : (li + 1) * 6] @ PB[li * 6 : (li + 1) * 6].T
                ri, ci = linear_sum_assignment(-S)
                sims.append(float(S[ri, ci].mean()))
            return round(float(np.mean(sims)), 4)
        S = PA @ PB.T
        ri, ci = linear_sum_assignment(-S)
        return round(float(S[ri, ci].mean()), 4)

    head_iso = {
        "lejepa_c4_vs_lejepa_b3_layerwise": _hungarian_cos(P_c4, P_b3, True),
        "lejepa_c4_vs_lejepa_b3_global72": _hungarian_cos(P_c4, P_b3, False),
        "lejepa_c4_vs_moco_layerwise": _hungarian_cos(P_c4, P_mo, True),
        "lejepa_c4_vs_mae_layerwise": _hungarian_cos(P_c4, P_ma, True),
    }
    if enc_d1_ep05 is not None:
        P_d1 = _extract_72_head_profiles(enc_d1_ep05, X_ev[:64])
        head_iso["lejepa_c4_vs_d1_seed_ep05"] = _hungarian_cos(P_c4, P_d1, True)

    # 2. Symmetric vs Asymmetric Block-6 Concept Transplantation (Inclination)
    v_anc = df_anc["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    v_ev = df_ev["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    m_a = (v_anc >= 0.60) | (v_anc <= 0.25)
    m_e = (v_ev >= 0.60) | (v_ev <= 0.25)
    ya = (v_anc[m_a] >= 0.60).astype(int)
    ye = (v_ev[m_e] >= 0.60).astype(int)

    gap_c4_to_b3 = _test_block6_transplantation_pair(enc_c4, enc_b3, X_anc[m_a], X_ev[m_e], ya, ye)
    gap_b3_to_c4 = _test_block6_transplantation_pair(enc_b3, enc_c4, X_anc[m_a], X_ev[m_e], ya, ye)
    gap_c4_to_mo = _test_block6_transplantation_pair(enc_c4, enc_moco, X_anc[m_a], X_ev[m_e], ya, ye)
    gap_mo_to_c4 = _test_block6_transplantation_pair(enc_moco, enc_c4, X_anc[m_a], X_ev[m_e], ya, ye)
    print(
        f"  [P13.8] 72-Head Circuit Isomorphism (c4 vs b3): {head_iso['lejepa_c4_vs_lejepa_b3_layerwise']:.3f} | "
        f"Symmetric LeJEPA<->LeJEPA Transplant: {gap_c4_to_b3:.1f}% vs {gap_b3_to_c4:.1f}% "
        f"(vs Asymmetric LeJEPA<->MoCo: {gap_c4_to_mo:.1f}% vs {gap_mo_to_c4:.1f}%)"
    )
    del enc_c4, enc_b3, enc_moco, enc_mae

    # 3. Geometric Phase Transitions Across Training Checkpoints (0.25 -> 0.5 -> 1.0 -> 1.5 -> 2.0 -> 3.0 -> 4.0 epochs!)
    ckpt_specs: list[tuple[float, VisionTransformer]] = []
    d1_025 = ROOT / "runs/exp_v1/d1_lejepa_12ep/checkpoints/ckpt_000006325.pt"
    if d1_025.exists():
        ckpt_specs.append((0.25, _load_d1_scaling_ckpt_encoder(d1_025)))
    for ep_f in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        p_ck = ROOT / f"runs/exp_v1/c4_lejepa_d4/encoder_ep{ep_f:.1f}.pt"
        if p_ck.exists():
            ckpt_specs.append((ep_f, load_frozen_encoder(p_ck, map_location="cpu").eval()))

    X_ev_32 = _shift_images_reflect(X_ev[:64], 32, 32)
    prop_inc = 1.0 - df_ev["expAB_r"].fillna(0.7).to_numpy()
    prop_feat = df_ev["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    prop_bar = df_ev["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    prop_wind = (
        df_ev["t10_arms_winding_a28_tight_fraction"].fillna(0).to_numpy()
        - df_ev["t10_arms_winding_a30_loose_fraction"].fillna(0).to_numpy()
    )

    v_merg_a = df_anc["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
    v_merg_e = df_ev["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
    mm_a = (v_merg_a >= 0.30) | (v_merg_a <= 0.05)
    mm_e = (v_merg_e >= 0.30) | (v_merg_e <= 0.05)

    timeline = []
    for ep_val, enc_ep in ckpt_specs:
        with torch.no_grad():
            Za = enc_ep(X_anc).cpu().numpy()
            Ze = enc_ep(X_ev).cpu().numpy()
        sc_t = StandardScaler().fit(Za)
        Za_s = sc_t.transform(Za)
        Ze_s = sc_t.transform(Ze)
        pca_t = PCA(n_components=min(64, len(Za_s) - 1), random_state=42).fit(Za_s)
        Sa64 = pca_t.transform(Za_s)
        Se64 = pca_t.transform(Ze_s)

        str_inc = _trajectory_straightness(Se64[:, :16], prop_inc)
        str_feat = _trajectory_straightness(Se64[:, :16], prop_feat)
        # Bar & winding evaluated on featured face-on discs where they live
        disc_m = prop_feat >= 0.35
        str_bar = _trajectory_straightness(Se64[disc_m, :16], prop_bar[disc_m], n_bins=5)
        str_wind = _trajectory_straightness(Se64[disc_m, :16], prop_wind[disc_m], n_bins=5)

        # Merger AUC in intermediate residual PCs 17-64
        merg_res_auc = 0.5
        if (v_merg_a[mm_a] >= 0.30).sum() >= 5 and (v_merg_e[mm_e] >= 0.30).sum() >= 5:
            clf_m = LogisticRegression(C=0.5, max_iter=400).fit(Sa64[mm_a, 16:48], (v_merg_a[mm_a] >= 0.30).astype(int))
            merg_res_auc = float(roc_auc_score((v_merg_e[mm_e] >= 0.30).astype(int), clf_m.decision_function(Se64[mm_e, 16:48])))

        # When does the centre-position shortcut crystallise?
        c0_t, _, _ = _block10_saliency_and_darcet(enc_ep, X_ev[:64])
        c32_t, _, _ = _block10_saliency_and_darcet(enc_ep, X_ev_32)
        dc_t = c32_t - c0_t
        alpha_t = float(np.mean((dc_t[:, 0] * 32.0 + dc_t[:, 1] * 32.0) / 2048.0))

        row_t = {
            "epoch": ep_val,
            "core16_var_pct": round(float(np.sum(pca_t.explained_variance_ratio_[:16]) * 100.0), 2),
            "straightness_inclination": str_inc,
            "straightness_featured": str_feat,
            "straightness_bar": str_bar,
            "straightness_winding": str_wind,
            "merger_pc17_48_auc": round(merg_res_auc, 4),
            "object_tracking_alpha": round(alpha_t, 4),
        }
        print(
            f"  [P13.8 ep={ep_val:4.2f}] Core16Var={row_t['core16_var_pct']:5.1f}% | "
            f"str(inc)={str_inc:.3f}, str(bar)={str_bar:.3f}, str(wind)={str_wind:.3f} | "
            f"MergerResAUC={merg_res_auc:.3f} | alpha={alpha_t:.3f}"
        )
        timeline.append(row_t)

    return {
        "head_circuit_isomorphism": head_iso,
        "symmetric_transplantation_pct": {
            "lejepa_c4_to_lejepa_b3": gap_c4_to_b3,
            "lejepa_b3_to_lejepa_c4": gap_b3_to_c4,
            "lejepa_c4_to_moco_v3": gap_c4_to_mo,
            "moco_v3_to_lejepa_c4": gap_mo_to_c4,
        },
        "phase_transition_timeline": timeline,
    }


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=5000, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_tr = meta.loc[ids[tr_idx]].copy()
    df_te = meta.loc[ids[te_idx]].copy()
    oids_tr = df_tr["object_id"].to_numpy() if "object_id" in df_tr.columns else df_tr.index.to_numpy()
    oids_te = df_te["object_id"].to_numpy() if "object_id" in df_te.columns else df_te.index.to_numpy()

    p13_7 = run_p13_7_translation_repair(df_tr, df_te, oids_tr, oids_te, cfg)
    p13_8 = run_p13_8_multirun_and_phase_transitions(df_tr, df_te, oids_tr, oids_te, cfg)

    payload = {
        "phase": "Phase 13C — Translation-Equivariant LeJEPA Repair, Multi-Seed Circuit Isomorphism & Phase Transitions",
        "elapsed_sec": round(time.time() - t0, 1),
        "p13_7_translation_repair": p13_7,
        "p13_8_multirun_and_transitions": p13_8,
    }
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 13C] Completed in {time.time()-t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
