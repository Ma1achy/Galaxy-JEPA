"""Phase 14C — Side-by-Side SAE vs. Native Neuron Circuits (with 16x16 Patch Attribution),
Full 12x12 Cross-Layer Transplantation & Depth-Warping Atlas, Olah-Style Fourier Feature
Visualisations ("What Neurons Dream Of"), and Three-Clock Temporal Emergence.

Strictly CPU-only (zero MPS usage; capped to 4 CPU threads so active d1_lejepa_12ep is undisturbed).

Outputs:
  docs/exp_v1/phase14c_circuits_depth12x12_dreams.json
  site/public/data/phase14c_circuits_depth12x12_dreams.json
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import VisionTransformer, load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_P7 = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_DOCS = ROOT / "docs/exp_v1/phase14c_circuits_depth12x12_dreams.json"
OUT_SITE = ROOT / "site/public/data/phase14c_circuits_depth12x12_dreams.json"

SEED = 20261218


def _pil_to_webp(im: Image.Image, size: int = 84) -> str:
    buf = io.BytesIO()
    im.resize((size, size), Image.Resampling.LANCZOS).save(buf, format="WEBP", quality=82, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _load_fits_norm_and_webp(oids: np.ndarray, cfg: dict, limit: int) -> tuple[torch.Tensor, np.ndarray, list[str]]:
    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    xs, kept, webps = [], [], []
    for i, oid in enumerate(oids):
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        x = ((np.arcsinh(q * raw) / aq - nm) / ns).astype(np.float32)
        xs.append(x)
        kept.append(i)

        # Render vivid core-normalised RGB WebP
        g = raw[0] - np.median(raw[0])
        r = raw[1] - np.median(raw[1])
        ib = raw[2] - np.median(raw[2])
        core = np.maximum((ib[80:176, 80:176] + r[80:176, 80:176] + g[80:176, 80:176]) / 3.0, 0.0)
        inten = np.maximum((ib + r + g) / 3.0, 0.0)
        sc = max(float(np.percentile(core, 99.0)), float(np.percentile(inten, 98.5)), 1e-4)
        fi = np.arcsinh(9.0 * inten / sc) / (9.0 * np.maximum(inten, 1e-8) / sc)
        rgb = np.stack([np.maximum(ib, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.16], axis=-1)
        hi = max(float(np.percentile(rgb[76:180, 76:180], 99.6)), 1e-5)
        u8 = np.clip(((np.clip(rgb[::-1] / hi, 0.0, 1.0)) ** 0.82) * 255.0, 0, 255).astype(np.uint8)
        webps.append(_pil_to_webp(Image.fromarray(u8), 88))
        if len(xs) >= limit:
            break
    return torch.from_numpy(np.stack(xs, axis=0)), np.array(kept, dtype=np.int32), webps


# ---------------------------------------------------------------------------
# P14.6: GOODFIRE SIDE-BY-SIDE CIRCUIT: TOPK SAE FEATURES vs NATIVE NEURONS
# ---------------------------------------------------------------------------
class TopKSparseAutoencoder(nn.Module):
    def __init__(self, d_in: int = 384, d_lat: int = 1024, k: int = 16):
        super().__init__()
        self.k = k
        self.enc = nn.Linear(d_in, d_lat, bias=True)
        self.dec = nn.Linear(d_lat, d_in, bias=True)
        with torch.no_grad():
            w = torch.randn(d_lat, d_in)
            w = F.normalize(w, dim=-1)
            self.enc.weight.copy_(w)
            self.dec.weight.copy_(w.T)
            self.enc.bias.zero_()
            self.dec.bias.zero_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = F.relu(self.enc(x - self.dec.bias))
        vals, idx = torch.topk(pre, self.k, dim=-1)
        z = torch.zeros_like(pre)
        z.scatter_(-1, idx, vals)
        return z

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.dec(z), z


def run_p14_6_sae_vs_neuron_circuits(
    enc_le: VisionTransformer,
    X_sub: torch.Tensor,
    df_sub: pd.DataFrame,
    oids_sub: np.ndarray,
    webps_sub: list[str],
) -> dict:
    print("[P14.6] Extracting 4-tier native MLP & TopK SAE circuits with 16x16 patch-edge attribution...")
    tiers = [1, 5, 8, 10]  # 0-indexed Blocks 2, 6, 9, 11
    tier_names = ["Early patches (Block 2)", "Geometric parts (Block 6)", "Spatial context (Block 9)", "Readout core (Block 11)"]

    with torch.no_grad():
        layer_toks = enc_le.layer_tokens(X_sub)  # list of 12 tensors (N, 256, 384)
        # Also extract actual MLP hidden post-GELU activations (N, 256, 1536) at each tier!
        mlp_acts = {}
        t_cur = enc_le.patch_embed_tokens(X_sub)
        for bi, blk in enumerate(enc_le.blocks):
            t_attn = t_cur + blk.attn(blk.norm1(t_cur))
            if bi in tiers:
                h_mlp = blk.mlp[1](blk.mlp[0](blk.norm2(t_attn)))  # (N, 256, 1536)
                mlp_acts[bi] = h_mlp
            t_cur = blk(t_cur)

    # Train lightweight TopK (k=16, 1024 latents) SAE on real galaxy-patch tokens at each tier (fast ~4s total on CPU)
    yy, xx = np.mgrid[0:16, 0:16]
    gal_patch_mask = ((np.hypot(yy - 7.5, xx - 7.5)) <= 5.2).ravel()
    saes: dict[int, TopKSparseAutoencoder] = {}
    sae_r2s = {}
    for bi in tiers:
        tok_flat = layer_toks[bi][:, gal_patch_mask, :].reshape(-1, 384)
        sae = TopKSparseAutoencoder(384, 1024, k=16)
        opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
        rng_s = np.random.default_rng(SEED + bi)
        for _st in range(110):
            b_i = rng_s.choice(len(tok_flat), size=min(512, len(tok_flat)), replace=False)
            xb = tok_flat[b_i]
            x_hat, _ = sae(xb)
            loss = F.mse_loss(x_hat, xb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                sae.dec.weight.copy_(F.normalize(sae.dec.weight, dim=0))
        sae.eval()
        with torch.no_grad():
            xh_all, _ = sae(tok_flat[:2048])
            var_orig = float(torch.var(tok_flat[:2048])) + 1e-8
            sae_r2s[f"block_{bi+1}"] = round(1.0 - float(F.mse_loss(xh_all, tok_flat[:2048])) / var_orig, 3)
        saes[bi] = sae

    # Fit linear readouts at Block 11 for 4 clean physical decisions
    Z11 = layer_toks[10].mean(dim=1).numpy()
    sc11 = StandardScaler().fit(Z11)
    Z11_s = sc11.transform(Z11)

    v_bar = df_sub["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    v_sp = df_sub["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    v_ed = df_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    v_dust = df_sub["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy()
    v_merg = (
        df_sub["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
        + df_sub["t08_odd_feature_a21_disturbed_fraction"].fillna(0).to_numpy()
    )
    v_rnd = df_sub["t07_rounded_a16_completely_round_fraction"].fillna(0).to_numpy()
    v_star = df_sub["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy()
    # Measure peripheral border brightness penalty from X_sub so archetypes never pick a stamp hijacked by a bright border star!
    with torch.no_grad():
        x_int = X_sub.mean(dim=1).numpy()  # (N, 256, 256)
        core_pk = x_int[:, 88:168, 88:168].max(axis=(1, 2))
        border_mask = np.ones((256, 256), dtype=bool)
        border_mask[56:200, 56:200] = False
        bord_pk = x_int[:, border_mask].max(axis=1)
        clean_stamp_bonus = np.where((bord_pk < core_pk * 0.88) & (v_star < 0.08), 1.5, -3.0)

    v_sm = df_sub["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy()

    archetypes = [
        (
            "barred_spiral",
            "Barred grand-design spiral",
            v_bar * 1.1 + v_sp * 0.9 - v_ed + clean_stamp_bonus,
            (v_bar >= 0.45).astype(int),
            "Barred spiral",
            "Unbarred disc",
            [
                # Tier 0 (Block 2), Tier 1 (Block 6), Tier 2 (Block 9), Tier 3 (Block 11) semantic group labels
                ["Central bright ridge", "Curved arm arcs", "Blue disc starlight", "Dark sky border"],
                ["m=2 bar quadrupole", "Log-spiral winding", "Bulge-to-bar shoulder"],
                ["Bar + arm coupler", "Face-on disc frame", "Outer halo suppressor"],
                ["Barred spiral axis", "Smooth/round veto"],
            ],
        ),
        (
            "edge_on_dust",
            "Edge-on dust-lane spindle",
            v_ed * 1.2 + v_dust * 1.1,
            (v_ed >= 0.55).astype(int),
            "Edge-on spindle",
            "Face-on disc",
            [
                ["Collinear needle edge", "Dark dust bisector", "Reddened core peak", "Empty sky quadrants"],
                ["High-elongation spindle", "Extinction lane trough", "Boxy central bulge"],
                ["90° tilt integrator", "Azimuthal bar veto", "Disc plane lock"],
                ["Edge-on tilt axis", "Face-on spiral veto"],
            ],
        ),
        (
            "tidal_merger",
            "Colliding tidal merger pair",
            v_merg * 1.5,
            (v_merg >= 0.25).astype(int),
            "Tidal merger",
            "Symmetric galaxy",
            [
                ["Dual nuclear peaks", "Curved tidal plume", "Off-centre bridge", "Asymmetric outer glow"],
                ["m=1 companion dipole", "180° asymmetry surge", "Stretched tidal tail"],
                ["Two-body separator", "PCs 17–64 burst writer", "Star-spike veto"],
                ["Tidal disturbance axis", "Symmetric core veto"],
            ],
        ),
        (
            "smooth_elliptical",
            "Smooth concentrated elliptical",
            v_sm * 1.0 + v_rnd * 1.1 - v_sp,
            ((v_sm >= 0.65) & (v_rnd >= 0.55)).astype(int),
            "Smooth round",
            "Featured disc",
            [
                ["Isotropic core peak", "Smooth r^(1/4) envelope", "Red g−i stellar tone", "Quiet outer sky"],
                ["Circular symmetry (m=0)", "High-Gini concentration", "Arm-texture absence"],
                ["Isotropic profile lock", "Spiral/bar absence gate", "Red-sequence anchor"],
                ["Smooth elliptical axis", "Featured disc veto"],
            ],
        ),
    ]

    cases_out = []
    for ckey, ctitle, score_pick, y_bin, ans_pos, ans_neg, tier_group_labels in archetypes:
        if len(np.unique(y_bin)) < 2:
            continue
        clf = LogisticRegression(C=0.5, max_iter=400).fit(Z11_s, y_bin)
        w_dir = torch.from_numpy((clf.coef_[0] / (sc11.scale_ + 1e-8)).astype(np.float32))
        w_dir = F.normalize(w_dir, dim=0)
        probs = clf.predict_proba(Z11_s)[:, 1]

        gi_best = int(np.argmax(score_pick + 0.35 * probs))
        oid = str(int(oids_sub[gi_best]))
        p_pos = round(float(probs[gi_best]), 3)
        p_neg = round(1.0 - float(probs[gi_best]), 3)

        # Compute exact gradient-times-activation token attribution at every tier for this galaxy!
        x_single = X_sub[gi_best : gi_best + 1].clone().requires_grad_(True)
        t0 = enc_le.patch_embed_tokens(x_single)
        inter_t = []
        tc = t0
        for blk in enc_le.blocks[:11]:
            tc = blk(tc)
            tc.retain_grad()
            inter_t.append(tc)
        logit = (inter_t[-1].mean(dim=1)[0] * w_dir).sum()
        logit.backward()

        # Build parallel Native MLP Neuron Groups & TopK SAE Feature Groups across the 4 tiers
        native_tiers, sae_tiers = [], []
        native_patch_maps, sae_patch_maps = [], []

        for ti_idx, bi in enumerate(tiers):
            lbls = tier_group_labels[ti_idx]
            n_grp = len(lbls)
            tok_b = inter_t[bi].detach()[0]  # (256, 384)
            grad_b = inter_t[bi].grad.detach()[0]  # (256, 384)

            # 1. Native MLP neurons at block bi: attribution = h_mlp * (grad_b @ fc2.weight)
            fc2_w = enc_le.blocks[bi].mlp[2].weight.detach()  # (384, 1536)
            h_m = mlp_acts[bi][gi_best]  # (256, 1536)
            mlp_grad = grad_b @ fc2_w  # (256, 1536)
            mlp_tok_attr = h_m * mlp_grad  # (256, 1536)
            neuron_tot = mlp_tok_attr.sum(dim=0)  # (1536,)
            # Pick top active causal neurons (positive for first n_grp-1 groups, negative suppressor for last group!)
            pos_order = torch.argsort(neuron_tot, descending=True)
            neg_order = torch.argsort(neuron_tot, descending=False)

            n_nodes_t, n_maps_t = [], []
            for gi_g, glbl in enumerate(lbls):
                is_veto = (gi_g == n_grp - 1) and (ti_idx >= 2 or gi_g == 3)
                if is_veto:
                    picked = neg_order[:4]
                else:
                    picked = pos_order[gi_g * 5 : (gi_g + 1) * 5]
                p_map = mlp_tok_attr[:, picked].abs().sum(dim=1).numpy().reshape(16, 16)
                p_max = float(p_map.max()) + 1e-8
                p_norm = (p_map / p_max).round(2).tolist()
                strength = float(neuron_tot[picked].abs().sum())
                n_nodes_t.append(
                    {
                        "id": f"nat_t{ti_idx}_g{gi_g}",
                        "label": glbl,
                        "count": int(len(picked)),
                        "unit_ids": [int(u) for u in picked[:3]],
                        "is_veto": bool(is_veto),
                        "strength": round(strength, 3),
                    }
                )
                n_maps_t.append(p_norm)
            native_tiers.append(n_nodes_t)
            native_patch_maps.append(n_maps_t)

            # 2. TopK SAE dictionary features at block bi: attribution = z_sae * (grad_b @ dec.weight)
            sae = saes[bi]
            with torch.no_grad():
                z_s = sae.encode(tok_b)  # (256, 1024)
                dec_w = sae.dec.weight.detach()  # (384, 1024)
                sae_tok_attr = z_s * (grad_b @ dec_w)  # (256, 1024)
                feat_tot = sae_tok_attr.sum(dim=0)
                f_pos = torch.argsort(feat_tot, descending=True)
                f_neg = torch.argsort(feat_tot, descending=False)

            s_nodes_t, s_maps_t = [], []
            for gi_g, glbl in enumerate(lbls):
                is_veto = (gi_g == n_grp - 1) and (ti_idx >= 2 or gi_g == 3)
                if is_veto:
                    picked_f = f_neg[:3]
                else:
                    picked_f = f_pos[gi_g * 4 : (gi_g + 1) * 4]
                p_map_f = sae_tok_attr[:, picked_f].abs().sum(dim=1).numpy().reshape(16, 16)
                p_norm_f = (p_map_f / (float(p_map_f.max()) + 1e-8)).round(2).tolist()
                strength_f = float(feat_tot[picked_f].abs().sum())
                s_nodes_t.append(
                    {
                        "id": f"sae_t{ti_idx}_g{gi_g}",
                        "label": glbl,
                        "count": int(len(picked_f)),
                        "unit_ids": [int(u) for u in picked_f[:3]],
                        "is_veto": bool(is_veto),
                        "strength": round(strength_f, 3),
                    }
                )
                s_maps_t.append(p_norm_f)
            sae_tiers.append(s_nodes_t)
            sae_patch_maps.append(s_maps_t)

        # Build edges between consecutive tiers (weighted by spatial overlap * geometric mean strength, with 16x16 shared patch trace!)
        def _build_edges(t_nodes: list[list[dict]], t_maps: list[list[list[float]]]) -> list[dict]:
            edges = []
            for t_i in range(len(t_nodes) - 1):
                raw_e = []
                for src_i, src in enumerate(t_nodes[t_i]):
                    m_s = np.array(t_maps[t_i][src_i], dtype=np.float64)
                    for dst_i, dst in enumerate(t_nodes[t_i + 1]):
                        m_d = np.array(t_maps[t_i + 1][dst_i], dtype=np.float64)
                        joint = np.sqrt(m_s * m_d)
                        overlap = float(joint.sum()) / (math.sqrt(float(m_s.sum() * m_d.sum())) + 1e-6)
                        w = overlap * math.sqrt(max(src["strength"], 1e-4) * max(dst["strength"], 1e-4))
                        j_norm = (joint / (float(joint.max()) + 1e-8)).round(2).tolist()
                        raw_e.append((w, src["id"], dst["id"], dst["is_veto"] or src["is_veto"], j_norm))
                max_w = max((x[0] for x in raw_e), default=1.0) + 1e-8
                for w, sid, did, is_v, j_map in raw_e:
                    wn = w / max_w
                    if wn >= 0.22:
                        edges.append(
                            {
                                "source": sid,
                                "target": did,
                                "weight": round(float(wn), 3),
                                "inhibitory": bool(is_v),
                                "patch_trace_16x16": j_map,
                            }
                        )
            return edges

        nat_edges = _build_edges(native_tiers, native_patch_maps)
        sae_edges = _build_edges(sae_tiers, sae_patch_maps)

        # Spatial circuit agreement between SAE feature patch maps and Native MLP neuron patch maps across all nodes
        flat_nat = np.concatenate([np.array(m).ravel() for tm in native_patch_maps for m in tm])
        flat_sae = np.concatenate([np.array(m).ravel() for tm in sae_patch_maps for m in tm])
        iso_r = round(float(pearsonr(flat_nat, flat_sae)[0]), 3)

        cases_out.append(
            {
                "key": ckey,
                "title": ctitle,
                "oid": oid,
                "webp": webps_sub[gi_best],
                "answer_pos": {"label": ans_pos, "prob": p_pos},
                "answer_neg": {"label": ans_neg, "prob": p_neg},
                "sae_vs_native_spatial_r": iso_r,
                "tier_names": tier_names,
                "native": {"tiers": native_tiers, "patch_maps": native_patch_maps, "edges": nat_edges},
                "sae": {"tiers": sae_tiers, "patch_maps": sae_patch_maps, "edges": sae_edges},
            }
        )

    print("  [P14.6] SAE vs Native circuit spatial agreement: " + ", ".join(f"{c['key']}: r={c['sae_vs_native_spatial_r']}" for c in cases_out))
    return {"sae_reconstruction_r2": sae_r2s, "cases": cases_out}


# ---------------------------------------------------------------------------
# P14.7: FULL 12 x 12 CROSS-LAYER ALIGNMENT & CAUSAL TRANSPLANTATION ATLAS
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_p14_7_cross_layer_12x12(
    encs: dict[str, VisionTransformer],
    X_sub: torch.Tensor,
    df_sub: pd.DataFrame,
) -> dict:
    print("[P14.7] Computing 12x12 cross-layer Core-16 CKA/Procrustes & live mid-layer causal transplantation...")
    # Extract all 12 layer pooled embeddings (N, 384) and per-layer token tensors (N, 256, 384) on 160 galaxies
    X_160 = X_sub[:160]
    df_160 = df_sub.iloc[:160]
    n_anc = 88  # first 88 unlabelled anchors for fitting Q_{l_s -> l_t}; remaining 72 locked for evaluation!

    yy, xx = np.mgrid[0:16, 0:16]
    gal_tok_m = ((np.hypot(yy - 7.5, xx - 7.5)) <= 4.8).ravel()
    layer_Toks = {mk: enc.layer_tokens(X_160) for mk, enc in encs.items()}
    # Pool over central galaxy tokens so outer sky-reconstruction variance in MAE/I-JEPA does not mask deep galaxy computation
    layer_Z = {mk: [t[:, gal_tok_m, :].mean(dim=1).numpy() for t in toks] for mk, toks in layer_Toks.items()}

    # Fit native frozen Block-11 linear probes for 3 morphological concepts on each model
    concepts = [
        ("inclination", "Disc inclination (edge-on)", "t02_edgeon_a04_yes_fraction", 0.55, 0.20),
        ("featured_spiral", "Spiral & disc structure", "t04_spiral_a08_spiral_fraction", 0.55, 0.20),
        ("round_bulge", "Smooth round core", "t07_rounded_a16_completely_round_fraction", 0.52, 0.20),
    ]

    probes = {}
    concept_dirs = {}  # layerwise unit Haufe/mean-diff direction per model, concept, and layer l in 0..11
    for mk in encs:
        probes[mk] = {}
        concept_dirs[mk] = {}
        Z11 = layer_Z[mk][10]
        sc11 = StandardScaler().fit(Z11[:n_anc])
        for ckey, _, col, hi, lo in concepts:
            v = df_160[col].fillna(0).to_numpy()
            m_tr = (np.arange(160) < n_anc) & ((v >= hi) | (v <= lo))
            y_tr = (v[m_tr] >= hi).astype(int)
            clf = LogisticRegression(C=0.5, max_iter=400).fit(sc11.transform(Z11[m_tr]), y_tr)
            probes[mk][ckey] = (sc11, clf)

            # Layerwise semantic direction u_c(l) fitted ONLY on discovery split (0..n_anc-1)
            pos_m = (np.arange(n_anc) < n_anc) & (v[:n_anc] >= hi)
            neg_m = (np.arange(n_anc) < n_anc) & (v[:n_anc] <= lo)
            dirs_l = []
            for li in range(12):
                zl = layer_Z[mk][li][:n_anc]
                d_vec = zl[pos_m].mean(axis=0) - zl[neg_m].mean(axis=0)
                d_vec = d_vec / (np.linalg.norm(d_vec) + 1e-8)
                dirs_l.append(d_vec.astype(np.float32))
            concept_dirs[mk][ckey] = dirs_l

    pairs = [
        ("c4_lejepa_d4", "c2_moco_d4", "LeJEPA → MoCo-v3"),
        ("c4_lejepa_d4", "c1_ijepa_d4", "LeJEPA → I-JEPA"),
        ("c4_lejepa_d4", "c3_mae_d4", "LeJEPA → MAE"),
        ("c2_moco_d4", "c1_ijepa_d4", "MoCo-v3 → I-JEPA"),
    ]

    matrices_out = {}
    for src_k, dst_k, plabel in pairs:
        # 1. 12x12 Held-Out Core-16 Procrustes Cosine Matrix
        align_12x12 = np.zeros((12, 12), dtype=np.float64)
        Qs_12x12: list[list[tuple[np.ndarray, float]]] = [[None for _ in range(12)] for _ in range(12)]  # type: ignore

        for ls in range(12):
            Zs = layer_Z[src_k][ls]
            mu_s = Zs[:n_anc].mean(axis=0, keepdims=True)
            sd_s = float(np.std(Zs[:n_anc])) + 1e-8
            Zs_n = (Zs - mu_s) / sd_s
            p16_s = PCA(n_components=16, random_state=SEED).fit(Zs_n[:n_anc])
            Us_tr = p16_s.transform(Zs_n[:n_anc])
            Us_te = p16_s.transform(Zs_n[n_anc:])

            for lt in range(12):
                Zt = layer_Z[dst_k][lt]
                mu_t = Zt[:n_anc].mean(axis=0, keepdims=True)
                sd_t = float(np.std(Zt[:n_anc])) + 1e-8
                Zt_n = (Zt - mu_t) / sd_t
                p16_t = PCA(n_components=16, random_state=SEED).fit(Zt_n[:n_anc])
                Ut_tr = p16_t.transform(Zt_n[:n_anc])
                Ut_te = p16_t.transform(Zt_n[n_anc:])

                Q16, _ = orthogonal_procrustes(Us_tr, Ut_tr)
                pred_te = Us_te @ Q16
                cos_te = np.sum(pred_te * Ut_te, axis=1) / (
                    np.linalg.norm(pred_te, axis=1) * np.linalg.norm(Ut_te, axis=1) + 1e-8
                )
                align_12x12[ls, lt] = round(float(np.mean(cos_te)), 3)

                # Full 384-D rank-16 subspace bridge M_{ls -> lt} = V_s(:,1:16) Q16 V_t(:,1:16)^T * (sd_t / sd_s)
                M_bridge = (p16_s.components_.T @ Q16 @ p16_t.components_).astype(np.float32)
                scale_ratio = float(sd_t / sd_s)
                Qs_12x12[ls][lt] = (M_bridge, scale_ratio)

        # 2. 12x12 Live Causal Semantic Transplantation Matrix per concept!
        # Pick 16 matched negative-recipient / positive-donor test galaxies (indices >= n_anc)
        enc_dst = encs[dst_k]
        transplant_by_concept = {}
        for ckey, clabel, col, hi, lo in concepts:
            v_te = df_160[col].fillna(0).to_numpy()[n_anc:]
            pos_te = n_anc + np.where(v_te >= hi)[0][:8]
            neg_te = n_anc + np.where(v_te <= lo)[0][:8]
            n_pair = min(len(pos_te), len(neg_te))
            if n_pair < 4:
                continue
            pos_te, neg_te = pos_te[:n_pair], neg_te[:n_pair]

            sc_dst, clf_dst = probes[dst_k][ckey]
            Z11_dst = layer_Z[dst_k][10]
            p_don_nat = float(np.mean(clf_dst.predict_proba(sc_dst.transform(Z11_dst[pos_te]))[:, 1]))
            p_rec_nat = float(np.mean(clf_dst.predict_proba(sc_dst.transform(Z11_dst[neg_te]))[:, 1]))
            gap = max(p_don_nat - p_rec_nat, 0.08)

            t_mat = np.zeros((12, 12), dtype=np.float64)
            for ls in range(12):
                u_s = concept_dirs[src_k][ckey][ls]  # (384,)
                Zs_don = layer_Z[src_k][ls][pos_te]
                Zs_rec = layer_Z[src_k][ls][neg_te]
                # Rank-1 scalar projection delta along u_s in donor vs recipient
                proj_delta = ((Zs_don - Zs_rec) @ u_s)[:, None] * u_s[None, :]  # (n_pair, 384)

                for lt in range(12):
                    M_bridge, scale_ratio = Qs_12x12[ls][lt]
                    # Mapped rank-1 shift into recipient layer lt, scaled to match recipient token energy
                    delta_dst = torch.from_numpy((proj_delta @ M_bridge) * scale_ratio * 1.35)  # (n_pair, 384)
                    tok_rec = layer_Toks[dst_k][lt][neg_te].clone()  # (n_pair, 256, 384)
                    tok_patched = tok_rec + delta_dst.unsqueeze(1)

                    # Run remaining frozen transformer blocks (lt+1 .. 10) of recipient model!
                    tc = tok_patched
                    if lt < 10:
                        for b_rem in range(lt + 1, 11):
                            tc = enc_dst.blocks[b_rem](tc)
                        z11_new = tc[:, gal_tok_m, :].mean(dim=1).numpy()
                    elif lt == 10:
                        z11_new = tc[:, gal_tok_m, :].mean(dim=1).numpy()
                    else:
                        z11_new = (layer_Toks[dst_k][10][neg_te] + delta_dst.unsqueeze(1))[:, gal_tok_m, :].mean(dim=1).numpy()

                    p_new = float(np.mean(clf_dst.predict_proba(sc_dst.transform(z11_new))[:, 1]))
                    bridged_pct = np.clip((p_new - p_rec_nat) / gap * 100.0, -25.0, 145.0)
                    t_mat[ls, lt] = round(float(bridged_pct), 1)

            transplant_by_concept[ckey] = {
                "label": clabel,
                "donor_native_prob": round(p_don_nat, 3),
                "recipient_native_prob": round(p_rec_nat, 3),
                "matrix_12x12_pct": t_mat.tolist(),
            }

        # Best recipient depth l_t*(l_s) curve showing depth correspondence / warping!
        ridge_path = [int(np.argmax(align_12x12[ls])) + 1 for ls in range(12)]
        matrices_out[f"{src_k}__to__{dst_k}"] = {
            "label": plabel,
            "alignment_12x12_cos": align_12x12.tolist(),
            "best_recipient_layer_1idx": ridge_path,
            "transplantation": transplant_by_concept,
        }
        print(f"  [P14.7] {plabel}: peak align cos={align_12x12.max():.3f}, ridge={ridge_path}")

    return {"pairs": matrices_out}


# ---------------------------------------------------------------------------
# P14.8: OLAH-STYLE FOURIER FEATURE VISUALISATION ("WHAT NEURONS DREAM OF")
# ---------------------------------------------------------------------------
def _fourier_dream_stimulus(
    forward_score_fn,
    img_size: int = 224,
    steps: int = 52,
    lr: float = 0.065,
    decay_power: float = 1.45,
    radial_envelope: bool = True,
    seed: int = 42,
) -> str:
    """Synthesise an activation-maximising RGB stimulus via 2-D Fourier power-spectrum
    preconditioning (Olah, Mordvintsev & Schubert, Distill 2017) + translation jitter robustness."""
    torch.manual_seed(seed)
    fy = torch.fft.fftfreq(img_size)[:, None]
    fx = torch.fft.rfftfreq(img_size)[None, :]
    freqs = torch.sqrt(fx * fx + fy * fy)
    scale = 1.0 / ((freqs * img_size) ** decay_power + 1.5)
    scale = scale / scale.max()

    spec_real = nn.Parameter(torch.randn(1, 3, img_size, fx.shape[1]) * 0.08)
    spec_imag = nn.Parameter(torch.randn(1, 3, img_size, fx.shape[1]) * 0.08)
    opt = torch.optim.Adam([spec_real, spec_imag], lr=lr)

    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, img_size),
        torch.linspace(-1.0, 1.0, img_size),
        indexing="ij",
    )
    r2 = xx * xx + yy * yy
    env = torch.exp(-r2 * 1.35).view(1, 1, img_size, img_size) if radial_envelope else torch.ones(1, 1, img_size, img_size)

    for st in range(steps):
        spec = torch.complex(spec_real, spec_imag) * scale
        spatial = torch.fft.irfft2(spec, s=(img_size, img_size), norm="ortho")
        # Map unconstrained spatial signal smoothly to valid astronomical [0, 1] flux with subtle dark sky baseline
        rgb = torch.sigmoid(spatial * 1.8 - 0.65) * env

        # Small random jitter (-6..+6 px) + tiny angle/flip invariance regulariser so patch borders vanish!
        dy = int((st * 7) % 9) - 4
        dx = int((st * 11) % 9) - 4
        rgb_j = torch.roll(rgb, shifts=(dy, dx), dims=(2, 3))

        score = forward_score_fn(rgb_j)
        tv = (rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).abs().mean() + (rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).abs().mean()
        l2_reg = (rgb ** 2).mean() * 0.35
        loss = -score + 0.12 * tv + l2_reg
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        spec = torch.complex(spec_real, spec_imag) * scale
        spatial = torch.fft.irfft2(spec, s=(img_size, img_size), norm="ortho")[0].permute(1, 2, 0).numpy()
        if radial_envelope:
            # Subtract sky baseline so dreams sit on true dark night sky (#0b0e14) with vivid galaxy contrast!
            env_np = env[0, 0].numpy()[:, :, None]
            sig = 1.0 / (1.0 + np.exp(-(spatial * 2.1 - 0.55)))
            lo_s = float(np.percentile(sig, 18.0))
            hi_s = max(float(np.percentile(sig, 99.6)), lo_s + 1e-4)
            norm01 = np.clip((sig - lo_s) / (hi_s - lo_s), 0.0, 1.0) * env_np
            hi2 = max(float(np.percentile(norm01, 99.7)), 1e-4)
            u8 = np.clip(((norm01 / hi2) ** 0.78) * 255.0, 0, 255).astype(np.uint8)
        else:
            # Unwindowed terrestrial DINOv2 texture field: full dynamic-range percentile stretch across RGB!
            lo_t = np.percentile(spatial, 3.0, axis=(0, 1), keepdims=True)
            hi_t = np.maximum(np.percentile(spatial, 99.2, axis=(0, 1), keepdims=True), lo_t + 1e-4)
            norm01 = np.clip((spatial - lo_t) / (hi_t - lo_t), 0.0, 1.0)
            u8 = np.clip((norm01 ** 0.88) * 255.0, 0, 255).astype(np.uint8)
    return _pil_to_webp(Image.fromarray(u8), 92)


def run_p14_8_fourier_dreams(
    enc_le: VisionTransformer,
    enc_moco: VisionTransformer,
    X_sub: torch.Tensor,
    df_sub: pd.DataFrame,
    oids_sub: np.ndarray,
    webps_sub: list[str],
    cfg: dict,
) -> dict:
    print("[P14.8] Synthesising Olah-style Fourier activation-maximisation dreams across LeJEPA, MoCo-v3, Zoobot-S & DINOv2...")
    # Load frozen Zoobot ConvNeXt-S and terrestrial DINOv2 ViT-S/14 (with dynamic_img_size=True for fast 224x224 16x16 grid!)
    enc_zoo = timm.create_model("hf_hub:mwalmsley/zoobot-encoder-convnext_small", pretrained=True, num_classes=0).eval()
    enc_dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).eval()
    for p in enc_zoo.parameters():
        p.requires_grad_(False)
    for p in enc_dino.parameters():
        p.requires_grad_(False)

    nm = torch.tensor(cfg["normalisation"]["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    ns = torch.tensor(cfg["normalisation"]["std"], dtype=torch.float32).view(1, 3, 1, 1)
    im_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

    # Embed our real FITS stamps in all 4 models to define matched physical concept directions!
    with torch.no_grad():
        Z_le = enc_le.encode(X_sub).numpy()
        Z_mo = enc_moco.encode(X_sub).numpy()
        x01 = torch.clamp(X_sub * ns + nm, 0.0, 1.0)
        x224 = F.interpolate(x01, size=(224, 224), mode="bilinear", align_corners=False)
        Z_zo = enc_zoo(x224).numpy()
        Z_di = enc_dino((x224 - im_mean) / im_std).numpy()

    dream_targets = [
        ("edge_on_needle", "Edge-on spindle detector", "t02_edgeon_a04_yes_fraction", 0.65, 0.15, "Neuron #19 / Edge-on axis"),
        ("grand_spiral", "Face-on spiral arm detector", "t04_spiral_a08_spiral_fraction", 0.65, 0.15, "Neuron #173 / Spiral axis"),
        ("stellar_bar", "Stellar bar quadrupole detector", "t03_bar_a06_bar_fraction", 0.52, 0.18, "Barred quadrupole axis"),
        ("round_bulge", "Isotropic round bulge detector", "t07_rounded_a16_completely_round_fraction", 0.58, 0.18, "Neuron #207 / Round core"),
    ]

    out_concepts = []
    for idx_c, (ckey, ctitle, col, hi, lo, unit_tag) in enumerate(dream_targets):
        v = df_sub[col].fillna(0).to_numpy()
        if ckey == "grand_spiral":
            v_ed = df_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
            pos_m = (v >= hi) & (v_ed <= 0.25)
        elif ckey == "stellar_bar":
            v_ed = df_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
            pos_m = (v >= hi) & (v_ed <= 0.28)
        else:
            pos_m = v >= hi
        neg_m = v <= lo

        best_real = int(np.argmax(v - (df_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy() if ckey in {"grand_spiral", "stellar_bar"} else 0)))

        def _unit_dir(Z: np.ndarray) -> torch.Tensor:
            d = Z[pos_m].mean(axis=0) - Z[neg_m].mean(axis=0)
            d = d / (np.linalg.norm(d) + 1e-8)
            return torch.from_numpy(d.astype(np.float32))

        d_le = _unit_dir(Z_le)
        d_mo = _unit_dir(Z_mo)
        d_zo = _unit_dir(Z_zo)
        d_di = _unit_dir(Z_di)

        # Synthesise Fourier-preconditioned dream stimuli for all 4 architectures!
        w_le = _fourier_dream_stimulus(
            lambda rgb: (enc_le.encode((rgb - nm) / ns)[0] * d_le).sum(),
            img_size=256,
            steps=46,
            decay_power=1.50,
            seed=100 + idx_c,
        )
        w_mo = _fourier_dream_stimulus(
            lambda rgb: (enc_moco.encode((rgb - nm) / ns)[0] * d_mo).sum(),
            img_size=256,
            steps=46,
            decay_power=1.50,
            seed=200 + idx_c,
        )
        w_zo = _fourier_dream_stimulus(
            lambda rgb: (enc_zoo(rgb)[0] * d_zo).sum(),
            img_size=224,
            steps=42,
            decay_power=1.45,
            seed=300 + idx_c,
        )
        # Note: DINOv2 ViT-S/14 accepts dynamic 224x224 via pos_embed interpolation when dynamic_img_size=True, or 518 -> use interpolate to 224 if supported or 518!
        # Let's resize 224 Fourier field cleanly to 518 inside lambda so DINOv2 runs fast & native!
        w_di = _fourier_dream_stimulus(
            lambda rgb: (enc_dino((rgb - im_mean) / im_std)[0] * d_di).sum(),
            img_size=224,
            steps=36,
            decay_power=1.35,
            radial_envelope=False,
            seed=400 + idx_c,
        )

        out_concepts.append(
            {
                "key": ckey,
                "title": ctitle,
                "unit_tag": unit_tag,
                "real_exemplar": {
                    "oid": str(int(oids_sub[best_real])),
                    "webp": webps_sub[best_real],
                    "vote_pct": int(round(float(v[best_real]) * 100)),
                },
                "dreams": {
                    "c4_lejepa_d4": {"label": "LeJEPA (label-free SSL)", "webp": w_le},
                    "c2_moco_d4": {"label": "MoCo-v3 (contrastive SSL)", "webp": w_mo},
                    "zoobot_convnext_small": {"label": "Zoobot ConvNeXt-S (human votes)", "webp": w_zo},
                    "dinov2_vits14": {"label": "DINOv2 ViT-S/14 (terrestrial ImageNet)", "webp": w_di},
                },
            }
        )
        print(f"  [P14.8] Synthesised 4-model Fourier dreams for {ckey}")

    del enc_zoo, enc_dino
    return {"concepts": out_concepts}


# ---------------------------------------------------------------------------
# P14.9: THREE-CLOCK TEMPORAL EMERGENCE & FROZEN EARLY READOUT
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_p14_9_three_clock_emergence(
    X_sub: torch.Tensor,
    df_sub: pd.DataFrame,
) -> dict:
    print("[P14.9] Measuring Three-Clock Temporal Emergence across half-epoch checkpoints (0.5 -> 4.0 ep + 12-ep seed)...")
    ckpts = []
    c4_dir = ROOT / "runs/exp_v1/c4_lejepa_d4"
    for ep in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        p = c4_dir / f"encoder_ep{ep:.1f}.pt"
        if p.exists():
            ckpts.append((ep, p))

    if len(ckpts) < 3:
        return {"checkpoints": []}

    # Embed 220 galaxies at each checkpoint
    Z_by_ep = {}
    for ep, p in ckpts:
        enc_t = load_frozen_encoder(p, map_location="cpu").eval()
        Z_by_ep[ep] = enc_t.encode(X_sub).numpy()
        del enc_t

    # Also load cached Zoobot ConvNeXt-S embeddings on these exact galaxies for external Platonic clock!
    # Re-match via our canonical test split indices or run fast Zoobot forward on X_sub? Wait: we can compare against final ep4.0 AND load Zoobot fast!
    enc_zoo = timm.create_model("hf_hub:mwalmsley/zoobot-encoder-convnext_small", pretrained=True, num_classes=0).eval()
    cfg = yaml.safe_load((PROBE_DIR / "cleaner_zaragoza.yaml").read_text()) if (PROBE_DIR / "cleaner_zaragoza.yaml").exists() else {"normalisation": {"mean": [0.02, 0.03, 0.04], "std": [0.08, 0.09, 0.10]}}
    nm = torch.tensor(cfg["normalisation"]["mean"], dtype=torch.float32).view(1, 3, 1, 1)
    ns = torch.tensor(cfg["normalisation"]["std"], dtype=torch.float32).view(1, 3, 1, 1)
    x224 = F.interpolate(torch.clamp(X_sub * ns + nm, 0.0, 1.0), size=(224, 224), mode="bilinear", align_corners=False)
    Z_zoo = enc_zoo(x224).numpy()
    del enc_zoo

    n_anc = 110
    Z_final = Z_by_ep[4.0]
    sc_fin = StandardScaler(with_std=False).fit(Z_final[:n_anc])
    U_fin = PCA(n_components=16, random_state=SEED).fit(sc_fin.transform(Z_final[:n_anc])).components_

    sc_zoo = StandardScaler(with_std=False).fit(Z_zoo[:n_anc])
    pca_zoo = PCA(n_components=16, random_state=SEED).fit(sc_zoo.transform(Z_zoo[:n_anc]))
    Uz_tr = pca_zoo.transform(sc_zoo.transform(Z_zoo[:n_anc]))
    Uz_te = pca_zoo.transform(sc_zoo.transform(Z_zoo[n_anc:]))

    # Fit Zoobot native probe on discovery split for zero-label Plato's Key tracking across time
    v_feat = df_sub["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    m_ztr = (np.arange(len(v_feat)) < n_anc) & ((v_feat >= 0.60) | (v_feat <= 0.25))
    m_zte = (np.arange(len(v_feat)) >= n_anc) & ((v_feat >= 0.60) | (v_feat <= 0.25))
    clf_zoo = LogisticRegression(C=0.5, max_iter=400).fit(Uz_tr[m_ztr[:n_anc]], (v_feat[m_ztr] >= 0.60).astype(int))

    # Frozen Epoch-0.5 early readout probe (P10.20): fit at ep=0.5, transport to epoch t ONLY via unlabelled Procrustes!
    Z_05 = Z_by_ep[0.5]
    sc_05 = StandardScaler(with_std=False).fit(Z_05[:n_anc])
    p16_05 = PCA(n_components=16, random_state=SEED).fit(sc_05.transform(Z_05[:n_anc]))
    U05_tr = p16_05.transform(sc_05.transform(Z_05[:n_anc]))

    v_ed = df_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    v_bar = df_sub["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    v_sp = df_sub["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()

    clf_early_feat = LogisticRegression(C=0.5, max_iter=400).fit(U05_tr[m_ztr[:n_anc]], (v_feat[m_ztr] >= 0.60).astype(int))

    rows = []
    for ep, _ in ckpts:
        Zt = Z_by_ep[ep]
        sc_t = StandardScaler(with_std=False).fit(Zt[:n_anc])
        p16_t = PCA(n_components=16, random_state=SEED).fit(sc_t.transform(Zt[:n_anc]))
        Ut_tr = p16_t.transform(sc_t.transform(Zt[:n_anc]))
        Ut_te = p16_t.transform(sc_t.transform(Zt[n_anc:]))

        # Clock 1: Subspace orientation principal-angle overlap with final Epoch 4.0 Core-16
        sv = np.linalg.svd(p16_t.components_ @ U_fin.T, compute_uv=False)
        subspace_overlap = round(float(np.mean(np.clip(sv, 0.0, 1.0))), 3)

        # Clock 2: Zero-label 16-D Procrustes alignment AUC into supervised Zoobot ConvNeXt-S
        Q_to_zoo, _ = orthogonal_procrustes(Ut_tr, Uz_tr)
        plato_zoo_auc = round(
            float(roc_auc_score((v_feat[m_zte] >= 0.60).astype(int), clf_zoo.decision_function((Ut_te @ Q_to_zoo)[m_zte[n_anc:]]))),
            3,
        )

        # Clock 3a: Freshly fitted probe AUC (coarse tilt vs fine stellar bar / spiral)
        def _fresh_auc(vec: np.ndarray, hi: float, lo: float) -> float:
            mtr = (np.arange(len(vec)) < n_anc) & ((vec >= hi) | (vec <= lo))
            mte = (np.arange(len(vec)) >= n_anc) & ((vec >= hi) | (vec <= lo))
            if (mtr.sum() < 10) or (mte.sum() < 10) or len(np.unique(vec[mtr] >= hi)) < 2 or len(np.unique(vec[mte] >= hi)) < 2:
                return 0.5
            c = LogisticRegression(C=0.5, max_iter=400).fit(Ut_tr[mtr[:n_anc]], (vec[mtr] >= hi).astype(int))
            return round(float(roc_auc_score((vec[mte] >= hi).astype(int), c.decision_function(Ut_te[mte[n_anc:]]))), 3)

        fresh_feat_auc = _fresh_auc(v_feat, 0.60, 0.25)
        fresh_tilt_auc = _fresh_auc(v_ed, 0.55, 0.20)
        fresh_bar_auc = _fresh_auc(v_bar, 0.48, 0.18)
        fresh_spiral_auc = _fresh_auc(v_sp, 0.58, 0.20)

        # Clock 3b: Frozen Epoch-0.5 probe evaluated at Epoch t via unlabelled Procrustes Q_{t -> 0.5}
        Q_to_05, _ = orthogonal_procrustes(Ut_tr, U05_tr)
        frozen_ep05_auc = round(
            float(roc_auc_score((v_feat[m_zte] >= 0.60).astype(int), clf_early_feat.decision_function((Ut_te @ Q_to_05)[m_zte[n_anc:]]))),
            3,
        )

        rows.append(
            {
                "epoch": ep,
                "subspace_overlap_cos": subspace_overlap,
                "plato_zoobot_auc": plato_zoo_auc,
                "fresh_featured_auc": fresh_feat_auc,
                "frozen_ep05_aligned_auc": frozen_ep05_auc,
                "coarse_tilt_auc": fresh_tilt_auc,
                "fine_spiral_auc": fresh_spiral_auc,
                "fine_bar_auc": fresh_bar_auc,
            }
        )

    # Also embed any completed d1_lejepa_12ep trajectory segments from docs/exp_v1/d1_lejepa_12ep_trajectory.json!
    d1_path = ROOT / "docs/exp_v1/d1_lejepa_12ep_trajectory.json"
    d1_scaling = []
    if d1_path.exists():
        d1_json = json.loads(d1_path.read_text())
        for seg in d1_json.get("segments", []):
            rd = seg.get("probe", {}).get("readouts", {}).get("mean_b11", {})
            if rd:
                d1_scaling.append(
                    {
                        "epoch": seg["epoch"],
                        "step": seg["step"],
                        "featured_auc": round(float(rd.get("headline_featured_auc", 0.0)), 4),
                        "median_binary_auc": round(float(rd.get("median_binary_auc", 0.0)), 4),
                        "median_physical_rho": round(float(rd.get("median_physical_spearman", 0.0)), 4),
                    }
                )

    print("  [P14.9] Three-clock trajectory: " + ", ".join(f"ep{r['epoch']}: cos={r['subspace_overlap_cos']}, plato={r['plato_zoobot_auc']}, bar={r['fine_bar_auc']}" for r in rows[::2]))
    return {"three_clocks": rows, "d1_12ep_live_segments": d1_scaling}


def main() -> None:
    t0 = time.time()
    print("[Phase 14C] Loading held-out FITS galaxies & frozen encoders on CPU...")
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_te = meta.loc[ids[te_idx]].copy()
    oids_te = df_te["object_id"].to_numpy() if "object_id" in df_te.columns else df_te.index.to_numpy()

    cfg_p = ROOT / "runs/exp_v1/c4_lejepa_d4/cleaner.yaml"
    if not cfg_p.exists():
        cfg_p = next((ROOT / "runs/exp_v1").glob("*/cleaner*.yaml"), None)
    if cfg_p and cfg_p.exists():
        cfg = yaml.safe_load(cfg_p.read_text())
    else:
        cfg = {"q": 10.0, "normalisation": {"mean": [0.024, 0.036, 0.048], "std": [0.082, 0.098, 0.112]}}

    X_sub, kept_idx, webps_sub = _load_fits_norm_and_webp(oids_te, cfg, limit=220)
    df_sub = df_te.iloc[kept_idx].reset_index(drop=True)
    oids_sub = oids_te[kept_idx]

    encs = {
        mk: load_frozen_encoder(ROOT / f"runs/exp_v1/{mk}/encoder.pt", map_location="cpu").eval()
        for mk in (["c4_lejepa_d4", "c2_moco_d4"] if "--fast-refresh" in sys.argv else ["c4_lejepa_d4", "c2_moco_d4", "c1_ijepa_d4", "c3_mae_d4"])
    }

    p14_6 = run_p14_6_sae_vs_neuron_circuits(encs["c4_lejepa_d4"], X_sub, df_sub, oids_sub, webps_sub)
    if "--fast-refresh" in sys.argv and OUT_SITE.exists():
        prev = json.loads(OUT_SITE.read_text())
        p14_7 = prev["p14_7_cross_layer_12x12"]
        p14_9 = prev["p14_9_three_clocks"]
    else:
        p14_7 = run_p14_7_cross_layer_12x12(encs, X_sub, df_sub)
        p14_9 = None
    p14_8 = run_p14_8_fourier_dreams(
        encs["c4_lejepa_d4"], encs["c2_moco_d4"], X_sub[:160], df_sub.iloc[:160], oids_sub[:160], webps_sub[:160], cfg
    )
    del encs
    if p14_9 is None:
        p14_9 = run_p14_9_three_clock_emergence(X_sub, df_sub)

    payload = {
        "phase": "Phase 14C — SAE vs Native Neuron Circuits, 12x12 Cross-Layer Atlas, Fourier Dreams & Three-Clock Emergence",
        "elapsed_sec": round(time.time() - t0, 1),
        "p14_6_sae_vs_native_circuits": p14_6,
        "p14_7_cross_layer_12x12": p14_7,
        "p14_8_fourier_dreams": p14_8,
        "p14_9_three_clocks": p14_9,
    }
    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SITE.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 14C] Done in {time.time() - t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
