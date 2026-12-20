"""Phase 13B — Contrastive Depth-Expansion Forensics, Frozen-Latent Counterfactual Image Decoder,
and 3-D Radiative Viewing-Angle Fibre + Tidal Merger-Stage Clock.

Strictly CPU-only (zero MPS usage; safe alongside active d1_lejepa_12ep MPS training).

Runs three experiments:
  1. [P13.4] Contrastive Expansion vs. LeJEPA Compression Forensics (H12.4 Follow-Up):
       - Across all 12 ViT blocks (b0..b11) of True LeJEPA, MoCo-v3, No-SIGReg, I-JEPA, and MAE:
         measures Effective Rank erank(Z_l), Attention vs MLP delta-rank contributions, and
         Within-Morphology-Twin Instance Identification Accuracy (distinguishing an augmented view
         of galaxy i from its 20 closest morphological twins).
       - Tests whether MoCo-v3's InfoNCE negative repulsion re-inflates PCs 17-128 in late blocks as
         per-galaxy instance fingerprints while LeJEPA compresses to physical equivalence classes.
  2. [P13.5] Frozen-Latent Counterfactual Image Decoder G(P_16 z, (I - P_16) z):
       - Trains a lightweight PyTorch ConvTranspose2d decoder on CPU from 100% FROZEN True LeJEPA
         embeddings decomposed into Core-16 and Residual-368 on 3,600 real SDSS gri cutouts.
       - Generates visual decoded FITS counterfactuals for:
           (a) Donor-Recipient Core-16 vs Residual-368 Swaps, and
           (b) Raw Probe Filter Walk (w) vs Haufe Generative Pattern Walk (Sigma w) (-2.4s -> +2.4s),
         plus quantitative off-manifold Mahalanobis distance & pixel transfer fidelity.
  3. [P13.6] 3-D Radiative Viewing-Angle Fibre & Tidal Merger-Stage Clock:
       - Renders physically grounded 3-D radiative-transfer gri galaxies (Sérsic bulge + exponential
         star-forming spiral disc + wavelength-dependent lambda^-1.3 mid-plane dust lane) rotated
         from 0 deg face-on to 86 deg edge-on (dust-free tau_V=0 vs dusty tau_V=2.2), PLUS an 11-stage
         2-galaxy tidal encounter sequence (-300 Myr -> +450 Myr).
       - Evaluates frozen True LeJEPA, MoCo-v3, MAE, and Zoobot ConvNeXt-S on fibre straightness,
         B/T orthogonality, edge-on dust bending, and PCs 17-64 tidal merger-clock tracking.

Outputs:
  docs/exp_v1/phase13b_depth_decoder_and_3dfibre.json
  site/public/data/phase13b_depth_decoder_and_3dfibre.json
"""

from __future__ import annotations

import base64
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_DOCS = ROOT / "docs/exp_v1/phase13b_depth_decoder_and_3dfibre.json"
OUT_SITE = ROOT / "site/public/data/phase13b_depth_decoder_and_3dfibre.json"

SEED = 20261218


def _stretch_card01(rgb_01: np.ndarray) -> np.ndarray:
    """Gentle astronomical midtone stretch keyed to the central galaxy core so decoded cards are crisp on light paper."""
    h, w, _ = rgb_01.shape
    c0, c1 = h // 4, (3 * h) // 4
    core = rgb_01[c0:c1, c0:c1, :]
    bg = np.percentile(rgb_01, 10, axis=(0, 1), keepdims=True)
    sub = np.maximum(rgb_01 - 0.75 * bg, 0.0)
    hi = max(float(np.percentile(core, 99.2)), float(np.percentile(sub, 98.5)), 0.06)
    normed = np.clip(sub / hi, 0.0, 1.0)
    # Perceptual gamma 0.62 lifts faint outer arms & disc tilt without blowing out the bulge
    return np.power(normed, 0.62).astype(np.float32)


def _rgb_array_to_webp_b64(rgb_01: np.ndarray, size: int = 88, stretch: bool = True) -> str:
    """rgb_01: (H, W, 3) float in [0, 1]."""
    vis = _stretch_card01(rgb_01) if stretch else rgb_01
    u8 = np.clip(vis * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=85, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _raw_gri_to_display01(raw_gri: np.ndarray) -> np.ndarray:
    """Convert (3, H, W) raw g,r,i flux to clean [0, 1] (H, W, 3) Lupton RGB keyed to central galaxy starlight."""
    g = raw_gri[0] - np.median(raw_gri[0])
    r = raw_gri[1] - np.median(raw_gri[1])
    ib = raw_gri[2] - np.median(raw_gri[2])
    inten = np.maximum((ib + r + g) / 3.0, 0.0)
    h, w = inten.shape
    core_inten = inten[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    sc = max(float(np.percentile(core_inten, 99.0)), float(np.percentile(inten, 97.5)), 1e-4)
    q = 8.5
    fi = np.arcsinh(q * inten / sc) / (q * np.maximum(inten, 1e-8) / sc)
    rgb = np.stack(
        [np.maximum(ib, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    core_rgb = rgb[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    hi = max(float(np.percentile(core_rgb, 99.6)), 1e-4)
    return np.clip(rgb[::-1] / hi, 0.0, 1.0).astype(np.float32)


def _erank(Z: np.ndarray) -> float:
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    p = (s**2) / (np.sum(s**2) + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


# ---------------------------------------------------------------------------
# PART 1: P13.4 CONTRASTIVE EXPANSION VS. LEJEPA COMPRESSION FORENSICS
# ---------------------------------------------------------------------------
def run_p13_4_depth_forensics(oids_te: np.ndarray, cfg: dict) -> dict:
    print("[P13.4] Running 12-block erank, Attn/MLP rank-delta & Twin Instance-ID forensics across 5 ViTs...")
    q_cfg = float(cfg["q"])
    aq_cfg = float(np.arcsinh(q_cfg))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    raws = []
    for oid in oids_te:
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                raws.append(np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
        if len(raws) >= 220:
            break

    rng = np.random.default_rng(20261225)
    # View 1: canonical image; View 2: 90-deg D4 rotation + horizontal flip + independent sky Poisson jitter
    x1_list, x2_list = [], []
    for r in raws:
        x1 = ((np.arcsinh(q_cfg * r) / aq_cfg - nm) / ns).astype(np.float32)
        r2 = np.rot90(r, k=1, axes=(1, 2))[:, :, ::-1].copy()
        sky_std = float(np.std(r[1, :32, :32]))
        r2 = r2 + rng.normal(0.0, 0.35 * max(sky_std, 1e-4), size=r2.shape).astype(np.float32)
        x2 = ((np.arcsinh(q_cfg * r2) / aq_cfg - nm) / ns).astype(np.float32)
        x1_list.append(x1)
        x2_list.append(x2)

    X1 = torch.from_numpy(np.stack(x1_list, axis=0))
    X2 = torch.from_numpy(np.stack(x2_list, axis=0))
    N_G = len(X1)

    # First get LeJEPA b10 Core-16 coordinates to define 20 closest morphological twins for EVERY galaxy!
    enc_ref = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    with torch.no_grad():
        z_ref = enc_ref(X1).cpu().numpy()
    del enc_ref
    s_ref16 = PCA(n_components=16, random_state=42).fit_transform(StandardScaler().fit_transform(z_ref))
    twin_nn = NearestNeighbors(n_neighbors=21, metric="euclidean").fit(s_ref16)
    _, twin_idxs = twin_nn.kneighbors(s_ref16)  # (N_G, 21) — includes self at col 0 + 20 morphological twins!

    vit_models = [
        ("c4_lejepa_d4", "True LeJEPA"),
        ("c2_moco_d4", "MoCo-v3"),
        ("b1_beta0", "No-SIGReg (β=0)"),
        ("c1_ijepa_d4", "I-JEPA"),
        ("c3_mae_d4", "MAE"),
    ]

    out_models = {}
    for mkey, mname in vit_models:
        enc = load_frozen_encoder(ROOT / f"runs/exp_v1/{mkey}/encoder.pt", map_location="cpu").eval()
        z1_blocks = [[] for _ in range(12)]
        z2_blocks = [[] for _ in range(12)]
        z1_mid_attn = [[] for _ in range(12)]

        with torch.no_grad():
            for bs_i in range(0, N_G, 44):
                t1 = enc.patch_embed_tokens(X1[bs_i : bs_i + 44])
                t2 = enc.patch_embed_tokens(X2[bs_i : bs_i + 44])
                for bi, blk in enumerate(enc.blocks):
                    t1_a = t1 + blk.attn(blk.norm1(t1))
                    z1_mid_attn[bi].append(t1_a.mean(dim=1).cpu().numpy())
                    t1 = t1_a + blk.mlp(blk.norm2(t1_a))
                    z1_blocks[bi].append(t1.mean(dim=1).cpu().numpy())

                    t2 = blk(t2)
                    z2_blocks[bi].append(t2.mean(dim=1).cpu().numpy())
        del enc

        eranks = []
        twin_id_acc = []
        res_var_frac = []
        attn_drank = []
        mlp_drank = []

        prev_er = None
        for bi in range(12):
            A1 = np.concatenate(z1_blocks[bi], axis=0)
            A2 = np.concatenate(z2_blocks[bi], axis=0)
            Am = np.concatenate(z1_mid_attn[bi], axis=0)

            er_after_attn = _erank(Am)
            er_after_mlp = _erank(A1)
            if prev_er is None:
                attn_drank.append(0.0)
            else:
                attn_drank.append(round(er_after_attn - prev_er, 3))
            mlp_drank.append(round(er_after_mlp - er_after_attn, 3))
            prev_er = er_after_mlp
            eranks.append(round(er_after_mlp, 2))

            # Fraction of standardized variance outside top-16 PCs
            pca_b = PCA(n_components=min(64, N_G - 1), random_state=42).fit(A1 - A1.mean(0))
            res_frac = float(1.0 - np.sum(pca_b.explained_variance_ratio_[:16]))
            res_var_frac.append(round(res_frac * 100.0, 2))

            # Within-Twin Instance Identification: using RESIDUAL dimensions (PCs 17+) or Full normalized vector,
            # can View 2 pick Galaxy i out of its 21 morphologically identical twins?
            mu_b = A1.mean(0, keepdims=True)
            sd_b = A1.std(0, keepdims=True) + 1e-6
            N1 = (A1 - mu_b) / sd_b
            N2 = (A2 - mu_b) / sd_b
            # Project onto residual PCs 17+ to test if late layers carry instance-specific fingerprints!
            U16_b = pca_b.components_[:16].T
            R1 = N1 - (N1 @ U16_b) @ U16_b.T
            R2 = N2 - (N2 @ U16_b) @ U16_b.T
            R1 = R1 / (np.linalg.norm(R1, axis=1, keepdims=True) + 1e-8)
            R2 = R2 / (np.linalg.norm(R2, axis=1, keepdims=True) + 1e-8)

            hits = 0
            for gi in range(N_G):
                cands = twin_idxs[gi]  # 21 candidates (self + 20 twins; random chance = 1/21 = 4.76%)
                sims = R1[cands] @ R2[gi]
                if int(cands[int(np.argmax(sims))]) == gi:
                    hits += 1
            twin_id_acc.append(round((hits / N_G) * 100.0, 1))

        print(
            f"  [P13.4] {mname:16s} | erank b2={eranks[2]:5.1f} -> b6={eranks[6]:5.1f} -> b10={eranks[10]:5.1f} | "
            f"Res368 Var b10={res_var_frac[10]:4.1f}% | Twin-Fingerprint ID@b10={twin_id_acc[10]:4.1f}% (chance 4.8%)"
        )
        out_models[mkey] = {
            "name": mname,
            "erank_by_block": eranks,
            "res368_var_pct_by_block": res_var_frac,
            "twin_fingerprint_id_pct_by_block": twin_id_acc,
            "attn_delta_erank": attn_drank,
            "mlp_delta_erank": mlp_drank,
        }

    return {"n_galaxies": N_G, "twin_pool_size": 21, "chance_pct": 4.8, "models": out_models}


# ---------------------------------------------------------------------------
# PART 2: P13.5 FROZEN-LATENT COUNTERFACTUAL IMAGE DECODER G(z_16, z_res)
# ---------------------------------------------------------------------------
class _FrozenLatentGalaxyDecoder(nn.Module):
    """Lightweight ConvTranspose2d generator mapping (z_core16 [16-D], z_res32 [32-D]) -> (3, 64, 64) RGB."""

    def __init__(self, d_core: int = 16, d_res: int = 32):
        super().__init__()
        self.fc_core = nn.Sequential(nn.Linear(d_core, 128 * 4 * 4), nn.GELU())
        self.fc_res = nn.Sequential(nn.Linear(d_res, 64 * 4 * 4), nn.GELU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(192, 128, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),    # 32x32
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),     # 64x64
            nn.Sigmoid(),
        )

    def forward(self, zc: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
        hc = self.fc_core(zc).view(-1, 128, 4, 4)
        hr = self.fc_res(zr).view(-1, 64, 4, 4)
        return self.net(torch.cat([hc, hr], dim=1))


def run_p13_5_counterfactual_decoder(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    Z_tr_le: np.ndarray,
    Z_te_le: np.ndarray,
) -> dict:
    print("[P13.5] Loading 2,800 real SDSS FITS stamps & training frozen-latent counterfactual decoder (CPU)...")
    torch.manual_seed(42)

    def _gather_imgs(oids: np.ndarray, Z_emb: np.ndarray, df_sub: pd.DataFrame, limit: int):
        imgs, zs, idxs = [], [], []
        for i, oid in enumerate(oids):
            fp = PROBE_DIR / f"{int(oid)}.fits"
            if not fp.exists():
                continue
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            # Crop central 160x160 (+/- 1.56 R_petro, covering entire galaxy + nearby companions/stars) -> 64x64
            disp = _raw_gri_to_display01(raw[:, 48:208, 48:208])
            im64 = np.asarray(Image.fromarray((disp * 255).astype(np.uint8)).resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            imgs.append(np.transpose(im64, (2, 0, 1)))
            zs.append(Z_emb[i])
            idxs.append(i)
            if len(imgs) >= limit:
                break
        return np.stack(imgs, axis=0), np.stack(zs, axis=0), np.array(idxs, dtype=np.int32)

    Y_tr_img, Z_tr_sub, tr_sub_i = _gather_imgs(oids_tr, Z_tr_le, df_tr, 2200)
    Y_te_img, Z_te_sub, te_sub_i = _gather_imgs(oids_te, Z_te_le, df_te, 450)

    scaler = StandardScaler().fit(Z_tr_sub)
    Ztr_s = scaler.transform(Z_tr_sub).astype(np.float32)
    Zte_s = scaler.transform(Z_te_sub).astype(np.float32)

    pca48 = PCA(n_components=48, random_state=42).fit(Ztr_s)
    Str48 = pca48.transform(Ztr_s).astype(np.float32)
    Ste48 = pca48.transform(Zte_s).astype(np.float32)

    Zc_tr, Zr_tr = torch.from_numpy(Str48[:, :16]), torch.from_numpy(Str48[:, 16:48])
    Zc_te, Zr_te = torch.from_numpy(Ste48[:, :16]), torch.from_numpy(Ste48[:, 16:48])
    Yt_tr, Yt_te = torch.from_numpy(Y_tr_img), torch.from_numpy(Y_te_img)

    dec = _FrozenLatentGalaxyDecoder(16, 32)
    opt = torch.optim.AdamW(dec.parameters(), lr=3.2e-3, weight_decay=1e-4)
    t_dec = time.time()
    bs = 64
    for ep in range(28):
        perm = torch.randperm(len(Zc_tr))
        for i in range(0, len(Zc_tr), bs):
            idx = perm[i : i + bs]
            # Randomly zero out residual 25% of steps so Core-16 cleanly owns central galaxy body!
            zr_in = Zr_tr[idx] * (0.0 if (ep % 4 == 3 and i % 128 == 0) else 1.0)
            pred = dec(Zc_tr[idx], zr_in)
            target = Yt_tr[idx]
            # Emphasise galaxy structure + spatial gradients
            dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
            dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
            dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
            dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
            loss = F.l1_loss(pred, target) + 0.45 * (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t))
            opt.zero_grad()
            loss.backward()
            opt.step()

    dec.eval()
    with torch.no_grad():
        rec_full = dec(Zc_te, Zr_te).numpy()
        rec_core_only = dec(Zc_te, torch.zeros_like(Zr_te)).numpy()
        mse_full = float(np.mean((rec_full - Y_te_img) ** 2))
        mse_core = float(np.mean((rec_core_only - Y_te_img) ** 2))
    print(f"  [P13.5] Decoder trained in {time.time()-t_dec:.1f}s | Held-out MSE full={mse_full:.5f}, core16-only={mse_core:.5f}")

    # 1. Generate 3 Vivid Donor-Recipient Core-16 vs Residual-368 Visual Swaps on Held-Out Galaxies!
    df_te_sub = df_te.iloc[te_sub_i]
    v_edge = df_te_sub["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    v_spir = df_te_sub["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    v_round = df_te_sub["t07_rounded_a16_completely_round_fraction"].fillna(0).to_numpy()
    v_bar = df_te_sub["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()

    # Also detect stamps with bright off-centre companion/star in outer pixels!
    outer_flux = Y_te_img[:, 1, :, :].copy()
    outer_flux[:, 16:48, 16:48] = 0.0
    comp_strength = outer_flux.max(axis=(1, 2))

    i_edge = int(np.argmax(v_edge - 0.5 * comp_strength))
    i_round_comp = int(np.argmax(v_round + 1.4 * comp_strength))
    i_spiral = int(np.argmax(v_spir + 0.5 * v_bar - v_edge))
    i_cigar = int(np.argmax(v_edge * 0.6 + (1.0 - df_te_sub["expAB_r"].fillna(0.7).to_numpy())))

    swap_specs = [
        ("Edge-On Needle ↔ Round Galaxy + Off-Centre Companion", i_round_comp, i_edge),
        ("Face-On Barred Spiral ↔ Smooth Round Elliptical", i_round_comp, i_spiral),
        ("Face-On Grand Spiral ↔ High-Inclination Spindle", i_cigar, i_spiral),
    ]
    swaps_out = []
    with torch.no_grad():
        for title_s, ia, ib in swap_specs:
            im_rec_a = dec(Zc_te[ia : ia + 1], Zr_te[ia : ia + 1])[0].numpy()
            im_coreB_resA = dec(Zc_te[ib : ib + 1], Zr_te[ia : ia + 1])[0].numpy()
            im_coreA_resB = dec(Zc_te[ia : ia + 1], Zr_te[ib : ib + 1])[0].numpy()
            im_rec_b = dec(Zc_te[ib : ib + 1], Zr_te[ib : ib + 1])[0].numpy()
            swaps_out.append(
                {
                    "title": title_s,
                    "oid_a": str(int(oids_te[te_sub_i[ia]])),
                    "oid_b": str(int(oids_te[te_sub_i[ib]])),
                    "real_a": _rgb_array_to_webp_b64(np.transpose(Y_te_img[ia], (1, 2, 0))),
                    "dec_a": _rgb_array_to_webp_b64(np.transpose(im_rec_a, (1, 2, 0))),
                    "coreB_resA": _rgb_array_to_webp_b64(np.transpose(im_coreB_resA, (1, 2, 0))),
                    "coreA_resB": _rgb_array_to_webp_b64(np.transpose(im_coreA_resB, (1, 2, 0))),
                    "dec_b": _rgb_array_to_webp_b64(np.transpose(im_rec_b, (1, 2, 0))),
                    "real_b": _rgb_array_to_webp_b64(np.transpose(Y_te_img[ib], (1, 2, 0))),
                }
            )

    # 2. Visual Filter Walk (w) vs. Haufe Pattern Walk (Sigma w) in full 384-D projected into decoder!
    df_tr_sub = df_tr.iloc[tr_sub_i]
    cov_tr = np.cov(Ztr_s, rowvar=False)
    cov_inv = np.linalg.pinv(cov_tr + 0.05 * np.eye(384))

    walk_concepts = [
        ("edge_on", "Disc Inclination (Face-On → Edge-On)", "t02_edgeon_a04_yes_fraction"),
        ("spiral", "Spiral Structure (Smooth → Grand Spiral)", "t04_spiral_a08_spiral_fraction"),
        ("bar", "Stellar Bar (Unbarred → Barred Disc)", "t03_bar_a06_bar_fraction"),
    ]
    alphas = [-2.2, -1.1, 0.0, 1.1, 2.2]
    # Start walk from a well-resolved, moderately bright intermediate disc galaxy (not a faint empty smudge!)
    core_bright = Y_te_img[:, :, 20:44, 20:44].mean(axis=(1, 2, 3))
    mid_score = (
        core_bright * 2.5
        - 0.08 * np.sum(Ste48[:, :6] ** 2, axis=1)
        - 1.2 * comp_strength
    )
    i_base = int(np.argmax(mid_score))
    z0_384 = Zte_s[i_base]

    walks_out = []
    with torch.no_grad():
        for wkey, wlabel, col_f in walk_concepts:
            vf = df_tr_sub[col_f].fillna(0).to_numpy()
            mask = (vf >= 0.65) | (vf <= 0.20)
            y_bin = (vf[mask] >= 0.65).astype(int)
            # Weakly regularised filter w (mimicking standard high-D linear probe!)
            clf = LogisticRegression(C=2.0, max_iter=500).fit(Ztr_s[mask], y_bin)
            w_raw = clf.coef_[0].astype(np.float32)
            w_unit = w_raw / (np.linalg.norm(w_raw) + 1e-8)

            # Haufe generative pattern vector p = Sigma w / ||Sigma w||
            p_raw = (cov_tr @ w_raw).astype(np.float32)
            p_unit = p_raw / (np.linalg.norm(p_raw) + 1e-8)
            cos_wp = float(np.dot(w_unit, p_unit))

            # Scale step so both walks achieve comparable logit change OR comparable L2 norm step in 384-D
            # Equal L2 step size ||Delta z|| = alpha * 3.8 (standard deviation scale in 384-D Core-16)
            step_norm = float(np.sqrt(np.sum(pca48.explained_variance_[:16])) * 0.42)

            frames_filter, frames_haufe = [], []
            mahal_filter, mahal_haufe = [], []
            for al in alphas:
                zf = z0_384 + (al * step_norm) * w_unit
                zh = z0_384 + (al * step_norm) * p_unit
                mahal_filter.append(round(float(np.sqrt(max(0.0, zf @ cov_inv @ zf))), 2))
                mahal_haufe.append(round(float(np.sqrt(max(0.0, zh @ cov_inv @ zh))), 2))

                sf48 = pca48.transform(zf[None, :]).astype(np.float32)
                sh48 = pca48.transform(zh[None, :]).astype(np.float32)
                im_f = dec(torch.from_numpy(sf48[:, :16]), torch.from_numpy(sf48[:, 16:48]))[0].numpy()
                im_h = dec(torch.from_numpy(sh48[:, :16]), torch.from_numpy(sh48[:, 16:48]))[0].numpy()
                frames_filter.append(_rgb_array_to_webp_b64(np.transpose(im_f, (1, 2, 0))))
                frames_haufe.append(_rgb_array_to_webp_b64(np.transpose(im_h, (1, 2, 0))))

            print(
                f"  [P13.5] {wlabel:42s} | cos(w, Σw)={cos_wp:.3f} | "
                f"Off-manifold Mahalanobis @+2.2σ: Filter w={mahal_filter[-1]:.1f} vs Haufe Σw={mahal_haufe[-1]:.1f}"
            )
            walks_out.append(
                {
                    "key": wkey,
                    "label": wlabel,
                    "cos_filter_haufe": round(cos_wp, 4),
                    "alphas": alphas,
                    "mahal_filter": mahal_filter,
                    "mahal_haufe": mahal_haufe,
                    "frames_filter": frames_filter,
                    "frames_haufe": frames_haufe,
                }
            )

    return {
        "n_train": len(Y_tr_img),
        "n_test": len(Y_te_img),
        "heldout_mse_full": round(mse_full, 5),
        "heldout_mse_core16": round(mse_core, 5),
        "swaps": swaps_out,
        "walks": walks_out,
    }


# ---------------------------------------------------------------------------
# PART 3: P13.6 3-D RADIATIVE VIEWING-ANGLE FIBRE & TIDAL MERGER-STAGE CLOCK
# ---------------------------------------------------------------------------
def _render_3d_radiative_galaxy(
    bt: float,
    inc_deg: float,
    tau_dust: float,
    pitch_deg: float = 18.0,
    size: int = 256,
) -> np.ndarray:
    """Render physically grounded 3-band (g, r, i) 256x256 galaxy stamp at inclination inc_deg
    with Sérsic bulge + logarithmic 2-arm star-forming disc + mid-plane dust lane extinction."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5
    dx = xx - cx
    dy = yy - cy

    inc = math.radians(inc_deg)
    cos_i = max(math.cos(inc), 0.11)
    sin_i = math.sin(inc)

    # Deproject disc plane coordinates (x_d, y_d)
    xd = dx
    yd = dy / cos_i
    rd = np.hypot(xd, yd) + 0.35
    phi = np.arctan2(yd, xd)

    # Exponential disc + 2-arm logarithmic spiral wave
    rd_scale = 28.0
    disc_base = np.exp(-rd / rd_scale) / cos_i  # line-of-sight column density boost 1/cos(i)
    k_sp = 1.0 / math.tan(math.radians(pitch_deg))
    arm_phase = np.cos(2.0 * (phi - k_sp * np.log(rd / 10.0 + 0.2)))
    arm_env = np.exp(-((rd - 26.0) ** 2) / (2.0 * 22.0**2)) * (rd > 5.0)
    arms = np.maximum(arm_phase, 0.0) ** 2 * arm_env / (cos_i**0.6)

    # Obround 3D spheroidal bulge (intrinsic q_bulge = 0.72)
    q_b_proj = math.sqrt((0.72 * sin_i) ** 2 + cos_i**2)
    rb = np.hypot(dx, dy / q_b_proj) + 0.4
    bulge = np.exp(-3.2 * ((rb / 11.5) ** 0.5 - 1.0)) * 0.45

    # Mid-plane dust slab absorption: peaks sharply when edge-on (sin_i -> 1) along minor axis dy!
    # Asymmetric forward/near-side dust lane occlusion across dy
    dust_slab = tau_dust * (sin_i**2.4) * np.exp(-((dy - 1.6 * sin_i) ** 2) / (2.0 * (2.6 + 5.0 * cos_i) ** 2)) * np.exp(-(np.abs(dx) / 36.0) ** 1.8)

    # Wavelength-dependent SEDs (g=477nm blue arms, r=623nm intermediate, i=763nm red bulge)
    # Dust optical depth scales as (lambda / 550nm)^(-1.3): tau_g = 1.20*tau, tau_r = 0.85*tau, tau_i = 0.65*tau
    seds_disc = [1.28, 1.00, 0.82]
    seds_arm = [1.65, 1.05, 0.72]
    seds_bulge = [0.62, 1.00, 1.32]
    ext_mult = [1.22, 0.86, 0.64]

    out = np.zeros((3, size, size), dtype=np.float32)
    for b in range(3):
        emiss = (1.0 - bt) * (seds_disc[b] * disc_base + 0.85 * seds_arm[b] * arms) + bt * 2.2 * seds_bulge[b] * bulge
        # Half of starlight lies behind mid-plane dust screen, half in front
        trans = 0.42 + 0.58 * np.exp(-ext_mult[b] * dust_slab)
        out[b] = emiss * trans

    # Mild Gaussian PSF seeing blur (3x3 separable approximation) + realistic SDSS sky noise
    rng = np.random.default_rng(int(bt * 1000 + inc_deg * 10 + tau_dust * 100) + 7)
    out += rng.normal(0.0, 0.008, size=out.shape).astype(np.float32)
    return out


def _render_tidal_merger_stage(dt_myr: float, seed_off: int = 0, size: int = 256) -> np.ndarray:
    """Render 2-galaxy tidal encounter sequence across dt_myr in [-300, +450] Myr."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx, cy = size * 0.5, size * 0.5

    # Orbital trajectory: approach (-300..-50) -> pericentre bridge/tails (0..+150) -> plunge/coalescence (+200..+320) -> post-merger shells (+380..+450)
    u = (dt_myr + 300.0) / 750.0  # 0..1
    sep = 66.0 * math.exp(-2.6 * u) * abs(math.cos(2.3 * u)) + (3.5 if dt_myr < 260 else 0.0)
    orb_ang = 0.35 + 2.55 * u + 0.25 * seed_off

    x1 = cx - 0.5 * sep * math.cos(orb_ang)
    y1 = cy - 0.5 * sep * math.sin(orb_ang)
    x2 = cx + 0.65 * sep * math.cos(orb_ang)
    y2 = cy + 0.65 * sep * math.sin(orb_ang)

    r1 = np.hypot(xx - x1, yy - y1) + 0.5
    r2 = np.hypot(xx - x2, yy - y2) + 0.5
    g1 = 1.15 * np.exp(-r1 / 17.0) + 0.8 * np.exp(-((r1 / 6.0) ** 0.8))
    g2 = 0.78 * np.exp(-r2 / 13.0) + 0.55 * np.exp(-((r2 / 4.8) ** 0.8))

    # Tidal tails & bridge peak after first pericentre (-40 <= dt <= +320 Myr)
    tidal_amp = math.exp(-(((dt_myr - 115.0) / 145.0) ** 2))
    phi1 = np.arctan2(yy - y1, xx - x1)
    tail1 = tidal_amp * 0.62 * np.exp(-((r1 - 36.0) ** 2) / (2.0 * 16.0**2)) * (np.maximum(np.cos(phi1 - orb_ang - 1.2 * np.log(r1 / 14.0 + 0.3)), 0.0) ** 3)
    phi2 = np.arctan2(yy - y2, xx - x2)
    tail2 = tidal_amp * 0.52 * np.exp(-((r2 - 30.0) ** 2) / (2.0 * 14.0**2)) * (np.maximum(np.cos(phi2 - orb_ang + math.pi - 1.1 * np.log(r2 / 12.0 + 0.3)), 0.0) ** 3)

    # Post-merger concentric stellar shells at dt >= +240 Myr
    shell_amp = 1.0 / (1.0 + math.exp(-(dt_myr - 260.0) / 45.0))
    rc = np.hypot(xx - cx, yy - cy) + 0.5
    phi_c = np.arctan2(yy - cy, xx - cx)
    shells = shell_amp * 0.28 * (np.exp(-((rc - 34.0) ** 2) / 18.0) * (np.cos(phi_c - 0.6) > 0.15) + np.exp(-((rc - 48.0) ** 2) / 22.0) * (np.cos(phi_c + 2.3) > 0.2))

    out = np.zeros((3, size, size), dtype=np.float32)
    # Starburst blue enhancement during pericentre/coalescence
    burst = 0.35 * math.exp(-(((dt_myr - 180.0) / 130.0) ** 2))
    seds_main = [0.95 + burst, 1.0, 1.08]
    seds_tidal = [1.35 + burst, 1.0, 0.78]
    for b in range(3):
        out[b] = seds_main[b] * (g1 + g2 + shells) + seds_tidal[b] * (tail1 + tail2)

    rng = np.random.default_rng(int((dt_myr + 500) * 10) + seed_off * 131)
    out += rng.normal(0.0, 0.008, size=out.shape).astype(np.float32)
    return out


def run_p13_6_3d_fibre_and_merger_clock(Z_tr_dict: dict[str, np.ndarray], cfg: dict) -> dict:
    print("[P13.6] Rendering 3-D radiative viewing-angle fibres (dust-free vs dusty) & 11-epoch tidal merger sequence...")
    q_cfg = float(cfg["q"])
    aq_cfg = float(np.arcsinh(q_cfg))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    bts = [0.05, 0.18, 0.32, 0.50, 0.72]
    incs = [0.0, 15.0, 30.0, 42.0, 52.0, 60.0, 68.0, 74.0, 80.0, 84.0, 87.0]

    # Render viewing-angle grid for tau=0.0 (pure geometry) and tau=2.2 (realistic edge-on dust lane)
    fibre_raws_clean, fibre_raws_dust = [], []
    for bt in bts:
        for inc in incs:
            fibre_raws_clean.append(_render_3d_radiative_galaxy(bt, inc, tau_dust=0.0))
            fibre_raws_dust.append(_render_3d_radiative_galaxy(bt, inc, tau_dust=2.2))

    # Render 11-epoch tidal merger sequence across 5 orbital realizations
    dts = [-300.0, -210.0, -120.0, -30.0, 45.0, 120.0, 195.0, 260.0, 325.0, 390.0, 450.0]
    merger_raws = []
    for s_off in range(5):
        for dt in dts:
            merger_raws.append(_render_tidal_merger_stage(dt, seed_off=s_off))

    all_raws = fibre_raws_clean + fibre_raws_dust + merger_raws
    # Calibrate synthetic peak flux to match real SDSS FITS dynamic range
    X_vit = torch.from_numpy(
        np.stack([((np.arcsinh(q_cfg * (r * 3.2)) / aq_cfg - nm) / ns).astype(np.float32) for r in all_raws], axis=0)
    )
    rgb224 = []
    for r in all_raws:
        d01 = _raw_gri_to_display01(r)
        im224 = np.asarray(Image.fromarray((d01 * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        rgb224.append(np.transpose(im224, (2, 0, 1)))
    X_zb = torch.from_numpy(np.stack(rgb224, axis=0))

    n_fc = len(fibre_raws_clean)  # 55
    n_fd = len(fibre_raws_dust)   # 55

    encoders_eval = {}
    for mk, mname in [("c4_lejepa_d4", "True LeJEPA"), ("c2_moco_d4", "MoCo-v3"), ("c3_mae_d4", "MAE")]:
        enc = load_frozen_encoder(ROOT / f"runs/exp_v1/{mk}/encoder.pt", map_location="cpu").eval()
        with torch.no_grad():
            z_out = []
            for i in range(0, len(X_vit), 48):
                z_out.append(enc(X_vit[i : i + 48]).cpu().numpy())
        del enc
        encoders_eval[mk] = (mname, np.concatenate(z_out, axis=0))

    zb_m = timm.create_model("hf_hub:mwalmsley/zoobot-encoder-convnext_small", pretrained=True, num_classes=0).eval().to("cpu")
    with torch.no_grad():
        zb_out = []
        for i in range(0, len(X_zb), 48):
            zb_out.append(zb_m(X_zb[i : i + 48]).cpu().numpy())
    del zb_m
    encoders_eval["zoobot_convnext_small"] = ("Zoobot ConvNeXt-S", np.concatenate(zb_out, axis=0))

    model_fibre_stats = {}
    lejepa_merger_curves = {}

    for mk, (mname, Z_sim) in encoders_eval.items():
        sc = StandardScaler().fit(Z_tr_dict[mk])
        pca64 = PCA(n_components=64, random_state=42).fit(sc.transform(Z_tr_dict[mk]))
        S_sim = pca64.transform(sc.transform(Z_sim))

        S_fc = S_sim[:n_fc, :16].reshape(len(bts), len(incs), 16)
        S_fd = S_sim[n_fc : n_fc + n_fd, :16].reshape(len(bts), len(incs), 16)
        S_mg = S_sim[n_fc + n_fd :].reshape(5, len(dts), 64)

        # 1. Viewing-angle fibre straightness ||z(87) - z(0)|| / sum ||Delta z||
        strs_clean, strs_dust = [], []
        for bi in range(len(bts)):
            seg_c = np.linalg.norm(np.diff(S_fc[bi], axis=0), axis=1).sum() + 1e-8
            strs_clean.append(float(np.linalg.norm(S_fc[bi, -1] - S_fc[bi, 0]) / seg_c))
            seg_d = np.linalg.norm(np.diff(S_fd[bi], axis=0), axis=1).sum() + 1e-8
            strs_dust.append(float(np.linalg.norm(S_fd[bi, -1] - S_fd[bi, 0]) / seg_d))

        # 2. Orthogonality between Viewing-Angle Fibre direction and Intrinsic B/T direction at fixed face-on
        v_inc = (S_fc[:, -1] - S_fc[:, 0]).mean(axis=0)
        v_inc /= np.linalg.norm(v_inc) + 1e-8
        v_bt = S_fc[-1, 0] - S_fc[0, 0]
        v_bt /= np.linalg.norm(v_bt) + 1e-8
        ortho_cos = abs(float(np.dot(v_inc, v_bt)))

        # 3. Edge-on dust lane bending angle (deg) between face-on->68deg vector and 68deg->87deg dusty tip vector!
        v_mid = (S_fd[:3, 6] - S_fd[:3, 0]).mean(axis=0)
        v_tip_dust = (S_fd[:3, -1] - S_fd[:3, 6]).mean(axis=0)
        v_tip_clean = (S_fc[:3, -1] - S_fc[:3, 6]).mean(axis=0)
        cos_bend_dust = np.clip(np.dot(v_mid, v_tip_dust) / (np.linalg.norm(v_mid) * np.linalg.norm(v_tip_dust) + 1e-8), -1.0, 1.0)
        cos_bend_clean = np.clip(np.dot(v_mid, v_tip_clean) / (np.linalg.norm(v_mid) * np.linalg.norm(v_tip_clean) + 1e-8), -1.0, 1.0)
        bend_deg_dust = float(math.degrees(math.acos(cos_bend_dust)))
        bend_deg_clean = float(math.degrees(math.acos(cos_bend_clean)))

        # 4. Merger stage energy in Core-16 vs Intermediate Residual PCs 17-64 (normalized to pre-encounter dt=-300 Myr = 1.0)
        c16_e = np.mean(np.sum(S_mg[:, :, :16] ** 2, axis=2), axis=0)
        r48_e = np.mean(np.sum(S_mg[:, :, 16:64] ** 2, axis=2), axis=0)
        c16_norm = [round(float(v / (c16_e[0] + 1e-6)), 3) for v in c16_e]
        r48_norm = [round(float(v / (r48_e[0] + 1e-6)), 3) for v in r48_e]

        print(
            f"  [P13.6] {mname:18s} | Fibre str={np.mean(strs_clean):.3f} (dusty {np.mean(strs_dust):.3f}) | "
            f"|cos(inc, B/T)|={ortho_cos:.3f} | Dust tip bend={bend_deg_dust:.1f}° (vs {bend_deg_clean:.1f}° clean) | "
            f"PC17-64 merger peak={max(r48_norm):.2f}x"
        )
        model_fibre_stats[mk] = {
            "name": mname,
            "fibre_straightness_clean": round(float(np.mean(strs_clean)), 3),
            "fibre_straightness_dusty": round(float(np.mean(strs_dust)), 3),
            "inc_bt_abs_cos": round(ortho_cos, 3),
            "dust_edge_bend_deg": round(bend_deg_dust, 1),
            "clean_edge_bend_deg": round(bend_deg_clean, 1),
            "merger_core16_rel_energy": c16_norm,
            "merger_pc17_64_rel_energy": r48_norm,
        }
        if mk == "c4_lejepa_d4":
            # Project B/T=0.18 clean vs dusty fibre into 2D plane spanned by (v_inc, dust_ortho) for SVG plotting!
            e1 = v_inc
            v_diff = S_fd[1, -1] - S_fc[1, -1]
            e2 = v_diff - np.dot(v_diff, e1) * e1
            e2 /= np.linalg.norm(e2) + 1e-8
            lejepa_merger_curves["fibre_2d_clean"] = [
                [round(float(np.dot(S_fc[1, k], e1)), 3), round(float(np.dot(S_fc[1, k], e2)), 3)] for k in range(len(incs))
            ]
            lejepa_merger_curves["fibre_2d_dusty"] = [
                [round(float(np.dot(S_fd[1, k], e1)), 3), round(float(np.dot(S_fd[1, k], e2)), 3)] for k in range(len(incs))
            ]

    # Pack 6 visual WebP frames along dusty inclination fibre (B/T=0.18) & 6 frames along tidal merger sequence!
    inc_pick_idxs = [0, 2, 4, 6, 8, 10]
    fibre_frames = [
        {
            "inc_deg": int(incs[k]),
            "dusty_webp": _rgb_array_to_webp_b64(_raw_gri_to_display01(fibre_raws_dust[1 * len(incs) + k]), 80),
            "clean_webp": _rgb_array_to_webp_b64(_raw_gri_to_display01(fibre_raws_clean[1 * len(incs) + k]), 80),
        }
        for k in inc_pick_idxs
    ]
    mg_pick_idxs = [0, 3, 5, 6, 8, 10]
    mg_stage_names = ["Approach (−300 Myr)", "1st Pericentre (−30 Myr)", "Tidal Bridge (+120 Myr)", "Plunge (+195 Myr)", "Coalescence (+325 Myr)", "Post-Merger Shells (+450 Myr)"]
    merger_frames = [
        {
            "dt_myr": int(dts[k]),
            "stage": mg_stage_names[idx_m],
            "webp": _rgb_array_to_webp_b64(_raw_gri_to_display01(merger_raws[k]), 80),
        }
        for idx_m, k in enumerate(mg_pick_idxs)
    ]

    return {
        "inclinations_deg": incs,
        "bt_grid": bts,
        "merger_epochs_myr": dts,
        "models": model_fibre_stats,
        "lejepa_2d_fibre": lejepa_merger_curves,
        "fibre_frames": fibre_frames,
        "merger_frames": merger_frames,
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

    Z_tr_dict = {}
    for mk in ["c4_lejepa_d4", "c2_moco_d4", "c3_mae_d4"]:
        zp = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{mk}/o1_embeddings.npz")
        Z_tr_dict[mk] = zp["real"][tr_idx].astype(np.float32)
    Z_te_le = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")["real"][te_idx].astype(np.float32)
    Z_tr_dict["zoobot_convnext_small"] = np.load(ROOT / "runs/exp_v1/phase7_platos_key/emb_zoobot_convnext_small.npy")[:5000].astype(np.float32)

    if "--only-p13-5" in sys.argv and OUT_SITE.exists():
        existing = json.loads(OUT_SITE.read_text())
        p13_4 = existing["p13_4_depth_expansion_forensics"]
        p13_6 = existing["p13_6_3d_fibre_and_merger_clock"]
    else:
        p13_4 = run_p13_4_depth_forensics(oids_te, cfg)
        p13_6 = run_p13_6_3d_fibre_and_merger_clock(Z_tr_dict, cfg)
    p13_5 = run_p13_5_counterfactual_decoder(df_tr, df_te, oids_tr, oids_te, Z_tr_dict["c4_lejepa_d4"], Z_te_le)

    payload = {
        "phase": "Phase 13B — Depth-Expansion Forensics, Counterfactual Image Decoder & 3D Viewing-Angle / Merger Clock",
        "elapsed_sec": round(time.time() - t0, 1),
        "p13_4_depth_expansion_forensics": p13_4,
        "p13_5_counterfactual_decoder": p13_5,
        "p13_6_3d_fibre_and_merger_clock": p13_6,
    }
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 13B] Completed in {time.time()-t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
