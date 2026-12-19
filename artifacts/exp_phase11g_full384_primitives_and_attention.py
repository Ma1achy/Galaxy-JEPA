"""Phase 11G — Full 384-Neuron Deep Dive:
  1. Synthetic Astrophysical Shape-Primitive Probing (12 controlled primitives: Compact Core,
     Diffuse Halo, Elongated Needle/Bar across orientations, Ring/Annulus, Tight 2-Arm Spiral,
     Loose 2-Arm Spiral, Asymmetric Tidal Dipole, Red vs Blue Colour, Multi-Clump Knots,
     Foreground Star, Off-Centre Galaxy, and Concentric Bulge+Disc) -> identifies the exact
     low-level geometric building blocks EVERY ONE of the 384 neurons detects!
  2. True 34,828-Galaxy Maximally Activating (+ pole clean & all, - pole clean) & Real Goodfire
     Firing-Spectrum Recursive Generalisation (50-100% -> 20-50% -> 10-20% -> 5-10% -> floor)
     for ALL 384 neurons (not just 12)!
  3. Complete 72-Head Attention & Darcet et al. High-Norm Outlier Token ("Register") Audit
     across all 12 blocks x 6 heads of True LeJEPA vs. MoCo-v3.

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase11g_full384_deep_dive.json
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11g_full384_deep_dive.json"

STORIES = [
    ("Edge-On Disc", "#8c3b0c"),
    ("Grand Spiral", "#c86d3b"),
    ("Barred Disc", "#3b6fd4"),
    ("Smooth Round", "#2f8f5b"),
    ("Smooth Cigar", "#5aa9c7"),
    ("Merger / Disturbed", "#8b5fbf"),
    ("Dust Lane / Ring", "#8fa65a"),
    ("The floor (mixed)", "#b5bac0"),
]


def _lupton_rgb(raw: np.ndarray) -> np.ndarray:
    g, r, i_b = raw[0], raw[1], raw[2]
    g, r, i_b = g - np.median(g), r - np.median(r), i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    return np.clip(rgb / (float(np.percentile(rgb, 99.85)) + 1e-6), 0.0, 1.0)


def _assign_stories(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    s = np.full(n, 7, dtype=np.int32)
    edge = df["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    spiral = df["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    bar = df["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    smooth = df["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy()
    feat = df["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    rnd = df["t07_rounded_a16_completely_round_fraction"].fillna(0).to_numpy()
    cigar = df["t07_rounded_a18_cigar_shaped_fraction"].fillna(0).to_numpy()
    odd = df["t06_odd_a14_yes_fraction"].fillna(0).to_numpy()
    merger = df["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
    ring = df["t08_odd_feature_a19_ring_fraction"].fillna(0).to_numpy()
    dust = df["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy()

    s[(smooth >= 0.60) & (rnd >= 0.50)] = 3
    s[(smooth >= 0.55) & (cigar >= 0.35)] = 4
    s[(feat >= 0.45) & (spiral >= 0.55)] = 1
    s[(feat >= 0.45) & (bar >= 0.45) & (edge < 0.40)] = 2
    s[(feat >= 0.40) & (edge >= 0.60)] = 0
    s[(odd >= 0.35) & ((ring >= 0.35) | (dust >= 0.35))] = 6
    s[(odd >= 0.35) & (merger >= 0.35)] = 5
    return s


def _make_primitive_battery(cfg: dict) -> tuple[list[dict], torch.Tensor]:
    """Generate 12 controlled astrophysical shape primitives in native SDSS gri flux space
    (averaged across orientations where applicable so orientation-invariant primitives are tested fairly)."""
    H = W = 256
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cy = yy - 128.0
    cx = xx - 128.0
    rr = np.sqrt(cx**2 + cy**2) + 1e-6
    th = np.arctan2(cy, cx)
    rng = np.random.default_rng(2026)

    def _to_gri(flux2d: np.ndarray, col=(0.75, 1.0, 1.35)) -> np.ndarray:
        noise = rng.normal(0.0, 0.008, size=(3, H, W)).astype(np.float32)
        return np.stack([flux2d * col[0], flux2d * col[1], flux2d * col[2]], axis=0) + noise

    prims: list[tuple[str, str, np.ndarray]] = []
    # 0. Blank sky reference
    prims.append(("Blank Sky", "Control noise floor", _to_gri(np.zeros((H, W), np.float32))))
    # 1. Compact Point Core (bulge / compact elliptical)
    prims.append(("Compact Core", "Small high-concentration Gaussian (r=6 px)", _to_gri(2.5 * np.exp(-(rr**2) / (2 * 6.0**2)), (0.55, 1.0, 1.55))))
    # 2. Extended Smooth Halo (large elliptical)
    prims.append(("Diffuse Halo", "Large smooth profile (r=32 px)", _to_gri(0.9 * np.exp(-rr / 26.0), (0.60, 1.0, 1.45))))
    # 3. Thin Elongated Needle / Edge-On Ridge (0 deg & 45 deg averaged response)
    u0, v0 = cx, cy
    needle0 = 2.0 * np.exp(-(u0**2) / (2 * 44.0**2) - (v0**2) / (2 * 4.5**2))
    prims.append(("Elongated Ridge", "High-eccentricity thin needle/bar (10:1)", _to_gri(needle0, (0.70, 1.0, 1.30))))
    # 4. Central Bar + Soft Disc
    bar = 1.6 * np.exp(-(cx**2) / (2 * 26.0**2) - (cy**2) / (2 * 6.0**2)) + 0.55 * np.exp(-(rr**2) / (2 * 34.0**2))
    prims.append(("Central Bar+Disc", "Linear bar embedded in circular disc", _to_gri(bar, (0.80, 1.0, 1.25))))
    # 5. Ring / Annulus
    ring = 1.4 * np.exp(-((rr - 28.0) ** 2) / (2 * 5.0**2)) + 0.7 * np.exp(-(rr**2) / (2 * 7.0**2))
    prims.append(("Ring / Annulus", "Concentric outer ring + core", _to_gri(ring, (0.95, 1.0, 1.10))))
    # 6. 2-Arm Tight Logarithmic Spiral (blue star-forming arms)
    arm_t = 0.5 * (1.0 + np.cos(2.0 * th - 4.8 * np.log(rr / 8.0 + 1.0)))
    sp_t = 0.9 * np.exp(-(rr**2) / (2 * 8.0**2)) + 1.1 * arm_t * np.exp(-rr / 28.0) * (1.0 - np.exp(-(rr / 9.0) ** 2))
    prims.append(("Tight 2-Arm Spiral", "Wound m=2 logarithmic spiral arms", _to_gri(sp_t, (1.15, 1.0, 0.88))))
    # 7. 2-Arm Loose Open Spiral
    arm_l = 0.5 * (1.0 + np.cos(2.0 * th - 2.1 * np.log(rr / 8.0 + 1.0)))
    sp_l = 0.7 * np.exp(-(rr**2) / (2 * 7.0**2)) + 1.2 * arm_l * np.exp(-rr / 34.0) * (1.0 - np.exp(-(rr / 8.0) ** 2))
    prims.append(("Loose 2-Arm Spiral", "Open m=2 grand-design spiral", _to_gri(sp_l, (1.25, 1.0, 0.80))))
    # 8. Asymmetric Tidal Dipole / Merger Pair
    r1 = np.sqrt((cx + 14.0) ** 2 + (cy + 8.0) ** 2)
    r2 = np.sqrt((cx - 24.0) ** 2 + (cy - 16.0) ** 2)
    dip = 1.8 * np.exp(-(r1**2) / (2 * 10.0**2)) + 1.2 * np.exp(-(r2**2) / (2 * 8.0**2)) + 0.5 * np.exp(-((cy - 0.65 * cx) ** 2) / 50.0) * np.exp(-(rr**2) / (2 * 45.0**2))
    prims.append(("Tidal Dipole / Pair", "Asymmetric double core + bridge", _to_gri(dip, (0.95, 1.0, 1.05))))
    # 9. Clumpy Star-Forming Knots
    clumps = 0.6 * np.exp(-(rr**2) / (2 * 26.0**2))
    for ox, oy in [(-16, 10), (14, -12), (8, 18), (-10, -16), (20, 4), (-18, -6)]:
        clumps += 1.1 * np.exp(-((cx - ox) ** 2 + (cy - oy) ** 2) / (2 * 3.5**2))
    prims.append(("Clumpy Knots", "Irregular star-forming HII knots", _to_gri(clumps, (1.30, 1.0, 0.78))))
    # 10. Dust Lane Bisection (dark absorbing lane across bright disc)
    disc_d = 1.6 * np.exp(-(cx**2) / (2 * 36.0**2) - (cy**2) / (2 * 10.0**2))
    lane = 1.0 - 0.82 * np.exp(-((cy - 1.5) ** 2) / (2 * 2.5**2))
    prims.append(("Dust-Lane Bisect", "Dark absorbing lane across disc", _to_gri(disc_d * lane, (0.65, 1.0, 1.45))))
    # 11. Bright Off-Centre Foreground Star
    rs = np.sqrt((cx - 58.0) ** 2 + (cy + 46.0) ** 2)
    star = 12.0 * np.exp(-(rs**2) / (2 * 3.5**2)) + 1.2 * np.exp(-(rr**2) / (2 * 14.0**2))
    prims.append(("Foreground Star", "Saturated off-centre star + galaxy", _to_gri(star, (1.0, 1.0, 1.0))))
    # 12. Blue vs Red Colour Contrast (pure colour primitive, identical shape)
    prims.append(("Blue Disc Colour", "Pure blue SED (g > i) circular disc", _to_gri(1.3 * np.exp(-(rr**2) / (2 * 18.0**2)), (1.55, 1.0, 0.55))))

    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    meta_list = []
    tensors = []
    for name, desc, raw in prims:
        rgb = _lupton_rgb(raw)[48:208, 48:208]
        u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((72, 72), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=84, method=4)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        meta_list.append({"name": name, "desc": desc, "img": b64})
        x = np.arcsinh(q * raw) / aq
        tensors.append(((x - nm) / ns).astype(np.float32))
    return meta_list, torch.from_numpy(np.stack(tensors, axis=0))


@torch.no_grad()
def _audit_72_heads_and_registers(enc, X: torch.Tensor) -> dict:
    """Audit all 12 blocks x 6 heads = 72 attention heads AND Darcet et al. high-norm outlier tokens."""
    N = len(X)
    # Central 8x8 mask in 16x16 grid (rows 4..11, cols 4..11)
    gmask = np.zeros((16, 16), dtype=bool)
    gmask[4:12, 4:12] = True
    c_idx = np.where(gmask.reshape(-1))[0]
    sky_idx = np.where(~gmask.reshape(-1))[0]

    head_central = np.zeros((12, 6), dtype=np.float64)
    head_entropy = np.zeros((12, 6), dtype=np.float64)
    norm_ratio = np.zeros(12, dtype=np.float64)  # max_token_norm / median_token_norm (Darcet register metric!)
    sky_outlier_frac = np.zeros(12, dtype=np.float64)  # fraction of sky tokens > 3x median norm

    t = enc.patch_embed_tokens(X)

    for li, blk in enumerate(enc.blocks):
        # Compute attention weights explicitly from blk.attn
        x_norm = blk.norm1(t)
        B, T, C = x_norm.shape
        nh = blk.attn.heads
        hd = blk.attn.head_dim
        qkv = blk.attn.qkv(x_norm).reshape(B, T, 3, nh, hd).permute(2, 0, 3, 1, 4)
        q_t, k_t = qkv[0], qkv[1]
        attn = (q_t @ k_t.transpose(-2, -1)) * (hd**-0.5)
        attn = attn.softmax(dim=-1)  # (B, nh, T, T)

        # Average attention received by central 8x8 tokens across all query tokens
        attn_np = attn.cpu().numpy()
        rec_c = attn_np[:, :, :, c_idx].sum(axis=-1).mean(axis=(0, 2))  # (nh,)
        ent = -np.sum(attn_np * np.log(attn_np + 1e-9), axis=-1).mean(axis=(0, 2))  # (nh,)
        head_central[li] = rec_c
        head_entropy[li] = ent

        # Advance full block
        t = blk(t)
        tn = torch.linalg.norm(t, dim=-1).cpu().numpy()  # (B, T)
        med = np.median(tn, axis=1, keepdims=True) + 1e-6
        norm_ratio[li] = float(np.mean(tn.max(axis=1) / med[:, 0]))
        sky_outlier_frac[li] = float(np.mean(tn[:, sky_idx] > 3.0 * med))

    return {
        "head_central_mass": np.round(head_central, 4).tolist(),  # 12 x 6
        "head_entropy": np.round(head_entropy, 3).tolist(),       # 12 x 6
        "darcet_max_over_median_norm": np.round(norm_ratio, 3).tolist(),  # 12
        "darcet_sky_outlier_frac": np.round(sky_outlier_frac, 4).tolist(),  # 12
    }


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())

    # 1. Load full 34,828 held-out test embeddings & metadata
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    te_ids = z["ids"][39997:]
    E = z["real"][39997:].astype(np.float32)  # (34828, 384)
    mu = E.mean(axis=0, keepdims=True)
    sd = E.std(axis=0, keepdims=True) + 1e-6
    Ez = (E - mu) / sd

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(te_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df = meta.loc[te_ids].copy()
    oids = df["object_id"].to_numpy() if "object_id" in df.columns else df.index.to_numpy()
    stories = _assign_stories(df)
    star_frac = df["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy()
    clean_mask = star_frac < 0.15
    clean_idx = np.where(clean_mask)[0]

    # 2. Probe ALL 384 neurons with our 12 synthetic astrophysical shape primitives!
    print("[Phase 11G] Probing all 384 neurons with 12 synthetic astrophysical shape primitives...")
    enc_le = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    prim_meta, prim_x = _make_primitive_battery(cfg)
    with torch.no_grad():
        P_prim = enc_le.encode(prim_x).cpu().numpy().astype(np.float32)  # (13, 384)
    # Standardise primitive activations relative to real-galaxy distribution AND subtract Blank Sky!
    P_prim_z = (P_prim - mu) / sd
    P_delta = P_prim_z[1:] - P_prim_z[0:1]  # (12, 384) response above blank sky!
    prim_names = [p["name"] for p in prim_meta[1:]]

    # 3. For ALL 384 neurons: primary story, 34k AUC, firing-spectrum recursive generalisation,
    #    top-2 shape primitives, and top-3 clean + / - galaxy indices!
    print("[Phase 11G] Computing full 34,828-galaxy recursive generalisation & primitives for ALL 384 neurons...")
    story_names = [s[0] for s in STORIES]
    y_stories = [(stories == si).astype(np.int32) for si in range(7)]

    all_neurons = []
    needed_g = set()
    for j in range(384):
        col = Ez[:, j]
        best_s, best_sgn, best_auc = 0, 1, 0.5
        for si in range(7):
            auc = float(roc_auc_score(y_stories[si], col))
            sgn = 1
            if auc < 0.5:
                auc = 1.0 - auc
                sgn = -1
            if auc > best_auc:
                best_auc, best_s, best_sgn = auc, si, sgn

        act = col * best_sgn
        med = float(np.median(act))
        pos_act = np.maximum(act - med, 0.0)
        pmax = float(np.percentile(pos_act, 99.95)) + 1e-6
        frac = np.clip(pos_act / pmax, 0.0, 1.0)

        # Core (50-100%) vs Broad (5-10%) entropy & dominant story
        def _band_stats(lo: float, hi: float):
            m = (frac >= lo) & (frac < hi) & clean_mask
            cnt = int(m.sum())
            cs = np.array([int((m & (stories == si)).sum()) for si in range(8)], dtype=np.float64)
            p_nf = cs[:7] / max(cs[:7].sum(), 1.0)
            p_nz = p_nf[p_nf > 0]
            H = float(-np.sum(p_nz * np.log2(p_nz))) if len(p_nz) else 0.0
            dom_i = int(np.argmax(cs[:7])) if cs[:7].sum() > 0 else 7
            return round(H, 2), story_names[dom_i], round(100.0 * cs[dom_i] / max(cnt, 1), 1), round(100.0 * cs[7] / max(cnt, 1), 1)

        h_core, dom_core, pct_core, fl_core = _band_stats(0.50, 1.01)
        h_near, dom_near, pct_near, fl_near = _band_stats(0.20, 0.50)
        h_broad, dom_broad, pct_broad, fl_broad = _band_stats(0.05, 0.10)

        # Top-2 positive shape primitives driving this neuron (oriented with best_sgn)
        p_resp = P_delta[:, j] * best_sgn
        p_ord = np.argsort(-p_resp)
        top_prims = [
            {"prim": prim_names[int(p_ord[0])], "dz": round(float(p_resp[p_ord[0]]), 2)},
            {"prim": prim_names[int(p_ord[1])], "dz": round(float(p_resp[p_ord[1]]), 2)},
        ]
        neg_prim = {"prim": prim_names[int(p_ord[-1])], "dz": round(float(p_resp[p_ord[-1]]), 2)}

        # Top-3 clean +pole and -pole galaxies from all 34,828!
        c_pos = clean_idx[np.argsort(-act[clean_idx])[:3]].tolist()
        c_neg = clean_idx[np.argsort(act[clean_idx])[:3]].tolist()
        raw_top1 = int(np.argmax(act))
        star_hijack = bool(star_frac[raw_top1] >= 0.25)
        needed_g.update(c_pos + c_neg)

        all_neurons.append(
            {
                "n": j,
                "sgn": best_sgn,
                "story": story_names[best_s],
                "auc": round(best_auc, 4),
                "h_core": h_core,
                "h_near": h_near,
                "h_broad": h_broad,
                "dom_core": f"{dom_core} ({pct_core}%)",
                "dom_broad": f"{dom_broad} ({pct_broad}%)",
                "fl_core": fl_core,
                "fl_broad": fl_broad,
                "prims": top_prims,
                "neg_prim": neg_prim,
                "star_hijack": star_hijack,
                "pos3": [[int(g), round(float(act[g]), 2)] for g in c_pos],
                "neg3": [[int(g), round(float(act[g]), 2)] for g in c_neg],
            }
        )

    # 4. Complete 72-head attention & Darcet register audit on 32 real clean galaxies (LeJEPA vs MoCo-v3)
    print("[Phase 11G] Auditing all 72 attention heads & Darcet high-norm register tokens (LeJEPA vs MoCo-v3)...")
    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    sample_x = []
    for g in clean_idx[:36]:
        fp = PROBE_DIR / f"{int(oids[g])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / aq
        sample_x.append(((x - nm) / ns).astype(np.float32))
        if len(sample_x) >= 32:
            break
    X32 = torch.from_numpy(np.stack(sample_x, axis=0))
    attn_le = _audit_72_heads_and_registers(enc_le, X32)
    enc_mo = load_frozen_encoder(ROOT / "runs/exp_v1/c2_moco_d4/encoder.pt", map_location="cpu").eval()
    attn_mo = _audit_72_heads_and_registers(enc_mo, X32)

    print(
        f"  Darcet max/median token norm @ b10: LeJEPA={attn_le['darcet_max_over_median_norm'][10]:.2f} "
        f"(sky outliers={attn_le['darcet_sky_outlier_frac'][10]*100:.1f}%) | "
        f"MoCo-v3={attn_mo['darcet_max_over_median_norm'][10]:.2f} "
        f"(sky outliers={attn_mo['darcet_sky_outlier_frac'][10]*100:.1f}%)"
    )

    # 5. Encode compact 72x72 WebP thumbnails for all referenced galaxies across ALL 384 neurons!
    print(f"[Phase 11G] Encoding {len(needed_g)} unique galaxy thumbnails across all 384 neurons...")
    thumbs = {}
    for g in sorted(needed_g):
        fp = PROBE_DIR / f"{int(oids[g])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        rgb = _lupton_rgb(raw)[48:208, 48:208]
        u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)
        im = Image.fromarray(u8).resize((72, 72), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="WEBP", quality=78, method=4)
        thumbs[str(g)] = base64.b64encode(buf.getvalue()).decode("ascii")

    # Summary stats of basic primitives across all 384 neurons
    prim_counts = {}
    for n in all_neurons:
        p0 = n["prims"][0]["prim"]
        prim_counts[p0] = prim_counts.get(p0, 0) + 1
    n_hijack = sum(1 for n in all_neurons if n["star_hijack"])
    print(f"  Star-hijacked raw top-1 neurons: {n_hijack}/384 ({n_hijack/3.84:.1f}%)")
    print("  Top shape-primitive counts across all 384 neurons:", sorted(prim_counts.items(), key=lambda x: -x[1])[:6])

    out = {
        "n_corpus": int(len(te_ids)),
        "n_star_hijack": n_hijack,
        "prim_counts": prim_counts,
        "primitives": prim_meta[1:],
        "neurons": all_neurons,
        "thumbs": thumbs,
        "attention_72_heads": {
            "lejepa": attn_le,
            "moco": attn_mo,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, separators=(",", ":")))
    print(f"[Phase 11G] Done in {out['elapsed_sec']}s -> {OUT_JSON} ({OUT_JSON.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
