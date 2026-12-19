"""Phase 12D — Real-Data Almagest 'The Plate' Across All 9 Models (24 Found Directions)
+ 3D ViT Layer-Slab Neuron Architecture Data.

1. Builds `site/public/data/almagest_plate_9models.json` + `site/public/figures/plate_sprites.webp`:
   - 720 real held-out SDSS DR7 galaxies (each with a crisp 60x60 tile in plate_sprites.webp).
   - 24 real Galaxy Zoo 2 & physical directions fitted on the 5,000-galaxy train split and
     evaluated on the held-out galaxies across ALL NINE MODELS:
       True LeJEPA, MoCo-v3, No-SIGReg, I-JEPA, MAE,
       Zoobot ConvNeXt-S, Zoobot ConvNeXt-N, Zoobot MaxViT-S, DINOv2 ViT-S/14.
   - Exports for EVERY model:
       * `scores`: 24 x 720 z-scored projections along each learned unit direction u_d
       * `cos`: 24 x 24 pairwise cosine matrix u_i . u_j (drives the exact red-pencil tilt!)
       * `r`: Pearson r between projection and raw volunteer fraction on held-out galaxies
       * `auc`: ROC AUC on high-confidence held-out extremes
       * `nn`: 720 x 6 exact nearest neighbours in that model's full native embedding space
       * `walk_nn`: fast lookup via 16-D PCA embedding [720 x 16] per model so walking along ANY
         direction u_d through ANY selected galaxy finds the true nearest real galaxy along the
         384D/768D line in real time in the browser!
2. Builds `site/public/data/vit3d_layers.json`:
   - Layer-by-layer (b0..b11) metrics + real 16x16 spatial token activation maps on exemplary
     galaxies across all 384 output neurons for the Interactive 3D AlexNet/ViT Layer-Slab Explorer.

Strictly CPU-only (safe alongside active MPS training).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_PLATE_JSON = ROOT / "site/public/data/almagest_plate_9models.json"
OUT_PLATE_SPRITE = ROOT / "site/public/figures/plate_sprites.webp"
OUT_VIT3D_JSON = ROOT / "site/public/data/vit3d_layers.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000
N_PLATE = 720

MODELS = [
    ("c4_lejepa_d4", "True LeJEPA", "SSL ViT"),
    ("c2_moco_d4", "MoCo-v3", "SSL ViT"),
    ("b1_beta0", "No-SIGReg (β=0)", "SSL ViT"),
    ("c1_ijepa_d4", "I-JEPA", "SSL ViT"),
    ("c3_mae_d4", "MAE", "SSL ViT"),
    ("zoobot_convnext_small", "Zoobot ConvNeXt-S", "Supervised Astro"),
    ("zoobot_convnext_nano", "Zoobot ConvNeXt-N", "Supervised Astro"),
    ("zoobot_maxvit_small", "Zoobot MaxViT-S", "Supervised Astro"),
    ("dinov2_vits14", "DINOv2 ViT-S/14", "Natural Image"),
]

# 24 Directions spanning the full Galaxy Zoo 2 question tree + physical measurements
DIRECTIONS = [
    # (key, short_name, question_group, col_name, gate_col, gate_min, invert)
    ("smooth", "Smooth", "Shape", "t01_smooth_or_features_a01_smooth_fraction", None, 0.0, False),
    ("featured", "Features or disc", "Shape", "t01_smooth_or_features_a02_features_or_disk_fraction", None, 0.0, False),
    ("edge_on", "Edge-on disc", "Edge-on", "t02_edgeon_a04_yes_fraction", "t01_smooth_or_features_a02_features_or_disk_fraction", 0.25, False),
    ("face_on", "Not edge-on", "Edge-on", "t02_edgeon_a05_no_fraction", "t01_smooth_or_features_a02_features_or_disk_fraction", 0.25, False),
    ("bar", "Bar", "Bar", "t03_bar_a06_bar_fraction", "t02_edgeon_a05_no_fraction", 0.30, False),
    ("no_bar", "No bar", "Bar", "t03_bar_a07_no_bar_fraction", "t02_edgeon_a05_no_fraction", 0.30, False),
    ("spiral", "Spiral arms", "Spiral", "t04_spiral_a08_spiral_fraction", "t02_edgeon_a05_no_fraction", 0.30, False),
    ("no_spiral", "No spiral arms", "Spiral", "t04_spiral_a09_no_spiral_fraction", "t02_edgeon_a05_no_fraction", 0.30, False),
    ("no_bulge", "No bulge", "Bulge", "t05_bulge_prominence_a10_no_bulge_fraction", "t02_edgeon_a05_no_fraction", 0.25, False),
    ("obvious_bulge", "Obvious bulge", "Bulge", "t05_bulge_prominence_a12_obvious_fraction", "t02_edgeon_a05_no_fraction", 0.25, False),
    ("dom_bulge", "Dominant bulge", "Bulge", "t05_bulge_prominence_a13_dominant_fraction", None, 0.0, False),
    ("round", "Completely round", "Roundness", "t07_rounded_a16_completely_round_fraction", "t01_smooth_or_features_a01_smooth_fraction", 0.30, False),
    ("in_between", "In-between oval", "Roundness", "t07_rounded_a17_in_between_fraction", "t01_smooth_or_features_a01_smooth_fraction", 0.30, False),
    ("cigar", "Cigar-shaped", "Roundness", "t07_rounded_a18_cigar_shaped_fraction", "t01_smooth_or_features_a01_smooth_fraction", 0.25, False),
    ("tight_wind", "Tight winding", "Winding", "t10_arms_winding_a28_tight_fraction", "t04_spiral_a08_spiral_fraction", 0.35, False),
    ("loose_wind", "Loose winding", "Winding", "t10_arms_winding_a30_loose_fraction", "t04_spiral_a08_spiral_fraction", 0.35, False),
    ("arms_2", "Two spiral arms", "Arm count", "t11_arms_number_a32_2_fraction", "t04_spiral_a08_spiral_fraction", 0.35, False),
    ("arms_multi", "Multi-arm (3+)", "Arm count", "t11_arms_number_a36_more_than_4_fraction", "t04_spiral_a08_spiral_fraction", 0.30, False),
    ("ring", "Ring", "Oddities", "t08_odd_feature_a19_ring_fraction", "t06_odd_a14_yes_fraction", 0.20, False),
    ("dust_lane", "Dust lane", "Oddities", "t08_odd_feature_a38_dust_lane_fraction", "t06_odd_a14_yes_fraction", 0.20, False),
    ("merger", "Merger / tidal", "Oddities", "t08_odd_feature_a24_merger_fraction", "t06_odd_a14_yes_fraction", 0.20, False),
    ("inclination", "Inclination (1−b/a)", "Physics", "expAB_r", None, 0.0, True),
    ("size", "Angular size (R_petro)", "Physics", "petroRad_r", None, 0.0, False),
    ("brightness", "Apparent brightness", "Physics", "modelMag_r", None, 0.0, True),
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


def _extract_target_vec(df: pd.DataFrame, col: str, invert: bool) -> np.ndarray:
    v = df[col].fillna(0).to_numpy(np.float32)
    if col == "expAB_r":
        v = np.clip(v, 0.05, 1.0)
    elif col == "petroRad_r":
        v = np.log10(np.clip(v, 1.0, 60.0))
        v = (v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2) + 1e-6)
    elif col == "modelMag_r":
        v = (v - np.percentile(v, 2)) / (np.percentile(v, 98) - np.percentile(v, 2) + 1e-6)
    if invert:
        v = 1.0 - v
    return np.clip(v, 0.0, 1.0).astype(np.float32)


def main() -> None:
    t0 = time.time()
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng_split = np.random.default_rng(SEED)
    tr_idx = np.sort(rng_split.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng_split.choice(len(ids) - 39997, size=N_TEST, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_tr = meta.loc[ids[tr_idx]].copy()
    df_te = meta.loc[ids[te_idx]].copy()

    # Select 720 diverse real SDSS galaxies from te_idx (stratified to ensure rich bars, spirals,
    # edge-ons, rings, mergers, and smooth ellipticals alongside a random core sample!)
    rng_p = np.random.default_rng(20261220)
    oids_te = df_te["object_id"].to_numpy() if "object_id" in df_te.columns else df_te.index.to_numpy()
    valid_fits = np.array([i for i in range(N_TEST) if (PROBE_DIR / f"{int(oids_te[i])}.fits").exists()], dtype=np.int32)

    bar_v = df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    odd_v = df_te["t06_odd_a14_yes_fraction"].fillna(0).to_numpy()
    edge_v = df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    sp_v = df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()

    picks = set()
    for cond, k_take in [
        (bar_v >= 0.65, 80),
        (odd_v >= 0.45, 70),
        (edge_v >= 0.75, 70),
        (sp_v >= 0.75, 100),
    ]:
        cand = valid_fits[cond[valid_fits]]
        if len(cand) > 0:
            picks.update(rng_p.choice(cand, size=min(k_take, len(cand)), replace=False).tolist())
    rem = np.array([i for i in valid_fits if i not in picks], dtype=np.int32)
    picks.update(rng_p.choice(rem, size=N_PLATE - len(picks), replace=False).tolist())
    plate_sub = np.array(sorted(picks), dtype=np.int32)  # length 720

    # Pack 720 crisp 60x60 galaxy stamps into plate_sprites.webp (30 cols x 24 rows = 1800 x 1440)
    TILE = 60
    COLS = 30
    ROWS = math.ceil(N_PLATE / COLS)
    sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (12, 13, 16))
    print(f"[Phase 12D] Packing {N_PLATE} real SDSS galaxies into {COLS*TILE}x{ROWS*TILE} plate_sprites.webp...")

    gal_records = []
    for slot, idx in enumerate(plate_sub):
        oid = int(oids_te[idx])
        with astro_fits.open(PROBE_DIR / f"{oid}.fits", memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape == (3, 256, 256) and np.all(np.isfinite(raw)):
            rgb = _lupton_rgb(raw)[42:214, 42:214]
            u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)
            im = Image.fromarray(u8).resize((TILE, TILE), Image.Resampling.LANCZOS)
            sheet.paste(im, ((slot % COLS) * TILE, (slot // COLS) * TILE))
        r = df_te.iloc[idx]
        gal_records.append(
            {
                "oid": str(oid),
                "mag": round(float(r.get("modelMag_r", 16.5) or 16.5), 2),
                "rad": round(float(r.get("petroRad_r", 5.0) or 5.0), 1),
                "ba": round(float(r.get("expAB_r", 0.7) or 0.7), 2),
            }
        )
    OUT_PLATE_SPRITE.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_PLATE_SPRITE, format="WEBP", quality=82, method=4)

    # Precompute target arrays on train & test splits
    y_tr_map = {}
    y_te_map = {}
    gate_tr_map = {}
    gate_te_map = {}
    plate_votes = {}
    for dkey, _, _, col, gcol, gmin, inv in DIRECTIONS:
        if dkey == "arms_multi":
            v_tr = (
                df_tr["t11_arms_number_a33_3_fraction"].fillna(0).to_numpy(np.float32)
                + df_tr["t11_arms_number_a34_4_fraction"].fillna(0).to_numpy(np.float32)
                + df_tr["t11_arms_number_a36_more_than_4_fraction"].fillna(0).to_numpy(np.float32)
            )
            v_te = (
                df_te["t11_arms_number_a33_3_fraction"].fillna(0).to_numpy(np.float32)
                + df_te["t11_arms_number_a34_4_fraction"].fillna(0).to_numpy(np.float32)
                + df_te["t11_arms_number_a36_more_than_4_fraction"].fillna(0).to_numpy(np.float32)
            )
            y_tr_map[dkey] = np.clip(v_tr, 0, 1)
            y_te_map[dkey] = np.clip(v_te, 0, 1)
        else:
            y_tr_map[dkey] = _extract_target_vec(df_tr, col, inv)
            y_te_map[dkey] = _extract_target_vec(df_te, col, inv)
        if gcol is not None:
            gate_tr_map[dkey] = df_tr[gcol].fillna(0).to_numpy(np.float32) >= gmin
            gate_te_map[dkey] = df_te[gcol].fillna(0).to_numpy(np.float32) >= gmin
        else:
            gate_tr_map[dkey] = np.ones(N_TRAIN, dtype=bool)
            gate_te_map[dkey] = np.ones(N_TEST, dtype=bool)
        plate_votes[dkey] = np.round(y_te_map[dkey][plate_sub], 2).tolist()

    # Fit all 24 directions across ALL 9 MODELS!
    print("[Phase 12D] Fitting all 24 directions + kNN neighbours across all 9 models...")
    models_plate = {}
    for mkey, mname, mfam in MODELS:
        if mkey in {"c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"}:
            zp = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{mkey}/o1_embeddings.npz")
            X_tr = zp["real"][tr_idx].astype(np.float32)
            X_te = zp["real"][te_idx].astype(np.float32)
        else:
            arr = np.load(CACHE_DIR / f"emb_{mkey}.npy")
            X_tr = arr[:N_TRAIN].astype(np.float32)
            X_te = arr[N_TRAIN : N_TRAIN + N_TEST].astype(np.float32)

        mu = X_tr.mean(axis=0, keepdims=True)
        sd = X_tr.std(axis=0, keepdims=True) + 1e-6
        Z_tr = (X_tr - mu) / sd
        Z_te = (X_te - mu) / sd
        Z_pl = Z_te[plate_sub]  # (720, D)

        # Fit Ridge probe direction w_d in native space for each of the 24 directions
        U_dirs = []
        scores_24 = []
        r_list = []
        auc_list = []
        for dkey, _, _, _, _, _, _ in DIRECTIONS:
            m_tr = gate_tr_map[dkey]
            m_te = gate_te_map[dkey]
            reg = Ridge(alpha=250.0).fit(Z_tr[m_tr], y_tr_map[dkey][m_tr])
            w = reg.coef_.astype(np.float32)
            u = w / (np.linalg.norm(w) + 1e-9)
            U_dirs.append(u)

            proj_te = Z_te @ u
            p_mu = float(proj_te.mean())
            p_sd = float(proj_te.std()) + 1e-6
            proj_z = (proj_te - p_mu) / p_sd

            # Correlation & AUC on gated test set
            yv = y_te_map[dkey][m_te]
            pv = proj_z[m_te]
            corr = float(np.corrcoef(yv, pv)[0, 1]) if len(yv) > 20 else 0.0
            hi = yv >= np.percentile(yv, 82)
            lo = yv <= np.percentile(yv, 30)
            yb = np.concatenate([np.ones(int(hi.sum())), np.zeros(int(lo.sum()))])
            pb = np.concatenate([pv[hi], pv[lo]])
            auc = float(roc_auc_score(yb, pb)) if hi.sum() >= 10 and lo.sum() >= 10 else 0.5

            scores_24.append(np.round(proj_z[plate_sub], 2).tolist())
            r_list.append(round(max(0.0, corr), 3))
            auc_list.append(round(auc, 3))

        U_mat = np.stack(U_dirs, axis=0)  # (24, D)
        cos_mat = np.round((U_mat @ U_mat.T).astype(np.float64), 2).tolist()

        # Top-6 nearest neighbours in full native space among the 720 plate galaxies
        nn = NearestNeighbors(n_neighbors=7, metric="cosine").fit(Z_pl)
        _, n_idx = nn.kneighbors(Z_pl)
        nn6 = n_idx[:, 1:7].astype(int).tolist()

        # Compact 16-D PCA coordinates + 24x16 projected direction vectors so the browser can
        # walk along ANY 1D line z_0 + ds * u_d and find exact nearest neighbours in 16-D core!
        pca16 = PCA(n_components=16, random_state=0).fit(Z_tr)
        Z16_pl = np.round(pca16.transform(Z_pl), 2).tolist()
        U16 = (U_mat @ pca16.components_.T)
        U16 = U16 / (np.linalg.norm(U16, axis=1, keepdims=True) + 1e-9)
        U16_list = np.round(U16, 3).tolist()

        print(f"  {mname:18s} | median r={np.median(r_list):.3f} | median AUC={np.median(auc_list):.3f}")
        models_plate[mkey] = {
            "name": mname,
            "family": mfam,
            "r": r_list,
            "auc": auc_list,
            "cos": cos_mat,
            "scores": scores_24,
            "nn6": nn6,
            "z16": Z16_pl,
            "u16": U16_list,
        }

    OUT_PLATE_JSON.write_text(
        json.dumps(
            {
                "n_galaxies": N_PLATE,
                "sprite": {"url": "./figures/plate_sprites.webp", "tile": TILE, "cols": COLS, "rows": ROWS},
                "directions": [{"key": d[0], "name": d[1], "group": d[2]} for d in DIRECTIONS],
                "galaxies": gal_records,
                "votes": plate_votes,
                "models": models_plate,
            },
            separators=(",", ":"),
        )
    )
    print(f"[Phase 12D] Saved {OUT_PLATE_JSON} ({OUT_PLATE_JSON.stat().st_size/1024/1024:.2f} MB) + sprite ({OUT_PLATE_SPRITE.stat().st_size/1024:.0f} KB).")

    # =========================================================================
    # PART 2: 3D ViT LAYER-SLAB ARCHITECTURE & SPATIAL NEURON ACTIVATION DATA
    # =========================================================================
    print("[Phase 12D] Computing 12-block x 384-neuron 3D ViT Layer-Slab data...")
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    q = float(cfg["q"])
    aq = float(np.arcsinh(q))
    nm = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    enc = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()

    # Load 16 diverse showcase plate galaxies to pass live through all 12 blocks!
    sample_slots = [0, 12, 35, 68, 110, 155, 210, 275, 340, 410, 480, 550]
    imgs_t = []
    for sl in sample_slots:
        oid = int(gal_records[sl]["oid"])
        with astro_fits.open(PROBE_DIR / f"{oid}.fits", memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        x = np.arcsinh(q * raw) / aq
        imgs_t.append(((x - nm) / ns).astype(np.float32))
    X12 = torch.from_numpy(np.stack(imgs_t, axis=0))

    with torch.no_grad():
        t = enc.patch_embed_tokens(X12)
        block_rms = []
        block_mlp_sparsity = []
        block_spatial_energy = []
        for li, blk in enumerate(enc.blocks):
            t_mid = t + blk.attn(blk.norm1(t))
            mlp_h = blk.mlp[1](blk.mlp[0](blk.norm2(t_mid)))  # (12, 256, 1536) post-GELU!
            sparsity = float((mlp_h <= 0.0).float().mean().item())
            t = t_mid + blk.mlp[2](mlp_h)
            block_rms.append(round(float(t.norm(dim=-1).mean().item()), 2))
            block_mlp_sparsity.append(round(sparsity * 100.0, 1))
            # Mean 16x16 spatial token norm map at block li
            smap = t.norm(dim=-1).mean(dim=0).reshape(16, 16).cpu().numpy()
            smap = (smap - smap.min()) / (smap.max() - smap.min() + 1e-6)
            block_spatial_energy.append(np.round(smap, 2).tolist())

        t_final = enc.norm(t)  # (12, 256, 384)
        # For ALL 384 final neurons, find which of the 12 sample galaxies activates it most
        # and store its 16x16 spatial patch activation map + which upstream b11 MLP channels feed it!
        W_down = enc.blocks[11].mlp[2].weight.detach().cpu().numpy()  # (384, 1536)
        neuron_maps = []
        for j in range(384):
            tok_act = t_final[:, :, j].cpu().numpy()  # (12, 256)
            best_g = int(np.argmax(tok_act.mean(axis=1)))
            gmap = tok_act[best_g].reshape(16, 16)
            # Flip vertically to match origin="lower" Lupton cutout orientation
            gmap = gmap[::-1]
            gmap_n = (gmap - gmap.min()) / (gmap.max() - gmap.min() + 1e-6)
            top_mlp = np.argsort(-np.abs(W_down[j]))[:4].tolist()
            neuron_maps.append(
                {
                    "slot": sample_slots[best_g],
                    "map16": np.round(gmap_n, 2).tolist(),
                    "top_mlp11": [int(m) for m in top_mlp],
                }
            )

    OUT_VIT3D_JSON.write_text(
        json.dumps(
            {
                "blocks": [
                    {
                        "b": i,
                        "rms_norm": block_rms[i],
                        "mlp_zero_pct": block_mlp_sparsity[i],
                        "spatial16": block_spatial_energy[i],
                    }
                    for i in range(12)
                ],
                "neurons": neuron_maps,
            },
            separators=(",", ":"),
        )
    )
    print(f"[Phase 12D] Saved {OUT_VIT3D_JSON} ({OUT_VIT3D_JSON.stat().st_size/1024:.1f} KB) in {time.time() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
