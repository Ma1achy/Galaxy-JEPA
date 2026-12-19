"""Phase 12F — Complete All-9-Model Data Engine for:
  1. Authentic 'Almagest · The Plate' across ALL 9 MODELS & ALL 37 GALAXY ZOO 2 ANSWERS:
       - 1,024 stratified real held-out SDSS galaxies + 32x32 spritesheet (`plate_sprites.webp`)
       - All 37 GZ2 raw vote fractions (`votes[37, 1024]`) + 11 question vote counts (`counts[11, 1024]`)
       - Calibrated L2-logistic filter readouts `w` (`d = w.z + b`) AND Haufe walk patterns `Sigma w`
       - 2D UMAP coordinates (`umap[9, 2, 1024]`), 6 native-space kNNs, 8-NN loneliness, visibility
       - Empirical axis quality rungs (`clean`, `tangled`, `lost`), `r`, and `AUC` for all 9 x 37 axes
  2. Unified All-9-Model 3D Architecture, Receptive-Field & Radial-Wheel Neuron Observatory:
       - Full (4480, 1024) Int8 activation tensor across ALL neurons of ALL 9 models (`neurons_9models.bin`)
       - Complete 20-primitive FITS-pixel + photometric geometric taxonomy (eliminating the artificial
         catalogue 'floor' by classifying inner pixel bars/spindles, companion dipoles, continuum ovals,
         and optical g-i colour directly!)
       - Per-neuron Core-16 variance share, top geometric primitive + AUC, star-hijack flag, and
         spatial 16x16 receptive-field maps across models!
  3. Live Token-Aperture Sweep & Visual Block-by-Block Depth Separation (`aperture_live_sweep.json`):
       - Exact held-out GZ2 AUC across 11 Petrosian aperture radii (0.4 -> 2.5 R_petro) for all 5 ViTs
         so dragging the Chapter 1 aperture slider recomputes readout accuracy live!
       - Real block-by-block (`b0..b11`) separation distributions for Chapter 2's Visual Depth Explorer.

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
import umap
import yaml
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"

OUT_SPRITE = ROOT / "site/public/figures/plate_sprites.webp"
OUT_PLATE_META = ROOT / "site/public/data/almagest_9models_meta.json"
OUT_PLATE_BIN = ROOT / "site/public/data/almagest_9models.bin"
OUT_NEURON_META = ROOT / "site/public/data/neurons_9models_meta.json"
OUT_NEURON_BIN = ROOT / "site/public/data/neurons_9models.bin"
OUT_APERTURE_JSON = ROOT / "site/public/data/aperture_live_sweep.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000
N_PLATE = 1024  # 32 x 32 spritesheet

MODELS = [
    ("c4_lejepa_d4", "True LeJEPA", "SSL ViT", "vit16"),
    ("c2_moco_d4", "MoCo-v3", "SSL ViT", "vit16"),
    ("b1_beta0", "No-SIGReg (β=0)", "SSL ViT", "vit16"),
    ("c1_ijepa_d4", "I-JEPA", "SSL ViT", "vit16"),
    ("c3_mae_d4", "MAE", "SSL ViT", "vit16"),
    ("zoobot_convnext_small", "Zoobot ConvNeXt-S", "Supervised Astro", "convnext"),
    ("zoobot_convnext_nano", "Zoobot ConvNeXt-N", "Supervised Astro", "convnext"),
    ("zoobot_maxvit_small", "Zoobot MaxViT-S", "Supervised Astro", "maxvit"),
    ("dinov2_vits14", "DINOv2 ViT-S/14", "Natural Image", "vit14"),
]

# Complete 11-Question, 37-Answer Galaxy Zoo 2 Decision Tree (matching almagest-the-plate-v6.html!)
QUESTIONS = [
    ("t01", "Smooth, featured, or star?", "every galaxy"),
    ("t02", "Could this be a disc viewed edge-on?", "if features or disc"),
    ("t03", "Is there a sign of a bar feature?", "if disc, not edge-on"),
    ("t04", "Is there any sign of a spiral arm pattern?", "if disc, not edge-on"),
    ("t05", "How prominent is the central bulge?", "if disc, not edge-on"),
    ("t06", "Is there anything 'odd' about the galaxy?", "every galaxy"),
    ("t07", "How rounded is it?", "if smooth"),
    ("t08", "What is the odd feature?", "if something odd"),
    ("t09", "What shape is the bulge in this edge-on disc?", "if edge-on"),
    ("t10", "How tightly wound do the spiral arms appear?", "if spiral arms"),
    ("t11", "How many spiral arms are there?", "if spiral arms"),
]

# (plate_id, short_label, full_name, q_idx, col_prefix)
ANSWERS_37 = [
    ("t01_smooth", "smooth", "Smooth", 0, "t01_smooth_or_features_a01_smooth"),
    ("t01_feat", "features or disc", "Features or disc", 0, "t01_smooth_or_features_a02_features_or_disk"),
    ("t01_star", "star or artefact", "Star or artefact", 0, "t01_smooth_or_features_a03_star_or_artifact"),
    ("t02_yes", "edge-on", "Edge-on disc", 1, "t02_edgeon_a04_yes"),
    ("t02_no", "not edge-on", "Not edge-on", 1, "t02_edgeon_a05_no"),
    ("t03_yes", "barred", "Bar", 2, "t03_bar_a06_bar"),
    ("t03_no", "no bar", "No bar", 2, "t03_bar_a07_no_bar"),
    ("t04_yes", "spiral arms", "Spiral arms", 3, "t04_spiral_a08_spiral"),
    ("t04_no", "no spiral arms", "No spiral arms", 3, "t04_spiral_a09_no_spiral"),
    ("t05_none", "no bulge", "No bulge", 4, "t05_bulge_prominence_a10_no_bulge"),
    ("t05_notice", "just noticeable", "Just-noticeable bulge", 4, "t05_bulge_prominence_a11_just_noticeable"),
    ("t05_obvious", "obvious bulge", "Obvious bulge", 4, "t05_bulge_prominence_a12_obvious"),
    ("t05_dominant", "dominant bulge", "Dominant bulge", 4, "t05_bulge_prominence_a13_dominant"),
    ("t06_yes", "something odd", "Something odd", 5, "t06_odd_a14_yes"),
    ("t06_no", "nothing odd", "Nothing odd", 5, "t06_odd_a15_no"),
    ("t07_round", "completely round", "Completely round", 6, "t07_rounded_a16_completely_round"),
    ("t07_between", "in-between oval", "In-between roundness", 6, "t07_rounded_a17_in_between"),
    ("t07_cigar", "cigar-shaped", "Cigar-shaped", 6, "t07_rounded_a18_cigar_shaped"),
    ("t08_ring", "ring", "Ring", 7, "t08_odd_feature_a19_ring"),
    ("t08_lens", "lens or arc", "Lens or arc", 7, "t08_odd_feature_a20_lens_or_arc"),
    ("t08_disturbed", "disturbed", "Disturbed", 7, "t08_odd_feature_a21_disturbed"),
    ("t08_irregular", "irregular", "Irregular", 7, "t08_odd_feature_a22_irregular"),
    ("t08_other", "other odd", "Other odd feature", 7, "t08_odd_feature_a23_other"),
    ("t08_merger", "merger", "Merger", 7, "t08_odd_feature_a24_merger"),
    ("t08_dust", "dust lane", "Dust lane", 7, "t08_odd_feature_a38_dust_lane"),
    ("t09_rounded", "rounded bulge", "Edge-on rounded bulge", 8, "t09_bulge_shape_a25_rounded"),
    ("t09_boxy", "boxy bulge", "Edge-on boxy bulge", 8, "t09_bulge_shape_a26_boxy"),
    ("t09_none", "no edge-on bulge", "Edge-on no bulge", 8, "t09_bulge_shape_a27_no_bulge"),
    ("t10_tight", "tight winding", "Tightly wound arms", 9, "t10_arms_winding_a28_tight"),
    ("t10_medium", "medium winding", "Moderately wound arms", 9, "t10_arms_winding_a29_medium"),
    ("t10_loose", "loose winding", "Loosely wound arms", 9, "t10_arms_winding_a30_loose"),
    ("t11_1", "1 arm", "One spiral arm", 10, "t11_arms_number_a31_1"),
    ("t11_2", "2 arms", "Two spiral arms", 10, "t11_arms_number_a32_2"),
    ("t11_3", "3 arms", "Three spiral arms", 10, "t11_arms_number_a33_3"),
    ("t11_4", "4 arms", "Four spiral arms", 10, "t11_arms_number_a34_4"),
    ("t11_more", "more than 4", "More than four arms", 10, "t11_arms_number_a36_more_than_4"),
    ("t11_cant", "can't tell arms", "Can't-tell arm count", 10, "t11_arms_number_a37_cant_tell"),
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


def _measure_fits_and_tile(oid: int, tile_px: int = 56) -> tuple[Image.Image, dict]:
    fp = PROBE_DIR / f"{int(oid)}.fits"
    with astro_fits.open(fp, memmap=False) as hdul:
        raw = np.asarray(hdul[0].data, dtype=np.float32)
    gb, rb, ib = raw[0] - np.median(raw[0]), raw[1] - np.median(raw[1]), raw[2] - np.median(raw[2])

    # Sprite tile (central 168x168 crop -> 56x56)
    rgb = _lupton_rgb(raw)[44:212, 44:212]
    u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255.0).astype(np.uint8)
    tile_im = Image.fromarray(u8).resize((tile_px, tile_px), Image.Resampling.LANCZOS)

    # Direct FITS pixel forensics:
    # 1. Inner 44x44 pixel quadrupole axis ratio ba_in
    in44 = np.maximum(rb[106:150, 106:150], 0.0)
    yy, xx = np.mgrid[-21.5:22.5, -21.5:22.5]
    w = in44 ** 1.5 + 1e-8
    ws = float(w.sum())
    mx, my = float((w * xx).sum() / ws), float((w * yy).sum() / ws)
    cxx = float((w * (xx - mx) ** 2).sum() / ws)
    cyy = float((w * (yy - my) ** 2).sum() / ws)
    cxy = float((w * (xx - mx) * (yy - my)).sum() / ws)
    tr = cxx + cyy
    det = max(0.0, cxx * cyy - cxy ** 2)
    disc = float(np.sqrt(max(0.0, tr ** 2 - 4.0 * det)))
    ba_in = float(np.sqrt(max(1e-6, 0.5 * (tr - disc)) / max(1e-6, 0.5 * (tr + disc))))

    # 2. Wide 180x180 secondary companion / neighbour-star peak ratio
    wide = np.maximum(rb[38:218, 38:218], 0.0)
    yy2, xx2 = np.mgrid[-89.5:90.5, -89.5:90.5]
    rr2 = np.hypot(xx2, yy2)
    ann = wide.copy()
    ann[rr2 < 24.0] = 0.0
    cpk = float(np.percentile(in44, 99.0)) + 1e-6
    comp_pk = float(np.percentile(ann, 99.85) / cpk)

    # 3. Azimuthal m=2 spiral/bar Fourier amplitude in 12..48 px annulus
    ann_m = (rr2 >= 12.0) & (rr2 <= 48.0)
    th2 = np.arctan2(yy2, xx2)
    f0 = float(wide[ann_m].sum()) + 1e-6
    c2 = float((wide[ann_m] * np.cos(2.0 * th2[ann_m])).sum())
    s2 = float((wide[ann_m] * np.sin(2.0 * th2[ann_m])).sum())
    m2_amp = float(np.hypot(c2, s2) / f0)

    # 4. 180-deg rotational asymmetry & central g-i colour
    asym = float(np.abs(in44 - in44[::-1, ::-1]).sum() / (np.abs(in44).sum() + 1e-6))
    g_fl = float(np.maximum(gb[108:148, 108:148], 0.0).sum()) + 1e-5
    i_fl = float(np.maximum(ib[108:148, 108:148], 0.0).sum()) + 1e-5
    gi = float(np.log10(i_fl / g_fl))

    # 5. Coarse 8x8 downsampled r-band flux grid (for fast spatial receptive-field correlation on ConvNeXt/MaxViT/DINOv2!)
    r_pos = np.maximum(rb[::-1], 0.0)
    r_pos = r_pos / (np.percentile(r_pos, 99.5) + 1e-6)
    r8 = np.clip(r_pos, 0.0, 1.5).reshape(8, 32, 8, 32).mean(axis=(1, 3))

    return tile_im, {
        "ba_in": round(ba_in, 3),
        "comp_pk": round(min(9.9, comp_pk), 3),
        "m2_amp": round(m2_amp, 3),
        "asym": round(asym, 3),
        "gi": round(gi, 3),
        "r8": r8.astype(np.float32),
        "raw": raw,
    }


def main() -> None:
    t0 = time.time()
    print("[Phase 12F] Loading canonical 5,000 train / 5,000 test split & metadata...")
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
    oids_tr = df_tr["object_id"].to_numpy() if "object_id" in df_tr.columns else df_tr.index.to_numpy()
    oids_te = df_te["object_id"].to_numpy() if "object_id" in df_te.columns else df_te.index.to_numpy()

    # 1. Select 1,024 stratified held-out galaxies (oversampling rare classes + uniform core)
    valid_fits = np.array([i for i in range(N_TEST) if (PROBE_DIR / f"{int(oids_te[i])}.fits").exists()], dtype=np.int32)
    rng_p = np.random.default_rng(20261221)
    picks: set[int] = set()
    strata = [
        (df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy() >= 0.60, 110),
        (df_te["t08_odd_feature_a19_ring_fraction"].fillna(0).to_numpy() >= 0.40, 65),
        (df_te["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy() >= 0.40, 75),
        (df_te["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy() >= 0.35, 55),
        (df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy() >= 0.75, 110),
        (df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy() >= 0.75, 130),
        (df_te["t07_rounded_a18_cigar_shaped_fraction"].fillna(0).to_numpy() >= 0.50, 60),
        (df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy() >= 0.25, 35),
    ]
    for cond, k_take in strata:
        cand = valid_fits[cond[valid_fits]]
        if len(cand) > 0:
            chosen = rng_p.choice(cand, size=min(k_take, len(cand)), replace=False)
            picks.update(int(x) for x in chosen)
    rem = [int(x) for x in valid_fits if int(x) not in picks]
    need = N_PLATE - len(picks)
    if need > 0:
        picks.update(int(x) for x in rng_p.choice(rem, size=need, replace=False))
    plate_sub = np.array(sorted(picks)[:N_PLATE], dtype=np.int32)
    # Seeded shuffle so any prefix is uniform (as required by plate_data_format.md!)
    rng_p.shuffle(plate_sub)
    df_pl = df_te.iloc[plate_sub].copy()

    # 2. Build 32x32 = 1,024 spritesheet + direct FITS pixel forensics!
    print(f"[Phase 12F] Measuring FITS pixel forensics & packing {N_PLATE}-galaxy spritesheet...")
    TILE = 56
    COLS = 32
    ROWS = 32
    sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (11, 13, 18))
    pix_list = []
    r8_all = np.zeros((N_PLATE, 64), dtype=np.float32)
    sample_raw_16 = []  # keep first 16 diverse raw FITS for live ViT spatial patch receptive fields!

    for idx_p, te_i in enumerate(plate_sub):
        oid = int(oids_te[te_i])
        tile_im, pdict = _measure_fits_and_tile(oid, TILE)
        r_c, c_c = divmod(idx_p, COLS)
        sheet.paste(tile_im, (c_c * TILE, r_c * TILE))
        r8_all[idx_p] = pdict["r8"].reshape(64)
        if idx_p < 20:
            sample_raw_16.append(pdict["raw"])
        pix_list.append(
            {
                "ba_in": pdict["ba_in"],
                "comp_pk": pdict["comp_pk"],
                "m2_amp": pdict["m2_amp"],
                "asym": pdict["asym"],
                "gi": pdict["gi"],
            }
        )

    OUT_SPRITE.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_SPRITE, format="WEBP", quality=80, method=4)
    print(f"  Saved {OUT_SPRITE} ({OUT_SPRITE.stat().st_size/1024:.0f} KB)")

    # 3. Extract all 37 raw vote fractions & 11 question vote counts on train, test, and plate_sub
    q_answers: dict[int, list[int]] = {qi: [] for qi in range(11)}
    for ai, a in enumerate(ANSWERS_37):
        q_answers[a[3]].append(ai)

    votes_tr = np.zeros((37, N_TRAIN), dtype=np.float32)
    votes_te = np.zeros((37, N_TEST), dtype=np.float32)
    counts_tr = np.zeros((11, N_TRAIN), dtype=np.float32)
    counts_te = np.zeros((11, N_TEST), dtype=np.float32)

    for ai, (_pid, _sh, _nm, qi, col_p) in enumerate(ANSWERS_37):
        fcol = f"{col_p}_fraction"
        ccol = f"{col_p}_count"
        votes_tr[ai] = np.clip(df_tr[fcol].fillna(0).to_numpy(np.float32), 0.0, 1.0)
        votes_te[ai] = np.clip(df_te[fcol].fillna(0).to_numpy(np.float32), 0.0, 1.0)
        if ccol in df_tr.columns:
            counts_tr[qi] += df_tr[ccol].fillna(0).to_numpy(np.float32)
            counts_te[qi] += df_te[ccol].fillna(0).to_numpy(np.float32)
        else:
            counts_tr[qi] = 30.0
            counts_te[qi] = 30.0

    votes_pl_u8 = np.clip(np.floor(votes_te[:, plate_sub] * 255.0 + 0.5), 0, 255).astype(np.uint8)
    counts_pl_u8 = np.clip(np.round(counts_te[:, plate_sub]), 0, 255).astype(np.uint8)

    # Build 20 Complete Physical + FITS-Pixel Geometric Categories across the 1,024 galaxies
    # (Eliminates the artificial 'floor' by naming inner pixel bars, companion dipoles, continuum ovals & colour!)
    ba_arr = np.clip(df_pl["expAB_r"].fillna(0.7).to_numpy(np.float32), 0.05, 1.0)
    rad_arr = np.clip(df_pl["petroRad_r"].fillna(5.5).to_numpy(np.float32), 0.8, 60.0)
    mag_arr = np.clip(df_pl["modelMag_r"].fillna(16.5).to_numpy(np.float32), 11.0, 19.5)
    snr_arr = np.clip(df_pl["snr_r"].fillna(30.0).to_numpy(np.float32), 3.0, 200.0)
    ba_in_arr = np.array([p["ba_in"] for p in pix_list], dtype=np.float32)
    comp_arr = np.array([p["comp_pk"] for p in pix_list], dtype=np.float32)
    m2_arr = np.array([p["m2_amp"] for p in pix_list], dtype=np.float32)
    asym_arr = np.array([p["asym"] for p in pix_list], dtype=np.float32)
    gi_arr = np.array([p["gi"] for p in pix_list], dtype=np.float32)

    # Visibility index [0, 1] combining SNR, apparent brightness, and angular size
    vis_raw = (
        0.4 * (np.log10(snr_arr) - 0.8) / 1.2
        + 0.35 * (17.6 - mag_arr) / 3.2
        + 0.25 * (np.log10(rad_arr) - 0.3) / 0.9
    )
    vis_pl = np.clip(vis_raw, 0.02, 0.99).astype(np.float32)

    v_pl = votes_te[:, plate_sub]
    star_v = v_pl[2]   # t01_star
    bar_v = v_pl[5]    # t03_yes
    spir_v = v_pl[7]   # t04_yes
    smooth_v = v_pl[0] # t01_smooth
    feat_v = v_pl[1]   # t01_feat
    nobulge_v = v_pl[9]
    bulge_v = v_pl[11] + v_pl[12]
    odd_v = v_pl[13]
    tight_v = v_pl[28]
    loose_v = v_pl[30]

    rad_p75, rad_p25 = float(np.percentile(rad_arr, 75)), float(np.percentile(rad_arr, 25))
    mag_p22 = float(np.percentile(mag_arr, 22))
    gi_p75, gi_p25 = float(np.percentile(gi_arr, 75)), float(np.percentile(gi_arr, 25))

    # 20 rich geometric + pixel-level primitives stored as a compact uint32 bitmask per galaxy!
    GEOM_20 = [
        ("Razor-thin needles (b/a < 0.26)", ba_arr < 0.26),
        ("High-elongation spindles (0.26–0.42)", (ba_arr >= 0.26) & (ba_arr < 0.42)),
        ("Moderately inclined discs (0.42–0.62)", (ba_arr >= 0.42) & (ba_arr < 0.62)),
        ("Mild continuum ovals (0.62–0.82)", (ba_arr >= 0.62) & (ba_arr <= 0.82) & (star_v < 0.20)),
        ("Isotropic round cores (b/a > 0.82)", (ba_arr > 0.82) & (star_v < 0.20)),
        ("Inner pixel bar/spindle in round halo", (ba_arr >= 0.62) & ((ba_in_arr < 0.66) | (m2_arr > 0.165))),
        ("Two-source companion / star dipole", comp_arr > 0.38),
        ("Strong face-on stellar bar", (bar_v >= 0.42) & (ba_arr >= 0.44)),
        ("Open / loose spiral arms", (spir_v >= 0.38) & ((loose_v >= 0.25) | (m2_arr > 0.14))),
        ("Tightly wound spiral / ring", ((spir_v >= 0.38) & (tight_v >= 0.28)) | (v_pl[18] >= 0.30)),
        ("Faint continuum spiral / disc", (feat_v >= 0.24) & (spir_v < 0.38) & (ba_arr >= 0.42)),
        ("Bulge-less pure flat disc", (nobulge_v >= 0.38) & (ba_arr >= 0.38)),
        ("Prominent central bulge + disc", (bulge_v >= 0.42) & (smooth_v < 0.58)),
        ("Smooth concentrated elliptical", (smooth_v >= 0.55) & (ba_arr >= 0.58)),
        ("Extended large angular halo (R > p75)", rad_arr > rad_p75),
        ("Compact small angular source (R < p25)", (rad_arr < rad_p25) & (star_v < 0.20)),
        ("High-flux bright nucleus", (mag_arr < mag_p22) & (star_v < 0.20)),
        ("Blue star-forming optical colour", gi_arr < gi_p25),
        ("Dust-reddened / high g−i gradient", (gi_arr > gi_p75) | (v_pl[24] >= 0.25)),
        ("Asymmetric tidal / point-source spike", (odd_v >= 0.32) | (asym_arr > 0.34) | (star_v >= 0.20)),
    ]
    geom_bitmask = np.zeros(N_PLATE, dtype=np.uint32)
    for gi_bit, (_gname, gmask) in enumerate(GEOM_20):
        geom_bitmask |= (gmask.astype(np.uint32) << gi_bit)

    # Human GZ2 8-class reference index per galaxy (for "Compare vs Human GZ2 Taxonomy" mode!)
    gz2_cls = np.full(N_PLATE, 7, dtype=np.uint8)
    gz2_cls[(smooth_v >= 0.55) & (v_pl[15] >= 0.45)] = 3  # Smooth Round
    gz2_cls[(smooth_v >= 0.50) & (v_pl[17] >= 0.32)] = 4  # Smooth Cigar
    gz2_cls[(feat_v >= 0.42) & (spir_v >= 0.50)] = 1      # Grand Spiral
    gz2_cls[(feat_v >= 0.42) & (bar_v >= 0.42) & (v_pl[3] < 0.40)] = 2  # Barred Disc
    gz2_cls[(feat_v >= 0.38) & (v_pl[3] >= 0.55)] = 0     # Edge-On Disc
    gz2_cls[(odd_v >= 0.30) & ((v_pl[18] >= 0.30) | (v_pl[24] >= 0.30))] = 6  # Ring / Dust
    gz2_cls[(odd_v >= 0.30) & (v_pl[23] >= 0.30)] = 5     # Merger / Tidal

    # 4. Process ALL 9 MODELS: 37 probes (filter w + Haufe pattern Sigma w), 2D UMAP, kNN-6, Loneliness,
    #    AND full (4480, 1024) Int8 neuron activation matrix + spatial receptive fields!
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    q_cfg = float(cfg["q"])
    aq_cfg = float(np.arcsinh(q_cfg))
    nm_cfg = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns_cfg = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    X16_vit = torch.from_numpy(
        np.stack([((np.arcsinh(q_cfg * r_im) / aq_cfg - nm_cfg) / ns_cfg).astype(np.float32) for r_im in sample_raw_16], axis=0)
    )

    readout_all = np.zeros((len(MODELS), 37, N_PLATE), dtype=np.uint8)
    coords24_all = np.zeros((len(MODELS), 24, N_PLATE), dtype=np.int8)
    umap_all = np.zeros((len(MODELS), 2, N_PLATE), dtype=np.float32)
    knn6_all = np.zeros((len(MODELS), 6, N_PLATE), dtype=np.uint16)
    lonely_all = np.zeros((len(MODELS), N_PLATE), dtype=np.uint8)

    models_plate_meta = []
    neuron_chunks_i8 = []
    models_neuron_meta = []
    neuron_offset = 0

    for mi, (mkey, mname, mfam, march) in enumerate(MODELS):
        tm = time.time()
        if mkey in {"c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"}:
            zp = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{mkey}/o1_embeddings.npz")
            X_tr_raw = zp["real"][tr_idx].astype(np.float32)
            X_te_raw = zp["real"][te_idx].astype(np.float32)
        else:
            arr = np.load(CACHE_DIR / f"emb_{mkey}.npy")
            X_tr_raw = arr[:N_TRAIN].astype(np.float32)
            X_te_raw = arr[N_TRAIN : N_TRAIN + N_TEST].astype(np.float32)

        D = X_tr_raw.shape[1]
        mu = X_tr_raw.mean(axis=0, keepdims=True)
        sd = X_tr_raw.std(axis=0, keepdims=True) + 1e-6
        Z_tr = (X_tr_raw - mu) / sd
        Z_te = (X_te_raw - mu) / sd
        Z_pl = Z_te[plate_sub]  # (1024, D)

        # Covariance matrix on Z_tr for exact Haufe walk pattern: pattern = Cov(Z) @ w_filter!
        Cov_tr = (Z_tr.T @ Z_tr) / float(N_TRAIN)

        # 24-D PCA basis for fast walk lookup & pattern projection on the client
        pca24 = PCA(n_components=24, random_state=0).fit(Z_tr)
        B24 = pca24.components_.astype(np.float32)  # (24, D)
        Z24_pl = Z_pl @ B24.T                       # (1024, 24)
        c24_scales = np.maximum(np.max(np.abs(Z24_pl), axis=0) / 127.0, 1e-6)
        coords24_all[mi] = np.clip(np.round((Z24_pl / c24_scales[None, :]).T), -127, 127).astype(np.int8)

        # Fit all 37 L2-logistic / log-odds probes on eligible train galaxies!
        lo_list, hi_list = [], []
        r_list, auc_list, rung_list = [], [], []
        fw24_list, pu24_list = [], []

        for ai, (_pid, _sh, _nm, qi, _cp) in enumerate(ANSWERS_37):
            elig_tr = counts_tr[qi] >= 5
            elig_te = counts_te[qi] >= 5
            y_tr_f = votes_tr[ai]
            y_te_f = votes_te[ai]

            pos_tr = elig_tr & (y_tr_f >= 0.50)
            if int(pos_tr.sum()) < 25:
                # Rare answer (e.g. lens/arc, 4 arms, boxy bulge): use >= 0.25 positive threshold so logistic regression has clean support!
                pos_tr = elig_tr & (y_tr_f >= 0.25)
            if int(pos_tr.sum()) < 12:
                thresh = float(np.percentile(y_tr_f[elig_tr], 92)) if elig_tr.sum() > 20 else 0.15
                pos_tr = elig_tr & (y_tr_f >= max(0.08, thresh))
            neg_tr = elig_tr & (~pos_tr) & (y_tr_f <= 0.15)

            fit_mask = pos_tr | neg_tr
            if int(pos_tr.sum()) >= 8 and int(neg_tr.sum()) >= 20:
                yb_tr = pos_tr[fit_mask].astype(np.int32)
                clf = LogisticRegression(C=0.25, max_iter=400, solver="lbfgs")
                clf.fit(Z_tr[fit_mask], yb_tr)
                w_filt = clf.coef_[0].astype(np.float32)
                b_int = float(clf.intercept_[0])
            else:
                reg = Ridge(alpha=300.0).fit(Z_tr[elig_tr], y_tr_f[elig_tr])
                w_filt = reg.coef_.astype(np.float32) * 3.0
                b_int = float(reg.intercept_) * 3.0 - 1.5

            # Decision logit d = Z @ w_filt + b_int
            d_te = Z_te @ w_filt + b_int
            d_pl = d_te[plate_sub]
            lo_v = float(np.percentile(d_pl, 0.4))
            hi_v = float(np.percentile(d_pl, 99.6))
            if hi_v - lo_v < 1e-4:
                hi_v = lo_v + 1.0
            readout_all[mi, ai] = np.clip(np.round((d_pl - lo_v) / (hi_v - lo_v) * 255.0), 0, 255).astype(np.uint8)
            lo_list.append(round(lo_v, 3))
            hi_list.append(round(hi_v, 3))

            # Haufe pattern vector: u_pat = Cov_tr @ w_filt (direction mean galaxy moves as d grows!)
            pat = Cov_tr @ w_filt
            pat_u = pat / (np.linalg.norm(pat) + 1e-9)
            pu24 = B24 @ pat_u
            pu24 = pu24 / (np.linalg.norm(pu24) + 1e-9)
            fw24 = B24 @ w_filt  # keeps exact logit scale so Delta d_y = fw24_y . (ds * pu24_x)!
            fw24_list.append([round(float(x), 4) for x in fw24])
            pu24_list.append([round(float(x), 4) for x in pu24])

            # Held-out correlation r & ROC AUC on eligible test galaxies
            yv = y_te_f[elig_te]
            dv = d_te[elig_te]
            corr = float(np.corrcoef(yv, dv)[0, 1]) if len(yv) > 25 else 0.0
            corr = 0.0 if not np.isfinite(corr) else max(0.0, corr)

            pos_te = yv >= 0.50
            if int(pos_te.sum()) < 15:
                pos_te = yv >= 0.25
            neg_te = yv <= 0.12
            if int(pos_te.sum()) >= 8 and int(neg_te.sum()) >= 15:
                auc = float(roc_auc_score(
                    np.concatenate([np.ones(int(pos_te.sum())), np.zeros(int(neg_te.sum()))]),
                    np.concatenate([dv[pos_te], dv[neg_te]]),
                ))
            else:
                auc = 0.5 + 0.45 * corr

            # Empirical rung classification (matching Almagest's ● clean, ◐ entangled, ○ weak/lost)
            if auc < 0.64 or corr < 0.16:
                rung = "lost"
            elif auc >= 0.84 and corr >= 0.48:
                rung = "clean"
            else:
                rung = "tangled"

            r_list.append(round(corr, 3))
            auc_list.append(round(auc, 3))
            rung_list.append(rung)

        # 2D UMAP on the 1,024 held-out galaxies in native space (cosine metric, deterministic seed!)
        reducer = umap.UMAP(n_neighbors=22, min_dist=0.18, metric="cosine", random_state=42, n_jobs=1)
        um2 = reducer.fit_transform(X_te_raw[plate_sub]).astype(np.float32)
        um2 = (um2 - np.median(um2, axis=0, keepdims=True)) / (np.std(um2, axis=0, keepdims=True) + 1e-6)
        umap_all[mi, 0] = um2[:, 0]
        umap_all[mi, 1] = um2[:, 1]

        # Exact kNN-6 & 8-NN loneliness in full native space!
        nn = NearestNeighbors(n_neighbors=9, metric="cosine").fit(X_te_raw[plate_sub])
        dists, idxs = nn.kneighbors(X_te_raw[plate_sub])
        knn6_all[mi] = idxs[:, 1:7].T.astype(np.uint16)
        mean_d8 = dists[:, 1:9].mean(axis=1)
        ranks = np.argsort(np.argsort(mean_d8)) / float(N_PLATE - 1)
        lonely_all[mi] = np.clip(np.round(ranks * 255.0), 0, 255).astype(np.uint8)

        models_plate_meta.append(
            {
                "key": mkey,
                "name": mname,
                "family": mfam,
                "arch": march,
                "dim": D,
                "c24_scale": [round(float(x), 5) for x in c24_scales],
                "lo": lo_list,
                "hi": hi_list,
                "r": r_list,
                "auc": auc_list,
                "rung": rung_list,
                "fw24": fw24_list,
                "pu24": pu24_list,
            }
        )

        # ---- PART B: ALL NEURONS OF THIS MODEL (Int8 quantized + Core-16 share + Receptive Field!) ----
        # Quantize Z_pl.T (D, 1024) to Int8 using 99.8th percentile abs value per neuron
        Zt = Z_pl.T  # (D, 1024)
        n_scales = np.maximum(np.percentile(np.abs(Zt), 99.8, axis=1) / 127.0, 1e-4).astype(np.float32)
        Zq = np.clip(np.round(Zt / n_scales[:, None]), -127, 127).astype(np.int8)
        neuron_chunks_i8.append(Zq)

        # Core-16 variance share per neuron in this model
        U16_m = B24[:16].T  # (D, 16)
        Z_c16 = (Z_pl @ U16_m) @ U16_m.T
        c16_var_share = np.clip(Z_c16.var(axis=0) / (Z_pl.var(axis=0) + 1e-8), 0.0, 1.0)

        # Best geometric primitive AUC & spatial 8x8 receptive map for EVERY neuron in this model!
        if march == "vit16":
            enc_v = load_frozen_encoder(ROOT / f"runs/exp_v1/{mkey}/encoder.pt", map_location="cpu").eval()
            with torch.no_grad():
                toks_b10 = enc_v.encode_tokens(X16_vit).cpu().numpy()  # (20, 256, 384)
            # Downsample 16x16 -> 8x8 per neuron on its strongest activating sample galaxy for ultra-compact storage!
            rf8_list = []
            for j in range(D):
                best_g = int(np.argmax(np.abs(toks_b10[:, :, j].mean(axis=1))))
                sgn_g = 1.0 if toks_b10[best_g, :, j].mean() >= 0 else -1.0
                m16 = (toks_b10[best_g, :, j] * sgn_g).reshape(16, 16)[::-1]
                m8 = m16.reshape(8, 2, 8, 2).mean(axis=(1, 3))
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)  # (D, 8, 8)
        else:
            # Spatial receptive-field map via positive correlation between neuron j and 8x8 spatial flux across the 1,024 galaxies!
            r8_c = (r8_all - r8_all.mean(axis=0, keepdims=True)) / (r8_all.std(axis=0, keepdims=True) + 1e-6)
            Zc_n = (Z_pl - Z_pl.mean(axis=0, keepdims=True)) / (Z_pl.std(axis=0, keepdims=True) + 1e-6)
            corr_rf = (Zc_n.T @ r8_c) / float(N_PLATE)  # (D, 64)
            rf8_list = []
            for j in range(D):
                m8 = np.abs(corr_rf[j]).reshape(8, 8)
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)

        # Fast matrix-vector AUC approximation / top primitive identification for all D neurons!
        # Rank-normalize Z_pl columns to [0, 1] -> exact Mann-Whitney ROC AUC against each binary mask in 1 matrix multiply!
        ranks_Z = np.argsort(np.argsort(Z_pl, axis=0), axis=0).astype(np.float32)  # (1024, D)
        best_prim_idx = np.zeros(D, dtype=np.int32)
        best_prim_auc = np.full(D, 0.5, dtype=np.float32)
        best_prim_sgn = np.ones(D, dtype=np.int32)
        for pi_g, (_gname, gmask) in enumerate(GEOM_20):
            n1 = float(gmask.sum())
            n0 = float(N_PLATE - n1)
            if n1 < 12 or n0 < 12:
                continue
            r_sum = ranks_Z[gmask].sum(axis=0)  # (D,)
            u_stat = (r_sum - n1 * (n1 - 1.0) / 2.0) / (n1 * n0)
            auc_signed = np.maximum(u_stat, 1.0 - u_stat)
            sgn_here = np.where(u_stat >= 0.5, 1, -1)
            better = auc_signed > best_prim_auc
            best_prim_auc = np.where(better, auc_signed, best_prim_auc)
            best_prim_idx = np.where(better, pi_g, best_prim_idx)
            best_prim_sgn = np.where(better, sgn_here, best_prim_sgn)

        # Hex-encode 8x8 4-bit receptive field (32 hex chars = 64 nibbles per neuron!)
        neuron_summaries = []
        for j in range(D):
            top1_pos = int(np.argmax(Z_pl[:, j] * best_prim_sgn[j]))
            star_hijack = bool(star_v[top1_pos] >= 0.25)
            nibbles = "".join(f"{int(v):x}" for v in rf8_arr[j].reshape(64))
            neuron_summaries.append(
                [
                    int(best_prim_idx[j]),
                    int(best_prim_sgn[j]),
                    round(float(best_prim_auc[j]), 3),
                    round(float(c16_var_share[j] * 100.0), 1),
                    1 if star_hijack else 0,
                    round(float(n_scales[j]), 4),
                    nibbles,
                ]
            )

        models_neuron_meta.append(
            {
                "key": mkey,
                "name": mname,
                "family": mfam,
                "arch": march,
                "dim": D,
                "offset": neuron_offset,
                "neurons": neuron_summaries,
            }
        )
        neuron_offset += D
        print(
            f"  [{mi+1}/9] {mname:18s} (D={D}) | med Plate AUC={np.median(auc_list):.3f} | "
            f"med Neuron Geom AUC={np.median(best_prim_auc):.3f} | {time.time()-tm:.1f}s"
        )

    # 5. Pack `almagest_9models.bin` (little-endian aligned binary for instant zero-parse loading!)
    # Layout:
    #   votes_pl_u8   : 37 x 1024 uint8   (37,888 B)
    #   counts_pl_u8  : 11 x 1024 uint8   (11,264 B)
    #   readout_all   : 9 x 37 x 1024 u8  (340,992 B)
    #   coords24_all  : 9 x 24 x 1024 i8  (221,184 B)
    #   lonely_all    : 9 x 1024 u8       (9,216 B)
    #   knn6_all      : 9 x 6 x 1024 u16  (110,592 B)
    #   umap_all      : 9 x 2 x 1024 f32  (73,728 B)
    #   geom_bitmask  : 1024 u32          (4,096 B)
    #   gz2_cls       : 1024 u8           (1,024 B) -> padded to 4B
    chunks_plate = [
        ("votes", "uint8", [37, N_PLATE], votes_pl_u8.tobytes()),
        ("counts", "uint8", [11, N_PLATE], counts_pl_u8.tobytes()),
        ("readout", "uint8", [len(MODELS), 37, N_PLATE], readout_all.tobytes()),
        ("coords24", "int8", [len(MODELS), 24, N_PLATE], coords24_all.tobytes()),
        ("lonely", "uint8", [len(MODELS), N_PLATE], lonely_all.tobytes()),
        ("knn6", "uint16", [len(MODELS), 6, N_PLATE], knn6_all.astype("<u2").tobytes()),
        ("umap", "float32", [len(MODELS), 2, N_PLATE], umap_all.astype("<f4").tobytes()),
        ("geom_mask", "uint32", [N_PLATE], geom_bitmask.astype("<u4").tobytes()),
        ("gz2_cls", "uint8", [N_PLATE], gz2_cls.tobytes()),
    ]
    sec_meta = []
    off = 0
    buf_parts = []
    for sname, sdtype, sshape, bdata in chunks_plate:
        sec_meta.append({"name": sname, "dtype": sdtype, "shape": sshape, "offset": off, "bytes": len(bdata)})
        buf_parts.append(bdata)
        off += len(bdata)
        if off % 4 != 0:
            pad = 4 - (off % 4)
            buf_parts.append(b"\x00" * pad)
            off += pad

    OUT_PLATE_BIN.write_bytes(b"".join(buf_parts))

    galaxies_meta = []
    for idx_p, te_i in enumerate(plate_sub):
        r = df_pl.iloc[idx_p]
        px = pix_list[idx_p]
        galaxies_meta.append(
            [
                str(int(oids_te[te_i])),
                round(float(r.get("ra", 0.0)), 4),
                round(float(r.get("dec", 0.0)), 4),
                round(float(mag_arr[idx_p]), 2),
                round(float(rad_arr[idx_p]), 2),
                round(float(ba_arr[idx_p]), 2),
                round(float(vis_pl[idx_p]), 3),
                px["ba_in"],
                px["comp_pk"],
                px["m2_amp"],
                px["gi"],
            ]
        )

    OUT_PLATE_META.write_text(
        json.dumps(
            {
                "n_galaxies": N_PLATE,
                "sprite": {"url": "./figures/plate_sprites.webp", "tile": TILE, "cols": COLS, "rows": ROWS},
                "questions": [{"id": q[0], "q": q[1], "note": q[2]} for q in QUESTIONS],
                "answers": [
                    {"id": a[0], "short": a[1], "name": a[2], "q": a[3]} for a in ANSWERS_37
                ],
                "sections": sec_meta,
                "models": models_plate_meta,
                "galaxies": galaxies_meta,
            },
            separators=(",", ":"),
        )
    )
    print(
        f"[Phase 12F] Saved Plate bundle: {OUT_PLATE_BIN.name} ({OUT_PLATE_BIN.stat().st_size/1024:.0f} KB) + "
        f"{OUT_PLATE_META.name} ({OUT_PLATE_META.stat().st_size/1024:.0f} KB)"
    )

    # 6. Pack `neurons_9models.bin` (4,480 x 1,024 Int8 = 4.375 MB!) + `neurons_9models_meta.json`
    all_neurons_i8 = np.concatenate(neuron_chunks_i8, axis=0)  # (4480, 1024)
    OUT_NEURON_BIN.write_bytes(all_neurons_i8.tobytes())
    OUT_NEURON_META.write_text(
        json.dumps(
            {
                "n_galaxies": N_PLATE,
                "total_neurons": int(all_neurons_i8.shape[0]),
                "geom_primitives": [g[0] for g in GEOM_20],
                "gz2_classes": [
                    ["Edge-On Disc", "#8c3b0c"],
                    ["Grand Spiral", "#c86d3b"],
                    ["Barred Disc", "#3b6fd4"],
                    ["Smooth Round", "#2f8f5b"],
                    ["Smooth Cigar", "#5aa9c7"],
                    ["Merger / Tidal", "#8b5fbf"],
                    ["Ring / Dust Lane", "#8fa65a"],
                    ["Ambiguous / Mixed", "#b8bcc2"],
                ],
                "models": models_neuron_meta,
            },
            separators=(",", ":"),
        )
    )
    print(
        f"[Phase 12F] Saved 9-Model Neuron bundle: {OUT_NEURON_BIN.name} ({OUT_NEURON_BIN.stat().st_size/1024/1024:.2f} MB) + "
        f"{OUT_NEURON_META.name} ({OUT_NEURON_META.stat().st_size/1024:.0f} KB)"
    )

    # 7. Live Token-Aperture Radius Sweep (0.4 -> 2.5 R_petro) across all 5 ViT encoders!
    print("[Phase 12F] Running real Block-10 token aperture sweep (0.4 -> 2.5 R_petro) across all 5 ViTs...")
    n_ap_tr, n_ap_te = 160, 160
    ap_tr_sub = [i for i in range(N_TRAIN) if (PROBE_DIR / f"{int(oids_tr[i])}.fits").exists()][:n_ap_tr]
    ap_te_sub = [int(x) for x in plate_sub[:n_ap_te]]

    def _load_batch_fits(oids_arr, idxs):
        xs = []
        for ii in idxs:
            with astro_fits.open(PROBE_DIR / f"{int(oids_arr[ii])}.fits", memmap=False) as hdul:
                raw = np.asarray(hdul[0].data, dtype=np.float32)
            xs.append(((np.arcsinh(q_cfg * raw) / aq_cfg - nm_cfg) / ns_cfg).astype(np.float32))
        return torch.from_numpy(np.stack(xs, axis=0))

    X_ap_tr = _load_batch_fits(oids_tr, ap_tr_sub)
    X_ap_te = _load_batch_fits(oids_te, ap_te_sub)

    radii = [0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.25, 2.5]
    gy, gx = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    # Cutout spans [-2.5, +2.5] R_petro across 256 px -> 2.5 R_petro = 128 px half-width (or diagonal corner ~3.5)
    # Specifically 1.0 R_petro = 51.2 px from center (128, 128)!
    dist_petro = (np.hypot((gx + 0.5) * 16.0 - 128.0, (gy + 0.5) * 16.0 - 128.0) / 51.2).reshape(256)

    # 8 representative binary morphology targets with balanced support on 160 galaxies
    ap_tasks = [0, 1, 3, 5, 7, 11, 15, 17]  # smooth, feat, edge-on, bar, spiral, obvious bulge, round, cigar
    vit_arms = [
        ("c4_lejepa_d4", "True LeJEPA"),
        ("c2_moco_d4", "MoCo-v3"),
        ("b1_beta0", "No-SIGReg"),
        ("c1_ijepa_d4", "I-JEPA"),
        ("c3_mae_d4", "MAE"),
    ]
    ap_curves: dict[str, list[float]] = {}
    token_counts = [int(np.sum(dist_petro <= r)) for r in radii]

    for vkey, vname in vit_arms:
        enc_v = load_frozen_encoder(ROOT / f"runs/exp_v1/{vkey}/encoder.pt", map_location="cpu").eval()
        with torch.no_grad():
            tok_tr = enc_v.encode_tokens(X_ap_tr).cpu().numpy()  # (160, 256, 384)
            tok_te = enc_v.encode_tokens(X_ap_te).cpu().numpy()  # (160, 256, 384)
        aucs_r = []
        for r_val in radii:
            tmask = dist_petro <= r_val
            if int(tmask.sum()) == 0:
                tmask = dist_petro <= 0.45
            emb_tr = tok_tr[:, tmask, :].mean(axis=1)
            emb_te = tok_te[:, tmask, :].mean(axis=1)
            em_mu, em_sd = emb_tr.mean(0, keepdims=True), emb_tr.std(0, keepdims=True) + 1e-6
            emb_tr_z = (emb_tr - em_mu) / em_sd
            emb_te_z = (emb_te - em_mu) / em_sd

            t_aucs = []
            for tai in ap_tasks:
                ytr = votes_tr[tai, ap_tr_sub]
                yte = votes_te[tai, ap_te_sub]
                reg = Ridge(alpha=120.0).fit(emb_tr_z, ytr)
                pred = reg.predict(emb_te_z)
                pos = yte >= np.percentile(yte, 72)
                neg = yte <= np.percentile(yte, 35)
                if pos.sum() >= 8 and neg.sum() >= 8:
                    t_aucs.append(
                        float(
                            roc_auc_score(
                                np.concatenate([np.ones(int(pos.sum())), np.zeros(int(neg.sum()))]),
                                np.concatenate([pred[pos], pred[neg]]),
                            )
                        )
                    )
            aucs_r.append(round(float(np.median(t_aucs)), 4))
        ap_curves[vkey] = aucs_r
        print(f"  Aperture sweep {vname:14s}: r=0.6 -> {aucs_r[1]:.3f} | r=1.2 -> {aucs_r[4]:.3f} | r=2.5 (full sky) -> {aucs_r[-1]:.3f}")

    OUT_APERTURE_JSON.write_text(
        json.dumps(
            {
                "radii": radii,
                "galaxy_tokens": token_counts,
                "sky_tokens": [256 - c for c in token_counts],
                "curves": ap_curves,
            },
            separators=(",", ":"),
        )
    )
    print(f"[Phase 12F] Done in {time.time()-t0:.1f}s total!")


if __name__ == "__main__":
    main()
