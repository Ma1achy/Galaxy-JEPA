"""Phase 11B — Galaxy-JEPA Neuron Atlas & Recursive Generalisation Maps
(Inspired by already-clean.goodfire.com).

Strictly CPU-only (safe alongside active MPS training).

Produces:
  1. Complete 384-neuron atlas of c4_lejepa_d4 (+ pole job, - pole job, AUC, &
     exact training-time Recursive Generalisation trajectory across ep 0.5 -> 1.0 -> 2.0 -> 4.0
     for the SAME neuron index j!)
  2. Depth-wise Abstraction Hierarchy across blocks b1 -> b4 -> b7 -> b10 (how neurons
     progress from Photometry/Scale -> Global Shape -> Disc/Bulge -> Fine Structure/Anomalies).
  3. Fig 18 (assets/exp_v1/fig18_neuron_pole_gallery.png): Top 6 individual native neurons
     showing their + pole real SDSS galaxies (with 16x16 spatial activation heatmap overlays!)
     vs. - pole real SDSS galaxies.
  4. Fig 19 (assets/exp_v1/fig19_recursive_generalisation_map.png): Training-time Recursive
     Generalisation map (how individual neuron jobs evolve from ep 0.5 -> 4.0) + Depth-wise
     abstraction tier flow (b1 -> b4 -> b7 -> b10).
  5. docs/exp_v1/phase11b_neuron_atlas.json (powers Interactive Explorer 12: Searchable
     384-Neuron Browser inside exp_v1_paper.html).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from scipy.ndimage import zoom
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11b_neuron_atlas.json"
OUT_FIG18 = ROOT / "assets/exp_v1/fig18_neuron_pole_gallery.png"
OUT_FIG19 = ROOT / "assets/exp_v1/fig19_recursive_generalisation_map.png"

SEED = 20261218
N_EVAL = 512

# Curated semantic concepts grouped by abstraction tier for clean Recursive Generalisation tracking
CONCEPT_SPECS = [
    # Tier 1: Photometry & Scale
    ("Bright (low mag)", "modelMag_r", "phys_lo", "Photometry & Scale"),
    ("Faint (high mag)", "modelMag_r", "phys_hi", "Photometry & Scale"),
    ("Large Size", "petroRad_r", "phys_hi", "Photometry & Scale"),
    ("Compact Size", "petroRad_r", "phys_lo", "Photometry & Scale"),
    ("High SNR", "snr_r", "phys_hi", "Photometry & Scale"),
    # Tier 2: Global Shape / Projection
    ("Round (expAB)", "expAB_r", "phys_hi", "Global Shape"),
    ("Elongated (expAB)", "expAB_r", "phys_lo", "Global Shape"),
    ("Completely Round", "t07_rounded_a16_completely_round_fraction", "gz2", "Global Shape"),
    ("Cigar-Shaped", "t07_rounded_a18_cigar_shaped_fraction", "gz2", "Global Shape"),
    # Tier 3: Disc / Bulge / Morphology Class
    ("Smooth Elliptical", "t01_smooth_or_features_a01_smooth_fraction", "gz2", "Disc & Bulge"),
    ("Featured / Disc", "t01_smooth_or_features_a02_features_or_disk_fraction", "gz2", "Disc & Bulge"),
    ("Edge-On Disc", "t02_edgeon_a04_yes_fraction", "gz2", "Disc & Bulge"),
    ("No Bulge", "t05_bulge_prominence_a10_no_bulge_fraction", "gz2", "Disc & Bulge"),
    ("Dominant Bulge", "t05_bulge_prominence_a13_dominant_fraction", "gz2", "Disc & Bulge"),
    # Tier 4: Fine Internal Structure
    ("Spiral Arms", "t04_spiral_a08_spiral_fraction", "gz2", "Fine Structure"),
    ("Central Bar", "t03_bar_a06_bar_fraction", "gz2", "Fine Structure"),
    ("Tight Arms", "t10_arms_winding_a28_tight_fraction", "gz2", "Fine Structure"),
    ("Loose Arms", "t10_arms_winding_a30_loose_fraction", "gz2", "Fine Structure"),
    # Tier 5: Anomalies & Artefacts
    ("Merger", "t08_odd_feature_a24_merger_fraction", "gz2_rare", "Anomalies & Artefacts"),
    ("Ring", "t08_odd_feature_a19_ring_fraction", "gz2_rare", "Anomalies & Artefacts"),
    ("Dust Lane", "t08_odd_feature_a38_dust_lane_fraction", "gz2_rare", "Anomalies & Artefacts"),
    ("Star / Artefact", "t01_smooth_or_features_a03_star_or_artifact_fraction", "gz2_rare", "Anomalies & Artefacts"),
]
TIER_ORDER = [
    "Photometry & Scale",
    "Global Shape",
    "Disc & Bulge",
    "Fine Structure",
    "Anomalies & Artefacts",
]
TIER_RANK = {t: i for i, t in enumerate(TIER_ORDER)}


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


def _fast_col_aucs(X: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    pos = y_bin == 1
    n1 = int(pos.sum())
    n0 = len(y_bin) - n1
    if n1 < 8 or n0 < 8:
        return np.full(X.shape[1], 0.5, dtype=np.float32)
    ranks = np.apply_along_axis(rankdata, 0, X)
    sum_pos = ranks[pos].sum(axis=0)
    return ((sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)).astype(np.float32)


def _build_concept_masks(df: pd.DataFrame) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Return list of (name, tier, valid_mask, y_bin) for all concepts."""
    out = []
    for name, col, kind, tier in CONCEPT_SPECS:
        v = df[col].to_numpy(dtype=np.float32)
        fin = np.isfinite(v)
        if kind == "phys_hi":
            q25, q75 = np.nanpercentile(v[fin], [25, 75])
            m = fin & ((v >= q75) | (v <= q25))
            y = (v >= q75).astype(int)
        elif kind == "phys_lo":
            q25, q75 = np.nanpercentile(v[fin], [25, 75])
            m = fin & ((v <= q25) | (v >= q75))
            y = (v <= q25).astype(int)
        elif kind == "gz2":
            m = fin & ((v >= 0.65) | (v <= 0.25))
            y = (v >= 0.65).astype(int)
        else:  # gz2_rare
            hi = 0.30 if int((v >= 0.30).sum()) >= 12 else 0.15
            m = fin & ((v >= hi) | (v <= 0.03))
            y = (v >= hi).astype(int)
        out.append((name, tier, m, y))
    return out


def _score_neurons(
    X: np.ndarray, c_masks: list[tuple[str, str, np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, list[dict]]:
    """Compute (D, C) AUC matrix & per-neuron +pole / -pole primary jobs."""
    D = X.shape[1]
    C = len(c_masks)
    auc_mat = np.full((D, C), 0.5, dtype=np.float32)
    for ci, (_, _, m, y) in enumerate(c_masks):
        if int(m.sum()) < 25:
            continue
        auc_mat[:, ci] = _fast_col_aucs(X[m], y[m])

    # Positive pole: max over concepts; Negative pole: max of (1 - auc)
    pos_idx = np.argmax(auc_mat, axis=1)
    pos_auc = auc_mat[np.arange(D), pos_idx]
    neg_mat = 1.0 - auc_mat
    neg_idx = np.argmax(neg_mat, axis=1)
    neg_auc = neg_mat[np.arange(D), neg_idx]

    records = []
    for j in range(D):
        pi, ni = int(pos_idx[j]), int(neg_idx[j])
        records.append(
            {
                "neuron": j,
                "pos_job": c_masks[pi][0],
                "pos_tier": c_masks[pi][3] if False else c_masks[pi][1],
                "pos_auc": round(float(pos_auc[j]), 4),
                "neg_job": c_masks[ni][0],
                "neg_tier": c_masks[ni][1],
                "neg_auc": round(float(neg_auc[j]), 4),
                "peak_auc": round(float(max(pos_auc[j], neg_auc[j])), 4),
                "primary_tier": c_masks[pi][1] if pos_auc[j] >= neg_auc[j] else c_masks[ni][1],
                "primary_job": c_masks[pi][0] if pos_auc[j] >= neg_auc[j] else c_masks[ni][0],
            }
        )
    return auc_mat, records


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng = np.random.default_rng(SEED)
    te_sel = np.sort(39997 + rng.choice(len(ids) - 39997, size=5000, replace=False))
    te_ids = ids[te_sel]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    te_df_5k = meta.loc[te_ids].copy()

    # Load exact pretrain_v2 normalisation & 512 real SDSS FITS stamps for live token/epoch/depth tracking
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    oids_5k = te_df_5k["object_id"].to_numpy() if "object_id" in te_df_5k.columns else te_df_5k.index.to_numpy()
    raw_fits_list, norm_imgs, valid_pos = [], [], []
    for i in range(len(oids_5k)):
        fp = PROBE_DIR / f"{int(oids_5k[i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / asinh_q
        raw_fits_list.append(raw)
        norm_imgs.append(((x - norm_mean) / norm_std).astype(np.float32))
        valid_pos.append(i)
        if len(norm_imgs) >= N_EVAL:
            break

    X_img = torch.from_numpy(np.stack(norm_imgs, axis=0))
    ev_df = te_df_5k.iloc[valid_pos].copy()
    c_masks = _build_concept_masks(ev_df)
    print(f"[Phase 11B] Loaded {len(X_img)} real SDSS FITS stamps & {len(c_masks)} concept masks.")

    # =========================================================================
    # PART 1: TRAINING-TIME RECURSIVE GENERALISATION (SAME NEURON j ACROSS ep 0.5 -> 4.0)
    # =========================================================================
    epochs = [0.5, 1.0, 2.0, 4.0]
    ep_records: dict[str, list[dict]] = {}
    ep_tokens_final = None
    ep_pool_final = None
    depth_records: dict[str, list[dict]] = {}

    for ep in epochs:
        ckpt = ROOT / f"runs/exp_v1/c4_lejepa_d4/encoder_ep{ep:.1f}.pt"
        enc = load_frozen_encoder(ckpt, map_location="cpu")
        enc.eval()
        pooled_l = []
        tok_l = []
        depth_l: dict[int, list[np.ndarray]] = {1: [], 4: [], 7: [], 10: []}
        with torch.no_grad():
            for s in range(0, len(X_img), 32):
                layers = enc.layer_tokens(X_img[s : s + 32])
                t_pen = layers[-2]  # DEFAULT_LAYER = blocks[10] (B, 256, 384)
                pooled_l.append(t_pen.mean(dim=1).cpu().numpy().astype(np.float32))
                if ep == 4.0:
                    tok_l.append(t_pen.cpu().numpy().astype(np.float32))
                    for bi in depth_l:
                        depth_l[bi].append(layers[bi].mean(dim=1).cpu().numpy().astype(np.float32))
        P = np.concatenate(pooled_l, axis=0)
        _, recs = _score_neurons(P, c_masks)
        ep_records[f"ep{ep:.1f}"] = recs

        # Summarise tier counts at this epoch
        tc = {t: sum(1 for r in recs if r["primary_tier"] == t) for t in TIER_ORDER}
        med_auc = float(np.median([r["peak_auc"] for r in recs]))
        print(f"  ep{ep:.1f}: median peak AUC={med_auc:.3f} | tiers={tc}")

        if ep == 4.0:
            ep_pool_final = P
            ep_tokens_final = np.concatenate(tok_l, axis=0)  # (512, 256, 384)
            for bi, lst in depth_l.items():
                Pd = np.concatenate(lst, axis=0)
                _, drecs = _score_neurons(Pd, c_masks)
                depth_records[f"b{bi}"] = drecs
                dtc = {t: sum(1 for r in drecs if r["primary_tier"] == t) for t in TIER_ORDER}
                print(f"    depth b{bi:2d}: median peak AUC={np.median([r['peak_auc'] for r in drecs]):.3f} | tiers={dtc}")

    # Build unified 384-neuron Recursive Generalisation Atlas
    atlas = []
    n_generalised_up = 0
    n_same_tier = 0
    n_specialised_down = 0
    transitions: dict[str, int] = {}
    for j in range(384):
        r05 = ep_records["ep0.5"][j]
        r10 = ep_records["ep1.0"][j]
        r20 = ep_records["ep2.0"][j]
        r40 = ep_records["ep4.0"][j]
        t0_i = TIER_RANK[r05["primary_tier"]]
        t4_i = TIER_RANK[r40["primary_tier"]]
        if t4_i > t0_i:
            n_generalised_up += 1
            evol = "generalised_up"
        elif t4_i == t0_i:
            n_same_tier += 1
            evol = "stable_tier"
        else:
            n_specialised_down += 1
            evol = "shifted_lower"
        tk = f"{r05['primary_tier']} -> {r40['primary_tier']}"
        transitions[tk] = transitions.get(tk, 0) + 1
        atlas.append(
            {
                "neuron": j,
                "pos_job": r40["pos_job"],
                "pos_auc": r40["pos_auc"],
                "neg_job": r40["neg_job"],
                "neg_auc": r40["neg_auc"],
                "peak_auc": r40["peak_auc"],
                "tier_ep4": r40["primary_tier"],
                "evolution": evol,
                "trajectory": [
                    {"ep": 0.5, "job": r05["primary_job"], "tier": r05["primary_tier"], "auc": r05["peak_auc"]},
                    {"ep": 1.0, "job": r10["primary_job"], "tier": r10["primary_tier"], "auc": r10["peak_auc"]},
                    {"ep": 2.0, "job": r20["primary_job"], "tier": r20["primary_tier"], "auc": r20["peak_auc"]},
                    {"ep": 4.0, "job": r40["primary_job"], "tier": r40["primary_tier"], "auc": r40["peak_auc"]},
                ],
            }
        )
    print(
        f"  Recursive Generalisation (ep0.5 -> ep4.0 across 384 neurons): "
        f"Upward abstraction={n_generalised_up} ({n_generalised_up/3.84:.1f}%), "
        f"Stable tier={n_same_tier} ({n_same_tier/3.84:.1f}%), "
        f"Shifted lower={n_specialised_down} ({n_specialised_down/3.84:.1f}%)"
    )

    # =========================================================================
    # FIGURE 18: TOP 6 INDIVIDUAL NEURON POLE GALLERY (+ SPATIAL ACTIVATION MAPS!)
    # =========================================================================
    # Pick 6 diverse standout neurons (one per distinct morphological family!)
    target_families = [
        ("Featured / Disc", "Smooth Elliptical"),
        ("Edge-On Disc", "Completely Round"),
        ("Spiral Arms", "Smooth Elliptical"),
        ("Central Bar", "No Bulge"),
        ("Large Size", "Compact Size"),
        ("Merger", "Star / Artefact"),
    ]
    chosen_neurons = []
    used_n = set()
    # Score full 5k embeddings for extra-clean selection of top 6 exemplar neurons
    for fam_a, fam_b in target_families:
        cands = [
            a for a in atlas
            if a["neuron"] not in used_n
            and (a["pos_job"] in (fam_a, fam_b) or a["neg_job"] in (fam_a, fam_b))
        ]
        if not cands:
            cands = [a for a in atlas if a["neuron"] not in used_n]
        best = max(cands, key=lambda x: x["peak_auc"])
        chosen_neurons.append(best)
        used_n.add(best["neuron"])

    fig = plt.figure(figsize=(15.5, 13.0), dpi=165)
    gs = fig.add_gridspec(6, 7, width_ratios=[1.55, 1, 1, 1, 1, 1, 1], hspace=0.22, wspace=0.06)
    for row_i, ninfo in enumerate(chosen_neurons):
        j = ninfo["neuron"]
        vals = ep_pool_final[:, j]
        top_pos = np.argsort(-vals)[:3]
        top_neg = np.argsort(vals)[:3]

        # Column 0: Neuron identity card + ep0.5 -> ep4.0 recursive trajectory text
        ax_txt = fig.add_subplot(gs[row_i, 0])
        ax_txt.axis("off")
        traj_str = " → ".join(f"e{t['ep']}:{t['job'].split()[0]}" for t in ninfo["trajectory"])
        card = (
            f"Neuron #{j}\n"
            f"+ Pole: {ninfo['pos_job']}\n"
            f"   (AUC {ninfo['pos_auc']:.3f})\n"
            f"− Pole: {ninfo['neg_job']}\n"
            f"   (AUC {ninfo['neg_auc']:.3f})\n\n"
            f"Evolution (ep 0.5→4.0):\n{traj_str}"
        )
        ax_txt.text(
            0.03,
            0.50,
            card,
            va="center",
            ha="left",
            fontsize=7.6,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f4f7fa", "edgecolor": "#005b96", "lw": 1.1},
        )

        # Columns 1..3: Top-3 +Pole real SDSS galaxies WITH 16x16 spatial activation heatmap overlay!
        for k_i, gidx in enumerate(top_pos):
            ax = fig.add_subplot(gs[row_i, 1 + k_i])
            rgb = _lupton_rgb(raw_fits_list[int(gidx)])[48:208, 48:208]
            ax.imshow(rgb, origin="lower")
            # Overlay 16x16 token activation map for THIS exact neuron j!
            tmap = ep_tokens_final[int(gidx), :, j].reshape(16, 16)
            tmap_up = zoom(tmap, 16.0, order=1)[48:208, 48:208]
            t_hi = np.percentile(tmap_up, 98)
            t_lo = np.percentile(tmap_up, 55)
            norm_t = np.clip((tmap_up - t_lo) / max(t_hi - t_lo, 1e-6), 0.0, 1.0)
            ax.imshow(norm_t, origin="lower", cmap="inferno", alpha=norm_t * 0.48)
            if row_i == 0:
                ax.set_title(f"+ Pole #{k_i+1}\n(w/ spatial map)", fontsize=8.2, fontweight="bold", color="#005b96")
            ax.set_xticks([])
            ax.set_yticks([])

        # Columns 4..6: Top-3 -Pole real SDSS galaxies
        for k_i, gidx in enumerate(top_neg):
            ax = fig.add_subplot(gs[row_i, 4 + k_i])
            rgb = _lupton_rgb(raw_fits_list[int(gidx)])[48:208, 48:208]
            ax.imshow(rgb, origin="lower")
            if row_i == 0:
                ax.set_title(f"− Pole #{k_i+1}", fontsize=8.2, fontweight="bold", color="#b83227")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Phase 11B: Individual Native Neuron Poles & Spatial Activation Maps in True LeJEPA (c4_lejepa_d4)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG18.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG18, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 19: RECURSIVE GENERALISATION MAP (TRAINING EPOCHS & NETWORK DEPTH)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=170)
    plt.subplots_adjust(wspace=0.28)
    tier_colors = {
        "Photometry & Scale": "#7f8c8d",
        "Global Shape": "#2980b9",
        "Disc & Bulge": "#16a085",
        "Fine Structure": "#e67e22",
        "Anomalies & Artefacts": "#c0392b",
    }

    # Panel A: Training-Time Tier Distribution (ep 0.5 -> 1.0 -> 2.0 -> 4.0)
    ax = axes[0]
    ep_keys = ["ep0.5", "ep1.0", "ep2.0", "ep4.0"]
    bottom = np.zeros(len(ep_keys))
    x = np.arange(len(ep_keys))
    for tier in TIER_ORDER:
        counts = np.array([sum(1 for r in ep_records[ek] if r["primary_tier"] == tier) / 3.84 for ek in ep_keys])
        ax.bar(x, counts, bottom=bottom, label=tier, color=tier_colors[tier], width=0.58)
        bottom += counts
    ax.set_xticks(x)
    ax.set_xticklabels(["ep 0.5", "ep 1.0", "ep 2.0", "ep 4.0"], fontsize=9)
    ax.set_ylabel("% of All 384 Native Neurons")
    ax.set_title("A. Training-Time Recursive Generalisation\n(Same 384 Neurons Tracked ep 0.5 → 4.0)", fontweight="bold", fontsize=9.6)
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Transition Matrix (ep 0.5 Tier -> ep 4.0 Tier)
    ax = axes[1]
    tmat = np.zeros((len(TIER_ORDER), len(TIER_ORDER)), dtype=np.int32)
    for a in atlas:
        i0 = TIER_RANK[a["trajectory"][0]["tier"]]
        i4 = TIER_RANK[a["trajectory"][-1]["tier"]]
        tmat[i0, i4] += 1
    im = ax.imshow(tmat, cmap="YlGnBu", aspect="auto")
    short_t = ["Phot/Scale", "Global\nShape", "Disc &\nBulge", "Fine\nStruct", "Anom/\nArt"]
    ax.set_xticks(range(len(short_t)))
    ax.set_xticklabels(short_t, fontsize=7.8, rotation=20, ha="right")
    ax.set_yticks(range(len(short_t)))
    ax.set_yticklabels(short_t, fontsize=7.8)
    for r in range(len(TIER_ORDER)):
        for c in range(len(TIER_ORDER)):
            v = tmat[r, c]
            ax.text(c, r, str(v), ha="center", va="center", fontsize=8.2, color="white" if v > tmat.max() * 0.5 else "#111", fontweight="bold")
    ax.set_xlabel("Final Primary Job Tier (ep 4.0)")
    ax.set_ylabel("Early Primary Job Tier (ep 0.5)")
    ax.set_title(
        f"B. Neuron Job Migration Matrix\n(Up={n_generalised_up}, Stable={n_same_tier}, Down={n_specialised_down})",
        fontweight="bold",
        fontsize=9.6,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel C: Depth-Wise Compositional Abstraction (b1 -> b4 -> b7 -> b10 at ep 4.0)
    ax = axes[2]
    d_keys = ["b1", "b4", "b7", "b10"]
    bottom = np.zeros(len(d_keys))
    xd = np.arange(len(d_keys))
    for tier in TIER_ORDER:
        counts = np.array([sum(1 for r in depth_records[dk] if r["primary_tier"] == tier) / 3.84 for dk in d_keys])
        ax.bar(xd, counts, bottom=bottom, label=tier, color=tier_colors[tier], width=0.58)
        bottom += counts
    ax.set_xticks(xd)
    ax.set_xticklabels(["Block 1\n(Early)", "Block 4\n(Low-Mid)", "Block 7\n(High-Mid)", "Block 10\n(Final)"], fontsize=8.4)
    ax.set_ylabel("% of All 384 Native Neurons")
    ax.set_title("C. Depth-Wise Compositional Hierarchy\n(Abstraction Shift b1 → b10)", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 11B: Recursive Generalisation & Abstraction Flow Across Training Time and Network Depth (True LeJEPA)",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(OUT_FIG19, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "meta": {
            "encoder": "c4_lejepa_d4",
            "n_eval_galaxies": len(X_img),
            "n_neurons": 384,
            "elapsed_s": round(time.time() - t0, 1),
        },
        "evolution_summary": {
            "generalised_up": n_generalised_up,
            "stable_tier": n_same_tier,
            "shifted_lower": n_specialised_down,
        },
        "transition_matrix": {"tiers": TIER_ORDER, "counts": tmat.tolist()},
        "neurons": sorted(atlas, key=lambda x: -x["peak_auc"]),
    }
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"[Phase 11B] Saved {OUT_FIG18}, {OUT_FIG19}, & {OUT_JSON} ({OUT_JSON.stat().st_size // 1024} KB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
