"""Phase 11F — True Full-Corpus (34,828-Galaxy) Goodfire Recursive Generalisation & Neuron Microscope.

Fixes two real flaws identified in Phase 11B:
  1. Searches the FULL 34,828-galaxy held-out test set (o1_embeddings.npz, Pearson r=1.000000
     with live enc.encode) instead of only 512 galaxies, yielding true extremal (+pole / -pole)
     and mid-band (50%, 20%, 10%) exemplars with both 'all' and 'clean (no star/artefact)' views.
  2. Implements Goodfire's ACTUAL firing-spectrum recursive generalisation (broadening of
     galaxy morphology stories from 100-50% -> 50-20% -> 20-10% -> 10-5% -> floor, plus
     cliff detection) rather than confusing it with epoch-to-epoch training development.

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase11f_goodfire_microscope.json
"""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11f_goodfire_microscope.json"

# 8 mutually exclusive galaxy morphology stories (Goodfire-style story taxonomy)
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
    """Assign each galaxy in df to a mutually exclusive morphology story index 0..7.
    Uses raw GZ2 vote fractions with proper conditional gating on t06_odd."""
    n = len(df)
    s = np.full(n, 7, dtype=np.int32)  # default: The floor (ambiguous / mixed)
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

    # Clean, mutually exclusive astrophysical hierarchy (general -> specific overrides)
    s[(smooth >= 0.60) & (rnd >= 0.50)] = 3                          # Smooth Round
    s[(smooth >= 0.55) & (cigar >= 0.35)] = 4                        # Smooth Cigar
    s[(feat >= 0.45) & (spiral >= 0.55)] = 1                         # Grand Spiral
    s[(feat >= 0.45) & (bar >= 0.45) & (edge < 0.40)] = 2            # Barred Disc
    s[(feat >= 0.40) & (edge >= 0.60)] = 0                           # Edge-On Disc
    s[(odd >= 0.35) & ((ring >= 0.35) | (dust >= 0.35))] = 6         # Dust Lane / Ring (gated on odd!)
    s[(odd >= 0.35) & (merger >= 0.35)] = 5                          # Merger / Disturbed (gated on odd!)
    return s


def _encode_thumb(oid: int, size: int = 96) -> str | None:
    fp = PROBE_DIR / f"{int(oid)}.fits"
    if not fp.exists():
        return None
    with astro_fits.open(fp, memmap=False) as hdul:
        raw = np.asarray(hdul[0].data, dtype=np.float32)
    if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
        return None
    rgb = _lupton_rgb(raw)[44:212, 44:212]  # 168x168 galaxy-centred crop
    u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)
    im = Image.fromarray(u8).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=84, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids_all = z["ids"]
    emb_all = z["real"].astype(np.float32)

    # Full held-out test split (34,828 real SDSS galaxies!)
    te_ids = ids_all[39997:]
    E = emb_all[39997:]  # (34828, 384)
    N = len(te_ids)
    print(f"[Phase 11F] Loaded FULL held-out test set: N = {N:,} real SDSS galaxies.")

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(te_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df = meta.loc[te_ids].copy()
    oids = df["object_id"].to_numpy() if "object_id" in df.columns else df.index.to_numpy()

    stories = _assign_stories(df)
    star_frac = df["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy()
    clean_mask = star_frac < 0.15

    # Standardise activations across all 34,828 test galaxies
    mu = E.mean(axis=0, keepdims=True)
    sd = E.std(axis=0, keepdims=True) + 1e-6
    Ez = (E - mu) / sd

    # Pick 12 showcase neurons spanning diverse morphologies (Edge-On, Spiral, Bar, Smooth Round,
    # Smooth Cigar, Merger, Large/Compact, Bulge) with highest full-34k AUCs!
    story_names = [st[0] for st in STORIES]
    showcase_specs = [
        ("Edge-On Disc", 0),
        ("Grand Spiral", 1),
        ("Barred Disc", 2),
        ("Smooth Round", 3),
        ("Smooth Cigar", 4),
        ("Merger / Disturbed", 5),
        ("Dust Lane / Ring", 6),
    ]
    chosen_neurons: list[tuple[int, int, str, float]] = []  # (neuron_idx, sign, story_name, auc)
    used = set()
    for sname, sidx in showcase_specs:
        y = (stories == sidx).astype(np.int32)
        best_j, best_sign, best_auc = 0, 1, 0.5
        for j in range(384):
            if j in used:
                continue
            auc = float(roc_auc_score(y, Ez[:, j]))
            sgn = 1
            if auc < 0.5:
                auc = 1.0 - auc
                sgn = -1
            if auc > best_auc:
                best_auc, best_j, best_sign = auc, j, sgn
        used.add(best_j)
        chosen_neurons.append((best_j, best_sign, sname, best_auc))
        print(f"  Showcase Neuron #{best_j:3d} ({'+' if best_sign > 0 else '-'}): {sname:20s} | 34k AUC = {best_auc:.4f}")

    # Add 5 more high-AUC standout neurons (e.g. #45, #185, #242, #317, #19 if not already included)
    for extra_j in [19, 45, 185, 242, 317]:
        if extra_j in used:
            continue
        best_s, best_sgn, best_auc = 0, 1, 0.5
        for sidx in range(7):
            y = (stories == sidx).astype(np.int32)
            auc = float(roc_auc_score(y, Ez[:, extra_j]))
            sgn = 1
            if auc < 0.5:
                auc = 1.0 - auc
                sgn = -1
            if auc > best_auc:
                best_auc, best_s, best_sgn = auc, sidx, sgn
        used.add(extra_j)
        chosen_neurons.append((extra_j, best_sgn, story_names[best_s], best_auc))

    rng = np.random.default_rng(20261219)
    needed_indices: set[int] = set()
    microscope_neurons = []

    for j, sgn, primary_story, primary_auc in chosen_neurons:
        act = Ez[:, j] * sgn  # oriented so + is the primary story
        # Shift to non-negative firing above 50th percentile (median = 0, max = p99.95)
        med = float(np.median(act))
        pos_act = np.maximum(act - med, 0.0)
        pmax = float(np.percentile(pos_act, 99.95)) + 1e-6
        frac = np.clip(pos_act / pmax, 0.0, 1.0)

        # 1. TRUE Goodfire Firing-Spectrum Recursive Generalisation across 5 bands:
        #    [50-100%], [20-50%], [10-20%], [5-10%], [floor <5%]
        bands_def = [
            ("50–100% (Core)", 0.50, 1.01),
            ("20–50% (Near)", 0.20, 0.50),
            ("10–20% (Mid)", 0.10, 0.20),
            ("5–10% (Broad)", 0.05, 0.10),
            ("<5% (Floor)", 0.00, 0.05),
        ]
        spectrum = []
        band_exemplars = {}
        for bname, lo, hi in bands_def:
            mask = (frac >= lo) & (frac < hi) & clean_mask
            cnt = int(mask.sum())
            counts_by_story = [int((mask & (stories == si)).sum()) for si in range(8)]
            non_floor = sum(counts_by_story[:7])
            floor_pct = round(100.0 * counts_by_story[7] / max(cnt, 1), 1)
            # Shannon entropy over the 7 non-floor stories (measures semantic broadening!)
            p_nf = np.array(counts_by_story[:7], dtype=np.float64)
            p_nf = p_nf / max(p_nf.sum(), 1.0)
            p_nz = p_nf[p_nf > 0]
            entropy = float(-np.sum(p_nz * np.log2(p_nz))) if len(p_nz) else 0.0
            top_story_idx = int(np.argmax(counts_by_story[:7])) if non_floor > 0 else 7
            top_story_pct = round(100.0 * counts_by_story[top_story_idx] / max(cnt, 1), 1)
            spectrum.append(
                {
                    "band": bname,
                    "count": cnt,
                    "story_pcts": [round(100.0 * c / max(cnt, 1), 1) for c in counts_by_story],
                    "floor_pct": floor_pct,
                    "entropy_bits": round(entropy, 2),
                    "dominant_story": story_names[top_story_idx],
                    "dominant_pct": top_story_pct,
                }
            )
            # Pick 4 representative galaxies from this firing band (clean)
            idx_band = np.where(mask)[0]
            if len(idx_band) > 0:
                # Pick closest to band midpoint (or highest for core)
                if lo >= 0.50:
                    pick = idx_band[np.argsort(-act[idx_band])[:6]].tolist()
                else:
                    mid = 0.5 * (lo + hi)
                    pick = idx_band[np.argsort(np.abs(frac[idx_band] - mid))[:4]].tolist()
                band_exemplars[bname] = [[int(g), round(float(act[g]), 2), round(float(frac[g]), 3)] for g in pick]
                needed_indices.update(pick)
            else:
                band_exemplars[bname] = []

        # Cliff detection (Goodfire criterion: does floor_pct jump sharply above 50% before 5%?)
        core_floor = spectrum[0]["floor_pct"]
        broad_floor = spectrum[3]["floor_pct"]
        has_cliff = (broad_floor - core_floor) > 25.0 and spectrum[1]["floor_pct"] < 20.0
        cliff_note = (
            f"Cliff between 20% and 5% (floor {core_floor:.0f}% → {broad_floor:.0f}%)"
            if has_cliff
            else f"Gradual broadening down to 5% (entropy {spectrum[0]['entropy_bits']} → {spectrum[3]['entropy_bits']} bits)"
        )

        # 2. Top-6 +pole (clean & all) and Top-6 -pole (clean & all) from ALL 34,828 test galaxies
        all_pos = np.argsort(-act)[:6].tolist()
        all_neg = np.argsort(act)[:6].tolist()
        clean_idx = np.where(clean_mask)[0]
        clean_pos = clean_idx[np.argsort(-act[clean_idx])[:6]].tolist()
        clean_neg = clean_idx[np.argsort(act[clean_idx])[:6]].tolist()
        needed_indices.update(all_pos + all_neg + clean_pos + clean_neg)

        # 3. Interactive Goodfire Radial Wheel points (with real galaxy index so hovering ANY dot
        #    can display its real morphology, votes, and thumbnail!)
        strong_idx = np.where(frac >= 0.05)[0]
        # Order stories by 95th-percentile firing fraction (strongest wedge at 12 o'clock)
        story_order = sorted(
            range(7),
            key=lambda si: float(np.percentile(frac[strong_idx[stories[strong_idx] == si]], 95))
            if np.any(stories[strong_idx] == si)
            else 0.0,
            reverse=True,
        ) + [7]
        counts_s = [int(np.sum(stories[strong_idx] == si)) for si in story_order]
        total_s = max(sum(counts_s), 1)
        # Allocate angular spans proportional to sqrt(count) so small wedges remain legible
        weights = [max(0.06, np.sqrt(c / total_s)) for c in counts_s]
        w_sum = sum(weights)
        spans = [2 * np.pi * w / w_sum for w in weights]

        wheel_pts = []
        theta = np.pi / 2.0  # start at 12 o'clock, go clockwise
        for si, span in zip(story_order, spans):
            si_idx = strong_idx[stories[strong_idx] == si]
            if len(si_idx) == 0:
                theta -= span
                continue
            # Sample up to 95 points per wedge (prioritising top 12 highest-firing + random)
            if len(si_idx) > 95:
                top12 = si_idx[np.argsort(-frac[si_idx])[:12]]
                rest = np.setdiff1d(si_idx, top12)
                samp = np.concatenate([top12, rng.choice(rest, size=83, replace=False)])
            else:
                samp = si_idx
            pad = min(0.03, span * 0.14)
            # Mark top-2 galaxies of each wedge for thumbnail encoding so hovering them shows real photos!
            top2_w = si_idx[np.argsort(-frac[si_idx])[:2]].tolist()
            needed_indices.update(top2_w)
            for g in samp:
                f = float(frac[g])
                # Log-radius mapping: 1.0 -> 0.0, 0.5 -> 0.23, 0.2 -> 0.54, 0.1 -> 0.77, 0.05 -> 1.0
                r = float(np.clip(-np.log10(max(f, 0.05)) / (-np.log10(0.05)), 0.0, 1.0))
                ang = theta - pad - float(rng.uniform(0.0, max(1e-4, span - 2 * pad)))
                x = round(r * float(np.cos(ang)), 3)
                y = round(r * float(np.sin(ang)), 3)
                wheel_pts.append([x, y, int(si), round(f, 3), int(g)])
            theta -= span

        microscope_neurons.append(
            {
                "neuron": int(j),
                "sign": int(sgn),
                "primary_story": primary_story,
                "primary_auc_34k": round(float(primary_auc), 4),
                "cliff_note": cliff_note,
                "spectrum": spectrum,
                "band_exemplars": band_exemplars,
                "top_pos_clean": [[int(g), round(float(act[g]), 2)] for g in clean_pos],
                "top_neg_clean": [[int(g), round(float(act[g]), 2)] for g in clean_neg],
                "top_pos_all": [[int(g), round(float(act[g]), 2)] for g in all_pos],
                "top_neg_all": [[int(g), round(float(act[g]), 2)] for g in all_neg],
                "wheel_points": wheel_pts,
            }
        )

    # Encode crisp 96x96 WebP thumbnails + full GZ2 & SDSS physical metadata for all referenced galaxies
    print(f"[Phase 11F] Encoding {len(needed_indices)} real SDSS galaxy thumbnails + metadata...")
    galaxies = {}
    for g in sorted(needed_indices):
        oid = int(oids[g])
        b64 = _encode_thumb(oid, size=96)
        if b64 is None:
            continue
        row = df.iloc[g]
        galaxies[str(g)] = {
            "oid": str(oid),
            "story": int(stories[g]),
            "img": b64,
            "smooth": round(float(row.get("t01_smooth_or_features_a01_smooth_fraction", 0) or 0), 2),
            "edge_on": round(float(row.get("t02_edgeon_a04_yes_fraction", 0) or 0), 2),
            "bar": round(float(row.get("t03_bar_a06_bar_fraction", 0) or 0), 2),
            "spiral": round(float(row.get("t04_spiral_a08_spiral_fraction", 0) or 0), 2),
            "round": round(float(row.get("t07_rounded_a16_completely_round_fraction", 0) or 0), 2),
            "merger": round(float(row.get("t08_odd_feature_a24_merger_fraction", 0) or 0), 2),
            "star_art": round(float(row.get("t01_smooth_or_features_a03_star_or_artifact_fraction", 0) or 0), 2),
            "mag_r": round(float(row.get("modelMag_r", 0) or 0), 2),
            "petro_r": round(float(row.get("petroRad_r", 0) or 0), 2),
            "expAB_r": round(float(row.get("expAB_r", 0) or 0), 2),
        }

    out = {
        "n_corpus_searched": int(N),
        "stories": [{"name": n, "color": c} for n, c in STORIES],
        "neurons": microscope_neurons,
        "galaxies": galaxies,
    }
    OUT_JSON.write_text(json.dumps(out, separators=(",", ":")))
    print(
        f"[Phase 11F] Done in {time.time() - t0:.1f}s -> {OUT_JSON} "
        f"({OUT_JSON.stat().st_size / 1024:.1f} KB, {len(galaxies)} galaxies with full metadata)"
    )


if __name__ == "__main__":
    main()
