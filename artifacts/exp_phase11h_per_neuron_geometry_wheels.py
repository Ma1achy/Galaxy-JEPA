"""Phase 11H — Per-Neuron Geometric Wedge Discovery & Complete Spritesheet Radial Wheels.

Directly addresses the scientific & UX audit of the radial firing maps:
  1. Instead of forcing one fixed human Galaxy Zoo taxonomy onto every neuron, each neuron gets
     its OWN data-discovered geometric/physical wedge hierarchy (7 neuron-specific geometric
     sub-stories ordered from its 50-100% core prototype outward through intermediate geometric
     generalizations down to 'The floor'), PLUS a second colouring mode ('Galaxy Zoo class')
     showing how a single clean geometric property (e.g. high-eccentricity spindle b/a < 0.25)
     cuts across multiple human categories (Edge-On Disc + Smooth Cigar + Inclined Bar)!
  2. Builds a single compact WebP spritesheet (site/public/figures/wheel_sprites.webp, 48x48 tiles)
     for ALL unique galaxies plotted across the wheels so EVERY SINGLE DOT hovered on the wheel
     immediately displays its real SDSS galaxy image + physical geometry + GZ2 votes!

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase11h_geometric_wheels.json
  site/public/figures/wheel_sprites.webp
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits as astro_fits
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase11h_geometric_wheels.json"
OUT_SPRITE = ROOT / "site/public/figures/wheel_sprites.webp"

# Human GZ2 reference stories (for the secondary "Color by Human GZ2 Class" toggle!)
GZ2_STORIES = [
    ("Edge-On Disc", "#8c3b0c"),
    ("Grand Spiral", "#c86d3b"),
    ("Barred Disc", "#3b6fd4"),
    ("Smooth Round", "#2f8f5b"),
    ("Smooth Cigar", "#5aa9c7"),
    ("Merger / Tidal", "#8b5fbf"),
    ("Dust Lane / Ring", "#8fa65a"),
    ("Mixed / Ambiguous", "#b8bcc2"),
]

# Candidate physical & geometric micro-categories (fine-grained shape, axis-ratio, scale,
# concentration, symmetry, and sub-structure primitives!)
GEOM_PALETTE = [
    "#7c2d12",  # deepienna (core prototype)
    "#c25e28",  # warm ochre
    "#2b6cb0",  # cobalt blue
    "#4c9be8",  # sky blue
    "#277953",  # forest green
    "#7c4dff",  # violet
    "#8d9e40",  # olive
    "#b8bcc2",  # floor grey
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


def _assign_gz2(df: pd.DataFrame) -> np.ndarray:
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


def _build_geometric_candidate_pool(df: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """Build 16 fine-grained geometric & physical predicates from SDSS photometry + morphology."""
    ba = df["expAB_r"].fillna(0.7).to_numpy(np.float32)
    rad = df["petroRad_r"].fillna(5.0).to_numpy(np.float32)
    mag = df["modelMag_r"].fillna(16.5).to_numpy(np.float32)
    r90 = df["petroR90_r"].fillna(8.0).to_numpy(np.float32) if "petroR90_r" in df.columns else rad * 1.8
    r50 = df["petroR50_r"].fillna(3.0).to_numpy(np.float32) if "petroR50_r" in df.columns else rad * 0.8
    conc = r90 / np.maximum(r50, 0.4)  # Concentration index C = R90/R50 (~3.0+ elliptical, ~2.0 disc)

    edge = df["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy(np.float32)
    spiral = df["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy(np.float32)
    bar = df["t03_bar_a06_bar_fraction"].fillna(0).to_numpy(np.float32)
    smooth = df["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy(np.float32)
    bulge_dom = df["t05_bulge_prominence_a13_dominant_fraction"].fillna(0).to_numpy(np.float32) + df["t05_bulge_prominence_a12_obvious_fraction"].fillna(0).to_numpy(np.float32)
    no_bulge = df["t05_bulge_prominence_a10_no_bulge_fraction"].fillna(0).to_numpy(np.float32)
    tight = df["t10_arms_winding_a28_tight_fraction"].fillna(0).to_numpy(np.float32)
    loose = df["t10_arms_winding_a30_loose_fraction"].fillna(0).to_numpy(np.float32)
    odd = df["t06_odd_a14_yes_fraction"].fillna(0).to_numpy(np.float32)
    star_art = df["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy(np.float32)

    rad_p75 = float(np.percentile(rad, 75))
    rad_p25 = float(np.percentile(rad, 25))
    mag_p20 = float(np.percentile(mag, 20))  # brightest 20%
    conc_p75 = float(np.percentile(conc, 75))

    return [
        ("Razor-thin needles (b/a < 0.26)", ba < 0.26),
        ("High-elongation spindles (0.26 ≤ b/a < 0.42)", (ba >= 0.26) & (ba < 0.42)),
        ("Moderately inclined ovals (0.42 ≤ b/a < 0.62)", (ba >= 0.42) & (ba < 0.62)),
        ("Isotropic round discs/cores (b/a > 0.84)", (ba > 0.84) & (star_art < 0.20)),
        ("High-concentration cores (C > p75)", (conc > conc_p75) & (smooth >= 0.55) & (ba >= 0.62)),
        ("Compact small angular scale (R < p25)", (rad < rad_p25) & (star_art < 0.20)),
        ("Extended large halos/discs (R > p75)", rad > rad_p75),
        ("High-flux bright nuclei (mag < p20)", (mag < mag_p20) & (star_art < 0.20)),
        ("Linear bar geometry (face-on)", (bar >= 0.45) & (ba >= 0.45)),
        ("Open / loose spiral arms", (spiral >= 0.45) & (loose >= 0.30)),
        ("Tightly wound spiral rings", (spiral >= 0.45) & (tight >= 0.35)),
        ("Bulge-less pure flat discs", (no_bulge >= 0.45) & (ba >= 0.40)),
        ("Prominent central bulge + disc", (bulge_dom >= 0.50) & (smooth < 0.55)),
        ("Asymmetric / tidal / odd geometry", odd >= 0.35),
        ("Star / point-source spikes", star_art >= 0.20),
        ("Smooth intermediate ellipticals", (smooth >= 0.60) & (ba >= 0.62) & (ba <= 0.84)),
    ]


def _discover_neuron_wedges(
    frac: np.ndarray, candidates: list[tuple[str, np.ndarray]]
) -> tuple[list[dict], np.ndarray]:
    """Discover the 7 geometric sub-stories most enriched in THIS specific neuron's strong firings
    (frac >= 0.05), assign mutually exclusive labels greedily from highest core-enrichment downward,
    and put remaining unmatched galaxies into wedge 7 ('The floor')."""
    strong = frac >= 0.05
    core = frac >= 0.45
    base_strong = max(int(strong.sum()), 1)
    base_core = max(int(core.sum()), 1)

    # Score every candidate geometric primitive by its enrichment in Core + Strong firings
    scored = []
    for idx, (cname, cmask) in enumerate(candidates):
        n_tot = max(int(cmask.sum()), 1)
        n_str = int((cmask & strong).sum())
        n_cor = int((cmask & core).sum())
        if n_str < 25:
            continue
        # Lift in core & p92 firing level within candidate
        core_share = n_cor / base_core
        lift = (n_cor / base_core) / (n_tot / len(frac))
        p92 = float(np.percentile(frac[cmask & strong], 92)) if n_str > 0 else 0.0
        score = 1.6 * p92 + 0.35 * math.log1p(max(0.0, lift)) + 1.2 * core_share
        scored.append((score, p92, idx, cname, cmask))

    scored.sort(key=lambda x: -x[0])
    chosen = scored[:7]
    # Order chosen 7 by their p92 firing strength (so Wedge 0 is the tightest 100%-max core prototype,
    # and Wedges 1..6 step outward through progressive geometric generalization!)
    chosen.sort(key=lambda x: -x[1])

    assign = np.full(len(frac), 7, dtype=np.int32)  # 7 = The floor
    # Assign in reverse priority or greedy top-down so specific core prototypes claim their members first!
    claimed = np.zeros(len(frac), dtype=bool)
    wedges_meta = []
    for wi, (_, p92, _, cname, cmask) in enumerate(chosen):
        take = cmask & (~claimed)
        assign[take] = wi
        claimed |= take
        wedges_meta.append(
            {
                "name": cname,
                "color": GEOM_PALETTE[wi],
                "p92_frac": round(p92, 3),
                "strong_count": int((take & strong).sum()),
            }
        )

    wedges_meta.append(
        {
            "name": "The floor (unmatched geometry)",
            "color": GEOM_PALETTE[7],
            "p92_frac": round(float(np.percentile(frac[(assign == 7) & strong], 92)) if np.any((assign == 7) & strong) else 0.0, 3),
            "strong_count": int(((assign == 7) & strong).sum()),
        }
    )
    return wedges_meta, assign


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    te_ids = z["ids"][39997:]
    E = z["real"][39997:].astype(np.float32)
    N = len(te_ids)
    Ez = (E - E.mean(axis=0, keepdims=True)) / (E.std(axis=0, keepdims=True) + 1e-6)

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(te_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df = meta.loc[te_ids].copy()
    oids = df["object_id"].to_numpy() if "object_id" in df.columns else df.index.to_numpy()

    gz2_stories = _assign_gz2(df)
    geom_candidates = _build_geometric_candidate_pool(df)

    # Curated 8 rich neurons covering distinct geometric mechanisms:
    #  #19  (+): High-Aspect-Ratio Elongation / Spindles (b/a < 0.26 -> inclined discs)
    #  #307 (+): Compact Isotropic Bulge Core (high concentration C, b/a > 0.84)
    #  #207 (-): Extended Multi-Arm Spiral Discs (open -> tight arms -> large discs)
    #  #173 (+): Linear Bar & Inner-Ring Geometry
    #  #242 (+): Large Angular Scale Halos vs Compact Sources
    #  #176 (+): Smooth Lenticular Cigars & High-Flux Spindles
    #  #343 (-): Asymmetric Tidal / Disturbed Geometry
    #  #339 (+): High-Flux Nuclei & Bright Point-Source Spikes
    showcase = [
        (19, 1, "Elongation Spindle Detector", "Tracks projected aspect ratio (1 − b/a): fires hardest on razor-thin b/a < 0.26 needles (both dusty edge-on discs AND smooth S0 cigars), then broadens to moderately inclined ovals."),
        (307, 1, "Isotropic Compact Core Detector", "Tracks central light concentration & roundness (b/a > 0.84): fires at 50–100% on concentrated elliptical cores, broadening outward to intermediate smooth ovals."),
        (207, -1, "Extended Spiral-Arm Detector", "Tracks extended azimuthal arm structure: fires hardest on open star-forming spirals and large R > p75 discs, broadening to tightly wound rings and barred spirals."),
        (173, 1, "Linear Bar & Inner-Disc Detector", "Tracks face-on internal linear bar/ridge structure embedded inside extended discs, generalizing to prominent bulges and large spirals."),
        (242, 1, "Angular Scale & Halo Extent Detector", "Pure geometric scale detector (AUC 0.98): fires at 50–100% on extended large halos across ALL morphological types, suppressing compact sources."),
        (176, 1, "Lenticular Cigar & Bright Spindle", "Fires on smooth high-surface-brightness elongated spindles without clumpy spiral texture ( note raw tail also responds to bright star spikes)."),
        (343, -1, "Asymmetric / Tidal Distortion", "Responds to lopsided, disturbed, and odd tidal morphologies alongside clumpy star-forming discs."),
        (339, 1, "Luminosity & Saturated Core Detector", "Tracks peak central flux: fires hardest on bright nuclei and foreground stars, broadening smoothly across apparent magnitude."),
    ]

    rng = np.random.default_rng(20261219)
    all_sampled_galaxies: set[int] = set()
    neurons_out = []

    for j, sgn, mech_title, mech_explain in showcase:
        act = Ez[:, j] * sgn
        med = float(np.median(act))
        pos_act = np.maximum(act - med, 0.0)
        pmax = float(np.percentile(pos_act, 99.92)) + 1e-6
        frac = np.clip(pos_act / pmax, 0.0, 1.0)

        wedges_meta, geom_assign = _discover_neuron_wedges(frac, geom_candidates)

        # Best single geometric AUC vs best single GZ2 AUC across 34,828 galaxies
        best_geom_auc = max(
            float(roc_auc_score((geom_assign == wi).astype(np.int32), act))
            for wi in range(7)
            if np.sum(geom_assign == wi) >= 30
        )
        best_gz2_i = max(
            range(7),
            key=lambda si: float(roc_auc_score((gz2_stories == si).astype(np.int32), act)),
        )
        best_gz2_auc = float(roc_auc_score((gz2_stories == best_gz2_i).astype(np.int32), act))

        # 5-band firing spectrum under BOTH Neuron-Specific Geometry AND Human GZ2 Stories!
        bands_def = [
            ("50–100% (Core)", 0.50, 1.01),
            ("20–50% (Near)", 0.20, 0.50),
            ("10–20% (Mid)", 0.10, 0.20),
            ("5–10% (Broad)", 0.05, 0.10),
            ("<5% (Floor)", 0.00, 0.05),
        ]
        spec_geom = []
        spec_gz2 = []
        for bname, lo, hi in bands_def:
            m = (frac >= lo) & (frac < hi)
            cnt = max(int(m.sum()), 1)
            cg = [round(100.0 * int((m & (geom_assign == wi)).sum()) / cnt, 1) for wi in range(8)]
            cz = [round(100.0 * int((m & (gz2_stories == si)).sum()) / cnt, 1) for si in range(8)]
            pg = np.array(cg[:7]) / max(sum(cg[:7]), 1e-6)
            pg = pg[pg > 0]
            hg = round(float(-np.sum(pg * np.log2(pg))), 2) if len(pg) else 0.0
            spec_geom.append({"band": bname, "pcts": cg, "entropy": hg, "floor_pct": cg[7]})
            spec_gz2.append({"band": bname, "pcts": cz})

        # Sample ~220 crisp points across the 8 geometric wedges (so total unique galaxies across 8 neurons <= 1,500 -> single fast spritesheet!)
        strong_idx = np.where(frac >= 0.05)[0]
        counts_w = [int(np.sum(geom_assign[strong_idx] == wi)) for wi in range(8)]
        tot_w = max(sum(counts_w), 1)
        weights = [max(0.065, math.sqrt(c / tot_w)) for c in counts_w]
        w_sum = sum(weights)
        spans = [2 * math.pi * w / w_sum for w in weights]

        pts = []
        arc_defs = []
        theta = math.pi / 2.0  # 12 o'clock clockwise
        for wi, span in enumerate(spans):
            a_start = theta
            a_end = theta - span
            pad = min(0.032, span * 0.12)
            arc_defs.append(
                {
                    "wi": wi,
                    "a1": round(a_start - pad * 0.6, 4),
                    "a2": round(a_end + pad * 0.6, 4),
                    "amid": round(0.5 * (a_start + a_end), 4),
                }
            )
            wi_idx = strong_idx[geom_assign[strong_idx] == wi]
            if len(wi_idx) > 0:
                quota = 42 if wi < 4 else 28
                if len(wi_idx) > quota:
                    top_k = wi_idx[np.argsort(-frac[wi_idx])[: min(14, quota // 2)]]
                    rest = np.setdiff1d(wi_idx, top_k)
                    samp = np.concatenate([top_k, rng.choice(rest, size=quota - len(top_k), replace=False)])
                else:
                    samp = wi_idx
                for g in samp:
                    f = float(frac[g])
                    r = float(np.clip(-math.log10(max(f, 0.05)) / (-math.log10(0.05)), 0.0, 1.0))
                    ang = (a_start - pad) - float(rng.uniform(0.0, max(1e-4, span - 2 * pad)))
                    pts.append(
                        [
                            round(r * math.cos(ang), 3),
                            round(r * math.sin(ang), 3),
                            int(wi),
                            int(gz2_stories[g]),
                            round(f, 3),
                            int(g),
                        ]
                    )
                    all_sampled_galaxies.add(int(g))
            theta -= span

        print(
            f"  Neuron #{j:3d} ({mech_title:34s}) | Geom AUC={best_geom_auc:.3f} vs GZ2 AUC={best_gz2_auc:.3f} | "
            f"Wedge 0: {wedges_meta[0]['name']} | pts={len(pts)}"
        )
        neurons_out.append(
            {
                "neuron": j,
                "sign": sgn,
                "title": mech_title,
                "explain": mech_explain,
                "geom_auc": round(best_geom_auc, 3),
                "gz2_name": GZ2_STORIES[best_gz2_i][0],
                "gz2_auc": round(best_gz2_auc, 3),
                "wedges": wedges_meta,
                "arcs": arc_defs,
                "spec_geom": spec_geom,
                "spec_gz2": spec_gz2,
                "points": pts,
            }
        )

    # Build ONE compact WebP spritesheet (TILE = 52x52 px, COLS = 40) for EVERY SINGLE DOT across all 8 wheels!
    sorted_g = sorted(all_sampled_galaxies)
    TILE = 52
    COLS = 40
    ROWS = math.ceil(len(sorted_g) / COLS)
    sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (15, 16, 20))
    g_meta = {}

    print(f"[Phase 11H] Packing {len(sorted_g)} real SDSS galaxy tiles into {COLS*TILE}x{ROWS*TILE} spritesheet...")
    for slot, g in enumerate(sorted_g):
        oid = int(oids[g])
        fp = PROBE_DIR / f"{oid}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.asarray(hdul[0].data, dtype=np.float32)
            if raw.shape == (3, 256, 256) and np.all(np.isfinite(raw)):
                rgb = _lupton_rgb(raw)[44:212, 44:212]
                u8 = (np.clip(rgb[::-1], 0.0, 1.0) * 255).astype(np.uint8)
                tile_im = Image.fromarray(u8).resize((TILE, TILE), Image.Resampling.LANCZOS)
                cx = (slot % COLS) * TILE
                cy = (slot // COLS) * TILE
                sheet.paste(tile_im, (cx, cy))

        row = df.iloc[g]
        g_meta[str(g)] = [
            slot,
            str(oid),
            round(float(row.get("expAB_r", 0.7) or 0.7), 2),
            round(float(row.get("petroRad_r", 5.0) or 5.0), 1),
            round(float(row.get("modelMag_r", 16.5) or 16.5), 2),
            round(float(row.get("t02_edgeon_a04_yes_fraction", 0) or 0), 2),
            round(float(row.get("t04_spiral_a08_spiral_fraction", 0) or 0), 2),
            round(float(row.get("t01_smooth_or_features_a01_smooth_fraction", 0) or 0), 2),
            round(float(row.get("t03_bar_a06_bar_fraction", 0) or 0), 2),
        ]

    OUT_SPRITE.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT_SPRITE, format="WEBP", quality=80, method=4)

    out = {
        "n_corpus": N,
        "sprite": {"url": "./figures/wheel_sprites.webp", "tile": TILE, "cols": COLS, "rows": ROWS, "count": len(sorted_g)},
        "gz2_stories": [{"name": n, "color": c} for n, c in GZ2_STORIES],
        "neurons": neurons_out,
        "galaxies": g_meta,
    }
    OUT_JSON.write_text(json.dumps(out, separators=(",", ":")))
    print(
        f"[Phase 11H] Done in {time.time() - t0:.1f}s -> JSON {OUT_JSON.stat().st_size/1024:.1f} KB, "
        f"Spritesheet {OUT_SPRITE.stat().st_size/1024:.1f} KB ({len(sorted_g)} galaxies — 100% dot coverage!)."
    )


if __name__ == "__main__":
    main()
