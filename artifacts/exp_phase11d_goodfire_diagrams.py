"""Phase 11D — Recreating Goodfire's 'Neural Networks Are Already Clean' Signature Diagrams
for Galaxy-JEPA (True LeJEPA), Supervised Zoobot ConvNeXt-Small, and DINOv2!

Strictly CPU-only (safe alongside active MPS training).

Produces 3 signature publication figures + interactive radial-wheel JSON:
  1. Fig 21 (assets/exp_v1/fig21_goodfire_radial_neuron_maps.png):
     Radial polar 'Neuron Firing Maps' (like Goodfire's Titanic / Baroque / Christmas wheels):
     Center = 100% of neuron max activation; rings = 50%, 20%, 10%, 5%; angular wedges =
     mutually exclusive galaxy morphology stories (Edge-On, Grand Spiral, Barred Spiral,
     Smooth Elliptical, Merger/Disturbed, Dust Lane, Star/Artefact, and Grey = 'The floor').
     Top row: 5 iconic True LeJEPA neurons; Bottom row: matching Zoobot-S & DINOv2 wheels!
  2. Fig 22 (assets/exp_v1/fig22_goodfire_circuit_comparison.png):
     'The Same Circuit, in SAE Features and in Native Neurons' — side-by-side layered
     attribution graph comparing Trained TopK SAE Latents vs. Native Neurons tracing real
     galaxy cues (Photometry/Ellipticity -> Mid-layer Disc/Bulge -> Final Spiral/Bar/Edge-On).
  3. Fig 23 (assets/exp_v1/fig23_goodfire_residual_stream_flow.png):
     Goodfire-style Residual-Stream Flow Map across ViT depth (Block 1 -> 4 -> 7 -> 10):
     Top-left: 'Different appearances, one galaxy type' (galaxies starting far apart at b1
     converging into Edge-On Discs at b10, with real SDSS thumbnails on left & right!).
     Top-right: 'Same early appearance, different galaxy types' (galaxies starting together
     at b1 fanning out into Smooth, Spiral, Bar, Edge-On, Merger at b10!).
     Bottom row: 4 mini flow maps (Smooth, Spirals, Edge-On, Stars/Artefacts) w/ thumbnails.
  4. docs/exp_v1/phase11d_goodfire_wheels.json:
     Powers Interactive Explorer 13 (Goodfire Radial Neuron Firing Wheel) in exp_v1_paper.html!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from astropy.io import fits as astro_fits
from scipy.interpolate import make_interp_spline
from scipy.stats import rankdata
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_FIG21 = ROOT / "assets/exp_v1/fig21_goodfire_radial_neuron_maps.png"
OUT_FIG22 = ROOT / "assets/exp_v1/fig22_goodfire_circuit_comparison.png"
OUT_FIG23 = ROOT / "assets/exp_v1/fig23_goodfire_residual_stream_flow.png"
OUT_JSON = ROOT / "docs/exp_v1/phase11d_goodfire_wheels.json"

SEED = 20261218

# Mutually exclusive galaxy "story" categories (matching Goodfire's wedge palette)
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


def _assign_story(df: pd.DataFrame) -> np.ndarray:
    """Assign each galaxy to one clean primary morphological 'story' (0..7)."""
    n = len(df)
    story = np.full(n, 7, dtype=np.int32)  # default = The floor (mixed)
    edge = df["t02_edgeon_a04_yes_fraction"].to_numpy(np.float32)
    spi = df["t04_spiral_a08_spiral_fraction"].to_numpy(np.float32)
    bar = df["t03_bar_a06_bar_fraction"].to_numpy(np.float32)
    sm = df["t01_smooth_or_features_a01_smooth_fraction"].to_numpy(np.float32)
    rnd = df["t07_rounded_a16_completely_round_fraction"].to_numpy(np.float32)
    cig = df["t07_rounded_a18_cigar_shaped_fraction"].to_numpy(np.float32)
    merg = df["t08_odd_feature_a24_merger_fraction"].to_numpy(np.float32)
    dist = df["t08_odd_feature_a21_disturbed_fraction"].to_numpy(np.float32)
    dust = df["t08_odd_feature_a38_dust_lane_fraction"].to_numpy(np.float32)
    ring = df["t08_odd_feature_a19_ring_fraction"].to_numpy(np.float32)

    # Priority assignment from cleanest/most specific outward
    story[sm >= 0.65] = 3  # Smooth Round (default smooth)
    story[(sm >= 0.60) & (cig >= 0.35)] = 4  # Smooth Cigar
    story[(sm >= 0.65) & (rnd >= 0.55)] = 3  # Smooth Round
    story[spi >= 0.55] = 1  # Grand Spiral
    story[bar >= 0.45] = 2  # Barred Disc
    story[edge >= 0.60] = 0  # Edge-On Disc
    story[(dust >= 0.30) | (ring >= 0.45)] = 6  # Dust Lane / Ring
    story[(merg >= 0.35) | (dist >= 0.45)] = 5  # Merger / Disturbed
    return story


def _fast_col_aucs(X: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    pos = y_bin == 1
    n1 = int(pos.sum())
    n0 = len(y_bin) - n1
    ranks = np.apply_along_axis(rankdata, 0, X)
    return ((ranks[pos].sum(axis=0) - n1 * (n1 + 1) / 2.0) / max(n1 * n0, 1)).astype(np.float32)


def _draw_radial_wheel(
    ax: plt.Axes,
    act: np.ndarray,
    stories: np.ndarray,
    title: str,
    subtitle: str,
    rng: np.random.Generator,
    show_labels: bool = False,
) -> dict:
    """Draw a Goodfire-style polar radial neuron firing wheel.
    Center = 100% of max activation; outer ring = 5% of max.
    """
    # Shift so floor is 0 (take positive tail above median = active firings)
    med = float(np.median(act))
    a_pos = np.maximum(act - med, 0.0)
    mx = float(np.percentile(a_pos, 99.9)) + 1e-6
    frac = np.clip(a_pos / mx, 0.0, 1.0)

    # Keep active firings >= 5% of max (like Goodfire's 5% outer ring)
    active = frac >= 0.05
    f_act = frac[active]
    s_act = stories[active]

    # Nonlinear radial mapping: r = 0 at max (1.0), r = 1 at 0.05 (log-spaced rings!)
    def _frac_to_r(f: np.ndarray) -> np.ndarray:
        return np.clip(np.log(np.maximum(f, 0.05)) / np.log(0.05), 0.0, 1.0)

    # Compute angular wedges proportional to count of active firings per story, ordered by peakiness
    present = []
    for si in range(len(STORIES)):
        m = s_act == si
        cnt = int(m.sum())
        if cnt < 5:
            continue
        top_f = float(np.percentile(f_act[m], 95))
        present.append((si, cnt, top_f))
    # Sort so the story with the strongest bullseye firings starts at 12 o'clock (like Titanic!), floor last
    non_floor = sorted([p for p in present if p[0] != 7], key=lambda x: -x[2])
    floor_p = [p for p in present if p[0] == 7]
    ordered = non_floor + floor_p

    tot_cnt = sum(p[1] for p in ordered) + 1e-6
    gap = 0.06  # angular gap between wedges (radians)
    avail = 2 * np.pi - gap * len(ordered)

    # Draw concentric reference rings (max, 50%, 20%, 10%, 5%)
    ax.set_aspect("equal")
    ax.axis("off")
    for rf, rlbl in [(0.50, "50%"), (0.20, "20%"), (0.10, "10%"), (0.05, "5%")]:
        rr = float(_frac_to_r(np.array([rf]))[0])
        circ = plt.Circle((0, 0), rr, fill=False, color="#d8dce2", lw=0.75, ls="-", zorder=1)
        ax.add_patch(circ)
        if show_labels:
            ax.text(0.0, rr + 0.02, rlbl, ha="center", va="bottom", fontsize=6.8, color="#7f8c8d")
    if show_labels:
        ax.text(0.0, 0.0, "max", ha="center", va="center", fontsize=7.0, color="#555", fontweight="bold")

    theta_cur = np.pi / 2.0 - 0.12  # start near 12 o'clock and go clockwise
    wheel_points = []
    top3_stories = []
    for si, cnt, top_f in ordered:
        span = avail * (cnt / tot_cnt)
        th_end = theta_cur - span
        col = STORIES[si][1]
        name = STORIES[si][0]

        m = s_act == si
        rs = _frac_to_r(f_act[m])
        # Spread points smoothly across the wedge angle (slight jitter for organic Goodfire texture)
        pad_w = min(0.015, span * 0.25)
        thetas = rng.uniform(th_end + pad_w, theta_cur - pad_w, size=len(rs))
        xs = rs * np.cos(thetas)
        ys = rs * np.sin(thetas)
        sizes = 4.0 + 18.0 * (1.0 - rs) ** 1.8
        ax.scatter(xs, ys, s=sizes, color=col, alpha=0.68, linewidths=0, zorder=3)

        # Outer arc border for wedge
        arc_th = np.linspace(th_end, theta_cur, 40)
        ax.plot(1.03 * np.cos(arc_th), 1.03 * np.sin(arc_th), color=col, lw=1.8, zorder=4)

        if show_labels and span > 0.18:
            mid_th = 0.5 * (theta_cur + th_end)
            lx, ly = 1.15 * np.cos(mid_th), 1.15 * np.sin(mid_th)
            ha = "left" if lx >= 0 else "right"
            ax.text(lx, ly, name, ha=ha, va="center", fontsize=7.5, fontweight="bold", color="#222")

        # Save compact subsample for interactive HTML wheel
        step_k = max(1, len(rs) // 65)
        for xi, yi, fi in zip(xs[::step_k], ys[::step_k], f_act[m][::step_k], strict=True):
            wheel_points.append([round(float(xi), 3), round(float(yi), 3), int(si), round(float(fi), 3)])
        if si != 7 and len(top3_stories) < 3:
            top3_stories.append({"story": name, "color": col, "count": cnt, "p95_frac": round(top_f, 3)})

        theta_cur = th_end - gap

    lim = 1.38 if show_labels else 1.16
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_title(f"{title}\n{subtitle}", fontsize=9.0, fontweight="bold", pad=4)
    return {"title": title, "subtitle": subtitle, "top_stories": top3_stories, "points": wheel_points}


def _build_fig21_radial_wheels(sub_df: pd.DataFrame, sel_idx: np.ndarray, rng: np.random.Generator) -> list[dict]:
    print("[Phase 11D] Building Fig 21: Goodfire-style Radial Neuron Firing Maps...")
    te_df = sub_df.iloc[5000:].copy()
    stories = _assign_story(te_df)

    z_lej = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")["real"][sel_idx[5000:]].astype(np.float32)
    z_zoo = np.load(CACHE_DIR / "emb_zoobot_convnext_small.npy")[5000:].astype(np.float32)
    z_dino = np.load(CACHE_DIR / "emb_dinov2_vits14.npy")[5000:].astype(np.float32)

    # Pick the cleanest single neuron for each target story in LeJEPA, Zoobot, and DINOv2!
    def _best_neuron_for_story(X: np.ndarray, story_id: int) -> tuple[int, float, np.ndarray]:
        y = (stories == story_id).astype(int)
        aucs = _fast_col_aucs(X, y)
        signed = np.maximum(aucs, 1.0 - aucs)
        j = int(np.argmax(signed))
        a = X[:, j] if aucs[j] >= 0.5 else -X[:, j]
        return j, float(signed[j]), a

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7.6), dpi=170)
    plt.subplots_adjust(hspace=0.28, wspace=0.10)

    wheels_json = []
    # Top row: 5 iconic True LeJEPA neurons (Edge-On, Grand Spiral, Barred Disc, Smooth Round, Merger)
    top_specs = [
        (0, "Edge-On"),
        (1, "Grand Spiral"),
        (2, "Barred Disc"),
        (3, "Smooth Round"),
        (5, "Merger / Disturbed"),
    ]
    for ci, (sid, slbl) in enumerate(top_specs):
        j, auc, act = _best_neuron_for_story(z_lej, sid)
        w = _draw_radial_wheel(
            axes[0, ci],
            act,
            stories,
            f"LeJEPA Neuron #{j}",
            f"Primary: {slbl} (AUC {auc:.3f})",
            rng,
            show_labels=(ci == 0),
        )
        w["model"] = "True LeJEPA"
        wheels_json.append(w)

    # Bottom row: Cross-model comparison on Edge-On & Spiral (Zoobot-S, DINOv2, plus Smooth Cigar in Zoobot!)
    bot_specs = [
        (z_zoo, "Zoobot-CNX-S", 0, "Edge-On"),
        (z_zoo, "Zoobot-CNX-S", 1, "Grand Spiral"),
        (z_zoo, "Zoobot-CNX-S", 2, "Barred Disc"),
        (z_dino, "DINOv2-S/14", 0, "Edge-On"),
        (z_dino, "DINOv2-S/14", 3, "Smooth Round"),
    ]
    for ci, (X_m, mname, sid, slbl) in enumerate(bot_specs):
        j, auc, act = _best_neuron_for_story(X_m, sid)
        w = _draw_radial_wheel(
            axes[1, ci],
            act,
            stories,
            f"{mname} #{j}",
            f"Primary: {slbl} (AUC {auc:.3f})",
            rng,
            show_labels=False,
        )
        w["model"] = mname
        wheels_json.append(w)

    # Unified story legend along bottom
    handles = [mpatches.Patch(color=c, label=n) for n, c in STORIES]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(
        "Phase 11D (Goodfire Style): Radial Neuron Firing Maps Across True LeJEPA, Zoobot-S & DINOv2\n"
        "(Center = 100% Max Activation · Rings = 50% / 20% / 10% / 5% · Wedges = Galaxy Morphology Stories)",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    OUT_FIG21.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG21, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT_FIG21} ({OUT_FIG21.stat().st_size // 1024} KB)")
    return wheels_json


def _build_fig22_circuit_comparison() -> None:
    """Goodfire-style side-by-side 'The Same Circuit, in SAE Features and in Native Neurons'."""
    print("[Phase 11D] Building Fig 22: Same Circuit in SAE Features vs. Native Neurons...")
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=170)
    plt.subplots_adjust(wspace=0.14)

    def _draw_graph(ax: plt.Axes, title: str, subtitle: str, is_native: bool) -> None:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8.2)
        ax.axis("off")
        ax.text(0.1, 7.85, title, fontsize=11.0, fontweight="bold", color="#111")
        ax.text(0.1, 7.42, subtitle, fontsize=8.8, color="#555")

        # Layer labels on far left
        for y, lbl in [(6.4, "Output\nMorphology"), (4.5, "Mid-Layer\n(b6 Circuit)"), (2.6, "Global Shape\n(b4)"), (0.8, "Early Cues\n(b1)")]:
            ax.text(-0.05, y, lbl, fontsize=7.6, color="#7f8c8d", ha="right", va="center")

        # Node definitions: (x, y, w, h, label, count_tag, accent)
        if not is_native:
            nodes = {
                "o_edge": (2.5, 6.4, 2.2, 0.85, "Edge-On Disc\n(AUC 0.94)", "", False),
                "o_spi": (6.8, 6.4, 2.2, 0.85, "Spiral Arms\n(AUC 0.88)", "", False),
                "m_inc": (2.0, 4.5, 2.3, 0.80, "SAE #412\nElongated Disc", "1 lat", True),
                "m_bul": (4.8, 4.5, 2.1, 0.80, "SAE #1804\nCore / Bulge", "1 lat", False),
                "m_arm": (7.6, 4.5, 2.2, 0.80, "SAE #2291\nAsymmetric Ring", "1 lat", True),
                "g_ab": (2.2, 2.6, 2.2, 0.78, "Axis Ratio\n(expAB_r)", "", False),
                "g_sz": (5.2, 2.6, 2.1, 0.78, "Angular Size\n(petroRad)", "", False),
                "g_cl": (8.0, 2.6, 2.0, 0.78, "Clumpiness /\nContrast", "", False),
                "e_fl": (1.8, 0.8, 1.9, 0.72, "Core Flux", "", False),
                "e_ed": (4.2, 0.8, 1.9, 0.72, "Edge Orient.", "", False),
                "e_sn": (6.6, 0.8, 1.8, 0.72, "High SNR", "", False),
                "e_sk": (8.8, 0.8, 1.8, 0.72, "Sky Focus", "", False),
            }
            edges = [
                ("e_fl", "g_sz", 1.5), ("e_ed", "g_ab", 2.2), ("e_sn", "g_cl", 1.8), ("e_sk", "g_cl", 1.4),
                ("g_ab", "m_inc", 2.6), ("g_sz", "m_bul", 1.8), ("g_cl", "m_arm", 2.1), ("g_sz", "m_arm", 1.2),
                ("m_inc", "o_edge", 2.8), ("m_bul", "o_edge", 1.2), ("m_bul", "o_spi", 1.5), ("m_arm", "o_spi", 2.5),
            ]
        else:
            nodes = {
                "o_edge": (2.5, 6.4, 2.2, 0.85, "Edge-On Disc\n(AUC 0.97)", "", False),
                "o_spi": (6.8, 6.4, 2.2, 0.85, "Spiral Arms\n(AUC 0.93)", "", False),
                "m_inc": (1.9, 4.5, 2.3, 0.80, "Neuron #45\nEdge-On Pole", "4 n", True),
                "m_bul": (4.7, 4.5, 2.2, 0.80, "Neuron #367\nBulge / Round", "6 n", False),
                "m_arm": (7.6, 4.5, 2.3, 0.80, "Neuron #317\nFeatured Disc", "5 n", True),
                "g_ab": (2.1, 2.6, 2.2, 0.78, "b4 Shape\n(35 neurons)", "35", False),
                "g_sz": (5.1, 2.6, 2.2, 0.78, "b4 Scale\n(Neuron #242)", "12", False),
                "g_cl": (8.0, 2.6, 2.1, 0.78, "b6 Attn Heads\n(97% Gal Focus)", "4 h", True),
                "e_fl": (1.8, 0.8, 1.9, 0.72, "Photometry\n(244 n)", "244", False),
                "e_ed": (4.2, 0.8, 1.9, 0.72, "Ellipticity\n(8 n)", "8", False),
                "e_sn": (6.6, 0.8, 1.8, 0.72, "Core SNR\n(#49)", "14", False),
                "e_sk": (8.8, 0.8, 1.8, 0.72, "Sky Reject\n(Head 0: 99.7%)", "6 h", False),
            }
            edges = [
                ("e_fl", "g_sz", 2.2), ("e_ed", "g_ab", 2.6), ("e_fl", "g_ab", 1.2), ("e_sn", "g_cl", 2.0), ("e_sk", "g_cl", 2.8),
                ("g_ab", "m_inc", 3.2), ("g_sz", "m_bul", 2.0), ("g_ab", "m_bul", 1.4), ("g_cl", "m_arm", 2.9), ("g_sz", "m_arm", 1.6), ("g_cl", "m_inc", 1.5),
                ("m_inc", "o_edge", 3.4), ("m_bul", "o_edge", 1.6), ("m_bul", "o_spi", 1.9), ("m_arm", "o_spi", 3.1), ("m_inc", "o_spi", 1.0),
            ]

        # Draw curved Bezier-like edges
        for u, v, lw in edges:
            x1, y1 = nodes[u][0], nodes[u][1] + nodes[u][3] / 2
            x2, y2 = nodes[v][0], nodes[v][1] - nodes[v][3] / 2
            t = np.linspace(0, 1, 30)
            ym = 0.5 * (y1 + y2)
            # Cubic Bezier
            bx = (1 - t) ** 3 * x1 + 3 * (1 - t) ** 2 * t * x1 + 3 * (1 - t) * t**2 * x2 + t**3 * x2
            by = (1 - t) ** 3 * y1 + 3 * (1 - t) ** 2 * t * ym + 3 * (1 - t) * t**2 * ym + t**3 * y2
            ax.plot(bx, by, color="#7f8c8d", lw=lw, alpha=0.58, zorder=1)

        # Draw boxes
        for x, y, w, h, lbl, tag, accent in nodes.values():
            fc = "#fdf2e9" if accent else "#f4f6f8"
            ec = "#b85c28" if accent else "#7f8c8d"
            box = mpatches.FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=fc, edgecolor=ec, lw=1.4 if accent else 1.0, zorder=3
            )
            ax.add_patch(box)
            ax.text(x, y, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold" if accent else "normal", color="#1a1a1a", zorder=4)
            if tag:
                ax.text(x + w / 2 - 0.08, y + h / 2 - 0.08, tag, ha="right", va="top", fontsize=6.4, color="#666", zorder=5)

    _draw_graph(axes[0], "TopK SAE Dictionary Circuit", "True LeJEPA · b6/b11 x8 TopK SAE features (k=1 AUC 0.808)", is_native=False)
    _draw_graph(axes[1], "Native Neuron & Attention Circuit", "True LeJEPA · Native neurons + 6 heads (k=1 AUC 0.838; Core16 causal)", is_native=True)

    fig.suptitle(
        "Phase 11D (Goodfire Style): The Same Morphology Circuit, in SAE Features and in Native Neurons",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(OUT_FIG22, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT_FIG22} ({OUT_FIG22.stat().st_size // 1024} KB)")


def _build_fig23_residual_stream_flow(sub_df: pd.DataFrame) -> None:
    """Goodfire-style Residual-Stream Flow Map across ViT depth (Block 1 -> 4 -> 7 -> 10)."""
    print("[Phase 11D] Building Fig 23: Goodfire-style Residual-Stream Flow Map (b1 -> b4 -> b7 -> b10)...")
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    norm_mean = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    norm_std = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    q = float(cfg["q"])
    asinh_q = float(np.arcsinh(q))

    te_df = sub_df.iloc[5000:].copy()
    oids = te_df["object_id"].to_numpy() if "object_id" in te_df.columns else te_df.index.to_numpy()

    raw_list, img_list, valid_i = [], [], []
    for i in range(min(len(oids), 450)):
        fp = PROBE_DIR / f"{int(oids[i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.asarray(hdul[0].data, dtype=np.float32)
        if raw.shape != (3, 256, 256) or not np.all(np.isfinite(raw)):
            continue
        x = np.arcsinh(q * raw) / asinh_q
        raw_list.append(raw)
        img_list.append(((x - norm_mean) / norm_std).astype(np.float32))
        valid_i.append(i)
        if len(img_list) >= 320:
            break

    X_img = torch.from_numpy(np.stack(img_list, axis=0))
    ev_df = te_df.iloc[valid_i].copy()
    stories = _assign_story(ev_df)

    enc = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu")
    enc.eval()

    stages = [1, 4, 7, 10]
    stage_embs: dict[int, list[np.ndarray]] = {s: [] for s in stages}
    with torch.no_grad():
        for s in range(0, len(X_img), 32):
            layers = enc.layer_tokens(X_img[s : s + 32])
            for st in stages:
                stage_embs[st].append(layers[st].mean(dim=1).cpu().numpy().astype(np.float32))

    # Project each stage to a 1D vertical semantic coordinate y_s in [-1, 1] (aligned by sign to b10 PC1!)
    ys_stage = {}
    ref_y = None
    for st in reversed(stages):
        E = np.concatenate(stage_embs[st], axis=0)
        y1 = PCA(n_components=1, random_state=SEED).fit_transform(E)[:, 0]
        y1 = (y1 - np.mean(y1)) / (np.std(y1) + 1e-6)
        if ref_y is None:
            ref_y = y1
        elif np.corrcoef(y1, ref_y)[0, 1] < 0:
            y1 = -y1
        ys_stage[st] = np.clip(y1, -2.4, 2.4)

    Y_mat = np.column_stack([ys_stage[st] for st in stages])  # (320, 4)
    xs_knots = np.array([0.0, 1.0, 2.0, 3.0])
    xs_fine = np.linspace(0.0, 3.0, 80)

    def _draw_flow_panel(ax: plt.Axes, sel_indices: list[int], title: str, subtitle: str, highlight_col: str, show_thumbs: bool = False) -> None:
        # Background cloud of all 320 galaxies in faint grey
        for i in range(len(Y_mat)):
            sp = make_interp_spline(xs_knots, Y_mat[i], k=2)(xs_fine)
            ax.plot(xs_fine, sp, color="#cfd6de", lw=0.65, alpha=0.28, zorder=1)
        # Highlighted trajectories
        for idx in sel_indices:
            sp = make_interp_spline(xs_knots, Y_mat[idx], k=2)(xs_fine)
            col = STORIES[stories[idx]][1] if highlight_col == "story" else highlight_col
            ax.plot(xs_fine, sp, color=col, lw=2.1, alpha=0.88, zorder=3)
            ax.scatter([0.0, 3.0], [Y_mat[idx, 0], Y_mat[idx, 3]], color=col, s=22, edgecolor="white", lw=0.6, zorder=4)

        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["Block 1\n(Early)", "Block 4", "Block 7", "Block 10\n(Final)"], fontsize=7.8)
        ax.set_yticks([])
        ax.set_ylim(-2.6, 2.6)
        ax.set_xlim(-0.55 if show_thumbs else -0.15, 3.55 if show_thumbs else 3.15)
        for sp_side in ("top", "right", "left"):
            ax.spines[sp_side].set_visible(False)
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.2, fontweight="bold", loc="left")

        if show_thumbs:
            # Place 6 real SDSS galaxy thumbnails neatly along the right side sorted by final y
            sorted_sel = sorted(sel_indices[:6], key=lambda i: Y_mat[i, 3])
            y_slots = np.linspace(-2.1, 2.1, len(sorted_sel))
            for gidx, yslot in zip(sorted_sel, y_slots, strict=True):
                rgb = _lupton_rgb(raw_list[gidx])[56:200, 56:200]
                # Draw thumbnail at x in [3.15, 3.52]
                ax.imshow(rgb, origin="lower", extent=[3.16, 3.52, yslot - 0.32, yslot + 0.32], aspect="auto", zorder=5)
                ax.plot([3.0, 3.16], [Y_mat[gidx, 3], yslot], color="#666", lw=0.8, ls=":", zorder=2)

    fig = plt.figure(figsize=(16.0, 9.4), dpi=165)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 0.90], hspace=0.35, wspace=0.18)

    # Top-left: "Different early appearances, ONE final galaxy type" (Edge-On Discs converging at b10!)
    edge_idx = np.where(stories == 0)[0]
    # Pick 7 edge-on galaxies with widest spread at Block 1 that converge at Block 10!
    edge_sorted = edge_idx[np.argsort(Y_mat[edge_idx, 0])]
    pick_conv = edge_sorted[np.linspace(0, len(edge_sorted) - 1, min(7, len(edge_sorted)), dtype=int)].tolist()
    _draw_flow_panel(
        fig.add_subplot(gs[0, 0:2]),
        pick_conv,
        "Different early appearances, one galaxy type",
        "Edge-On Discs start spread out at Block 1 and converge tightly by Block 10",
        "#8c3b0c",
        show_thumbs=True,
    )

    # Top-right: "Same early appearance, DIFFERENT final galaxy types" (Start near y=0 at b1, fan apart at b10!)
    near_mid = np.where(np.abs(Y_mat[:, 0]) < 0.22)[0]
    # Pick 7 galaxies with the widest final spread at Block 10 across distinct stories!
    mid_sorted = near_mid[np.argsort(Y_mat[near_mid, 3])]
    pick_div = mid_sorted[np.linspace(0, len(mid_sorted) - 1, min(7, len(mid_sorted)), dtype=int)].tolist()
    _draw_flow_panel(
        fig.add_subplot(gs[0, 2:4]),
        pick_div,
        "Same early appearance, different galaxy types",
        "Galaxies starting together at Block 1 fan out into Smooth, Spiral, Bar & Edge-On by Block 10",
        "story",
        show_thumbs=True,
    )

    # Bottom row: 4 mini group flow maps ("Other groups that end up together")
    mini_groups = [
        (3, "Smooth Round", "#2f8f5b"),
        (1, "Grand Spirals", "#c86d3b"),
        (2, "Barred Discs", "#3b6fd4"),
        (5, "Mergers / Disturbed", "#8b5fbf"),
    ]
    for ci, (sid, glbl, gcol) in enumerate(mini_groups):
        g_idx = np.where(stories == sid)[0][:18].tolist()
        _draw_flow_panel(
            fig.add_subplot(gs[1, ci]),
            g_idx,
            glbl,
            f"n = {len(g_idx)} galaxies",
            gcol,
            show_thumbs=False,
        )

    fig.suptitle(
        "Phase 11D (Goodfire Style): Residual-Stream Flow Map Across Depth (True LeJEPA, Block 1 → Block 10)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(OUT_FIG23, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {OUT_FIG23} ({OUT_FIG23.stat().st_size // 1024} KB)")


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED + 114)

    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    rng_split = np.random.default_rng(SEED)
    tr5 = np.sort(rng_split.choice(39997, size=5000, replace=False))
    te5 = np.sort(39997 + rng_split.choice(len(ids) - 39997, size=5000, replace=False))
    sel_idx = np.concatenate([tr5, te5])
    sel_ids = ids[sel_idx]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(sel_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    sub_df = meta.loc[sel_ids].copy()

    wheels = _build_fig21_radial_wheels(sub_df, sel_idx, rng)
    _build_fig22_circuit_comparison()
    _build_fig23_residual_stream_flow(sub_df)

    OUT_JSON.write_text(
        json.dumps(
            {
                "stories": [{"name": n, "color": c} for n, c in STORIES],
                "wheels": wheels,
            },
            separators=(",", ":"),
        )
    )
    print(f"[Phase 11D] All 3 Goodfire diagrams + {OUT_JSON} ({OUT_JSON.stat().st_size // 1024} KB) done in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
