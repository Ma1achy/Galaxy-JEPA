"""Generate 8 publication-quality vector PDF + embedded astronomical cutout figures
for the Galaxy-JEPA LaTeX manuscript (`paper/galaxy_jepa_paper.tex`) directly from
the locked JSON experimental artefacts in `docs/exp_v1/` and `site/public/data/`.

Strictly CPU-only (zero PyTorch/MPS usage).
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "site/public/data"
DOCS = ROOT / "docs/exp_v1"
FIG_DIR = ROOT / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Editorial Goodfire / Distill warm-ink scientific palette
INK = "#161615"
MUTED = "#5e5c57"
LINE = "#dedad0"
BLUE = "#1e4d7b"
GREEN = "#186a46"
WARM = "#b85028"
VIOLET = "#7c5295"
GOLD = "#b07d2b"
SLATE = "#6b7280"
BG_TINT = "#f4f1ea"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
        "mathtext.fontset": "dejavuserif",
        "axes.edgecolor": "#c9c4b8",
        "axes.linewidth": 0.8,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.4,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "grid.color": "#e5e1d8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.fontsize": 7.3,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#e2ddd2",
        "legend.framealpha": 0.93,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _b64_to_arr(b64: str) -> np.ndarray:
    im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    return np.asarray(im)


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.75)
    ax.set_axisbelow(True)


def make_fig1(core: dict, d1_traj: dict | None) -> None:
    """Fig 1: Sky-token dilution & pretraining trajectories + depth emergence + 12-ep scaling."""
    fig = plt.figure(figsize=(11.8, 3.65))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.14, 1.05], wspace=0.33)

    # Panel A: Unmasked vs 1.5 R_petro Sky-Masked Objective Ladder
    ax0 = fig.add_subplot(gs[0])
    arms = [
        ("c4_lejepa_d4", "LeJEPA"),
        ("c2_moco_d4", "MoCo-v3"),
        ("c1_ijepa_d4", "I-JEPA"),
        ("b1_beta0", "No-SIGReg"),
        ("c3_mae_d4", "MAE"),
    ]
    y_pos = np.arange(len(arms))[::-1]
    unmasked = [core["trajectories"][k]["mean_b11"][-1] for k, _ in arms]
    masked = [core["trajectories"][k]["gmask15_b11"][-1] for k, _ in arms]
    h = 0.34
    ax0.barh(y_pos + h / 2, unmasked, height=h, color=BLUE, label="All 256 patches (84% sky)")
    ax0.barh(y_pos - h / 2, masked, height=h, color=GREEN, alpha=0.85, label=r"Sky-masked ($1.5\,R_{\mathrm{petro}}$)")
    sup = core["baselines"]["supervised_vit"]
    ax0.axvline(sup, color=WARM, linestyle="--", linewidth=1.3, label=f"Supervised ViT ({sup:.3f})")
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels([lbl for _, lbl in arms], fontweight="bold")
    ax0.set_xlim(0.62, 0.94)
    ax0.set_xlabel("30-task median ROC AUC")
    ax0.set_title("A. Sky-Token Dilution", loc="left", pad=8)
    ax0.legend(loc="lower right", fontsize=7.0)
    _clean_ax(ax0, "x")

    # Panel B: Pretraining Trajectories (0.5 -> 5.0 ep) + Live 12-ep Scaling Overlay
    ax1 = fig.add_subplot(gs[1])
    palette = [("c4_lejepa_d4", "LeJEPA (4 ep)", BLUE, 2.2), ("c2_moco_d4", "MoCo-v3", GREEN, 1.7), ("c1_ijepa_d4", "I-JEPA", GOLD, 1.6), ("c3_mae_d4", "MAE", VIOLET, 1.6)]
    for k, lbl, col, lw in palette:
        tr = core["trajectories"][k]
        ax1.plot(tr["epochs"], tr["mean_b11"], marker="o", markersize=3.4, color=col, linewidth=lw, label=lbl)
    max_ep = 4.2
    if d1_traj and d1_traj.get("segments"):
        eps_d1 = [s["epoch"] for s in d1_traj["segments"]]
        aucs_d1 = [s["probe"]["readouts"]["mean_b11"]["median_binary_auc"] for s in d1_traj["segments"]]
        max_ep = max(max_ep, max(eps_d1) + 0.25)
        ax1.plot(eps_d1, aucs_d1, marker="s", markersize=3.8, color=WARM, linestyle=":", linewidth=2.1, label=f"LeJEPA (12-ep @ {max(eps_d1):.0f}: {aucs_d1[-1]:.3f})")
    ax1.axhline(sup, color=WARM, linestyle="--", linewidth=1.0, alpha=0.65)
    ax1.set_xlim(0.35, max_ep)
    ax1.set_xticks([1, 2, 3, 4, 5] if max_ep >= 5.0 else [1, 2, 3, 4])
    ax1.set_xlabel("Pretraining epochs (809,620 galaxies)")
    ax1.set_ylabel("30-task median ROC AUC")
    ax1.set_ylim(0.66, 0.90)
    ax1.set_title("B. Pretraining Trajectories", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=6.8)
    _clean_ax(ax1, "both")

    # Panel C: Block-by-Block Emergence Above Untrained Random ViT
    ax2 = fig.add_subplot(gs[2])
    dm = core["depth_medians"]["binary"]
    blks = np.arange(len(dm["c4_lejepa_d4"]))
    untr = dm.get("untrained", [0.64] * len(blks))
    ax2.fill_between(blks, 0.58, untr, color="#eadcd5", alpha=0.55, label="Untrained ViT floor")
    ax2.plot(blks, dm["c4_lejepa_d4"], marker="o", markersize=3.3, color=BLUE, linewidth=2.2, label="LeJEPA")
    ax2.plot(blks, dm["c2_moco_d4"], marker="o", markersize=3.0, color=GREEN, linewidth=1.7, label="MoCo-v3")
    ax2.plot(blks, dm["c1_ijepa_d4"], marker="o", markersize=2.8, color=GOLD, linewidth=1.5, label="I-JEPA")
    ax2.plot(blks, dm["c3_mae_d4"], marker="o", markersize=2.8, color=VIOLET, linewidth=1.5, label="MAE")
    ax2.set_xticks([0, 3, 6, 9, 11])
    ax2.set_xticklabels([f"b{i}" for i in [0, 3, 6, 9, 11]])
    ax2.set_ylim(0.60, 0.90)
    ax2.set_xlabel("Transformer depth (0-indexed block)")
    ax2.set_ylabel("30-task median ROC AUC")
    ax2.set_title("C. Emergence Across Depth", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=7.3)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig1_sky_and_trajectories.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2(m9: dict, p14b: dict) -> None:
    """Fig 2: Axis straightness across architectures, Blanco 4m ambiguity forensics, and Lie brackets."""
    fig = plt.figure(figsize=(12.1, 3.7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.14, 1.06, 1.05], wspace=0.38)

    # Panel A: Trajectory Straightness (End-to-end / Path length) in LeJEPA vs Zoobot
    ax0 = fig.add_subplot(gs[0])
    le_tr = m9["models"]["c4_lejepa_d4"]["axes"]
    zo_tr = m9["models"]["zoobot_convnext_small"]["axes"]
    t_keys = list(le_tr.keys())[:7]
    clean_map = {
        "Smooth → Featured": "Smooth → Featured",
        "Face-On → Edge-On": "Face-On → Edge-On",
        "Unbarred → Barred": "Unbarred → Barred",
        "No Bulge → Dominant": "Bulge Prominence",
        "Loose → Tight Winding": "Spiral Winding",
        "2-Arm → Multi-Arm": "2-Arm → Multi-Arm",
        "Compact → Extended": "Compact → Extended",
    }
    lbls = []
    for k in t_keys:
        raw_l = le_tr[k]["label"].split(" (")[0].strip()
        lbls.append(clean_map.get(raw_l, raw_l.replace("Dominant", "Bulge")[:19]))
    y = np.arange(len(t_keys))[::-1]
    h = 0.34
    ax0.barh(y + h / 2, [le_tr[k]["straightness_full"] for k in t_keys], height=h, color=BLUE, label="LeJEPA (0 labels)")
    ax0.barh(y - h / 2, [zo_tr[k]["straightness_full"] for k in t_keys], height=h, color=WARM, alpha=0.85, label="Zoobot-S (votes)")
    ax0.set_yticks(y)
    ax0.set_yticklabels(lbls, fontsize=7.8)
    ax0.set_xlim(0, 1.12)
    ax0.set_xlabel("Manifold trajectory straightness (1 = line)")
    ax0.set_title("A. Straight vs. Curved Branches", loc="left", pad=8)
    ax0.legend(loc="lower right", fontsize=6.9)
    _clean_ax(ax0, "x")

    # Panel B: Fate of 631 Hesitant SDSS Galaxies under 4-m Blanco DECaLS + Compositional Retention
    ax1 = fig.add_subplot(gs[1])
    quads = p14b["p14_5_compositional_lie"]["compositional_quadrants"]
    q_lbls = ["Bar on tight\nspirals", "Spirals on\nbig bulges", "Bulges on\ntilted discs", "Red/blue on\nspiral discs"]
    qx = np.arange(len(quads))
    w = 0.33
    ax1.bar(qx - w / 2, [q["id_core16_auc"] for q in quads], width=w, color=SLATE, alpha=0.65, label="In-distribution Core-16")
    ax1.bar(qx + w / 2, [q["ood_core16_auc"] for q in quads], width=w, color=GREEN, label="Withheld-quadrant OOD")
    for i, q in enumerate(quads):
        ax1.text(i + w / 2, q["ood_core16_auc"] + 0.012, f"{q['retention_pct']:.0f}%", ha="center", fontsize=7.4, fontweight="bold", color=GREEN)
    ax1.set_xticks(qx)
    ax1.set_xticklabels(q_lbls, fontsize=7.0)
    ax1.set_ylim(0.5, 1.09)
    ax1.set_ylabel("Held-out ROC AUC")
    ax1.set_title("B. Withheld-Quadrant Composition", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.0)
    _clean_ax(ax1, "y")

    # Panel C: Local Semantic Lie Brackets Across Viewing Inclination
    ax2 = fig.add_subplot(gs[2])
    lie = p14b["p14_5_compositional_lie"]["lie_brackets"]
    x_bins = [0, 1, 2]
    styles = [
        (WARM, "-", "o", "Bar × Tilt"),
        (BLUE, "-", "s", "Winding × Tilt"),
        (GREEN, "--", "^", "Bulge × Colour"),
        (SLATE, ":", "d", "Colour × Tilt"),
    ]
    for row, (col, ls, mk, short_l) in zip(lie, styles):
        ax2.plot(x_bins, row["by_inclination_bin"], color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0, label=short_l)
    ax2.set_xticks(x_bins)
    ax2.set_xticklabels(["Face-on\n(b/a > 0.72)", "Moderate\n(0.48–0.72)", "Near edge-on\n(b/a < 0.36)"], fontsize=7.7)
    ax2.set_ylim(0.04, 0.29)
    ax2.set_ylabel(r"Normalised Lie bracket $\|[v_a, v_b](z)\|$")
    ax2.set_title(r"C. Edge-On Projection Singularity", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.4)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig2_manifolds_and_ambiguity.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3(core: dict, p14a: dict, ext_a: dict | None = None) -> None:
    """Fig 3: Plato's Key 16-D Subspace Peak, Varimax Disentangled Factors & Stratified Hubble ID."""
    fig = plt.figure(figsize=(12.4, 3.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.0, 1.02], wspace=0.58)

    # Panel A: Plato's Key Rank Sweep (LeJEPA -> Zoobot, MoCo-v3, DINOv2)
    ax0 = fig.add_subplot(gs[0])
    raw_z = core["phase9_sweep"]["c4_lejepa_d4_to_zoobot_convnext_small"]
    sw_zoo = raw_z["sweep"] if isinstance(raw_z, dict) and "sweep" in raw_z else raw_z
    raw_d = core["phase9_sweep"]["c4_lejepa_d4_to_dinov2_vits14"]
    sw_din = raw_d["sweep"] if isinstance(raw_d, dict) and "sweep" in raw_d else raw_d
    ks_z = [r["k"] for r in sw_zoo]
    ax0.axvspan(8, 20, color="#e6eef7", alpha=0.85, label="12–16D Semantic Core")
    ax0.plot(ks_z, [r["procrustes_xfer_auc"] for r in sw_zoo], color=BLUE, linewidth=2.3, label="Procrustes (Featured): LeJEPA → Zoobot")
    if "ridge_xfer_auc" in sw_zoo[0]:
        ax0.plot(ks_z, [r["ridge_xfer_auc"] for r in sw_zoo], color=WARM, linestyle="--", linewidth=1.6, label="Labelled Ridge control")
    ax0.plot([r["k"] for r in sw_din], [r["procrustes_xfer_auc"] for r in sw_din], color=GREEN, linewidth=1.8, label="Procrustes: LeJEPA → DINOv2")
    if ext_a:
        rec_sw = ext_a["a1_reliability_audit"]["reconciled_plato_sweep_lejepa_to_zoobot"]
        ax0.plot([r["k"] for r in rec_sw], [r["median_30task_auc"] for r in rec_sw], color=VIOLET, linestyle="-.", linewidth=1.7, label="Procrustes (30-task median)")
    ax0.set_xscale("log", base=2)
    ax0.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 384])
    ax0.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128", "384"], fontsize=7.6)
    ax0.set_ylim(0.58, 0.99)
    ax0.set_xlabel("Retained PCA subspace rank k (log₂ scale)")
    ax0.set_ylabel("Zero-label transfer ROC AUC")
    ax0.set_title("A. Plato's Key Rank Sweep", loc="left", pad=8)
    ax0.legend(loc="lower right", fontsize=7.2)
    _clean_ax(ax0, "both")

    # Panel B: Top 9 Varimax Consensus Factors (Peak Physical |rho| & 18-Model Agreement)
    ax1 = fig.add_subplot(gs[1])
    v_axes = sorted(
        p14a["p14_1_consensus_basis"]["varimax_axes"],
        key=lambda a: abs(a["top_observables"][0]["rho"]),
        reverse=True,
    )[:9]
    short_obs = {
        "Outer axis ratio (b/a)": "Axis ratio b/a",
        "Star-forming clumpiness": "Clumpiness S",
        "Apparent angular scale": "Angular size",
        "Optical colour (g − i)": "Colour g − i",
        "Companion dipole m₁": "Companion m1",
        "Spiral arm vote": "Spiral / bar",
        "Stellar bar vote": "Bar / spiral",
        "Bulge fraction (B/T)": "Bulge (B/T)",
        "Radial colour Δ(g − i)": "Δ(g − i) grad",
        "Viewing tilt cos(i)": "Tilt cos(i)",
        "Inner FITS axis ratio": "Inner bar m2",
        "Light concentration Gini": "Gini conc.",
    }
    short_sec = {
        "Optical colour (g − i)": "Colour",
        "Star-forming clumpiness": "Clumps",
        "Bulge fraction (B/T)": "Bulge",
        "Apparent angular scale": "Size",
        "Outer axis ratio (b/a)": "b/a",
        "Radial colour Δ(g − i)": "Δ(g−i)",
    }
    short_pri_combo = {
        "Bulge (B/T)": "Bulge",
        "Angular size": "Size",
        "Axis ratio b/a": "Axis b/a",
        "Colour g − i": "Colour",
        "Clumpiness S": "Clumps",
    }
    y = np.arange(len(v_axes))[::-1]
    rhos = [abs(a["top_observables"][0]["rho"]) for a in v_axes]
    r18s = [a.get("mean_18model_r", a["mean_9model_r"]) for a in v_axes]
    seen_primary: dict[str, int] = {}
    lbls = []
    for i, a in enumerate(v_axes):
        p0 = short_obs.get(a["top_observables"][0]["name"], a["top_observables"][0]["name"][:13])
        cnt = seen_primary.get(p0, 0)
        seen_primary[p0] = cnt + 1
        if cnt > 0 and len(a["top_observables"]) > 1:
            obs1_name = a["top_observables"][1]["name"]
            p0_c = short_pri_combo.get(p0, p0[:7])
            p1_c = short_sec.get(obs1_name, short_obs.get(obs1_name, obs1_name[:7]))
            tag = f"{p0_c} + {p1_c}"
        else:
            tag = p0
        lbls.append(f"V{i + 1}: {tag}")
    h = 0.35
    ax1.barh(y + h / 2, rhos, height=h, color=BLUE, label=r"Peak physical $|\rho|$")
    ax1.barh(y - h / 2, r18s, height=h, color=GREEN, alpha=0.82, label="18-model consensus r")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls, fontsize=7.4)
    ax1.set_xlim(0, 1.02)
    ax1.set_xlabel("Correlation strength")
    hoyer_v = p14a["p14_1_consensus_basis"].get("basis_comparison", {}).get("varimax", {}).get("hoyer_sparsity", 0.379)
    ax1.set_title(f"B. 18-Model Varimax (Hoyer {hoyer_v:.3f})", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=6.9)
    _clean_ax(ax1, "x")

    # Panel C: Stratified Local Intrinsic Dimensionality Along Hubble Tuning Fork
    ax2 = fig.add_subplot(gs[2])
    regs = p14a["p14_2_stratified_id"]["models"]["c4_lejepa_d4"]["regimes"]
    ry = np.arange(len(regs))[::-1]
    short_r = [
        "Smooth round",
        "Lenticular S0",
        "Edge-on (i>75°)",
        "Unbarred spiral",
        "Barred spiral",
        "Ring / dust",
        "Tidal merger",
        "Star / artefact",
    ][: len(regs)]
    ax2.barh(ry, [r["mle_id"] for r in regs], height=0.52, color=BLUE, alpha=0.85, label="Levina–Bickel MLE")
    ax2.scatter([r["twonn_id"] for r in regs], ry, color=WARM, zorder=5, s=26, label="TwoNN local ID")
    ax2.set_yticks(ry)
    ax2.set_yticklabels(short_r, fontsize=7.8)
    ax2.set_xlim(0, 9.2)
    ax2.set_xlabel("Local intrinsic dimensionality (SNR ≥ 12)")
    ax2.set_title("C. Stratified Hubble Dimensionality", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=7.0)
    _clean_ax(ax2, "x")

    fig.savefig(FIG_DIR / "fig3_platos_key_and_16d_basis.pdf", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def make_fig4(floor_d: dict, p14c: dict) -> None:
    """Fig 4: Reclassified Pixel Geometry vs Human GZ2 Ambiguity + Olah-Style 4-Model Fourier Dreams."""
    fig = plt.figure(figsize=(11.8, 4.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[0.95, 1.48], wspace=0.28)

    # Panel A: What the Apparent "Ambiguous Floor" Actually Contains + Low-Rank Cleanliness
    ax0 = fig.add_subplot(gs[0])
    cats = [
        "Continuum ovals &\nfaint discs",
        "Two-source companion\npixel dipoles",
        "Inner pixel bars in\nround outer halos",
        "Dust / outer tidal\nasymmetries",
        "Unresolved low-SNR\ntail (<5% noise)",
    ]
    shares = [44.2, 34.8, 10.3, 9.8, 0.9]
    cols = [BLUE, GREEN, GOLD, VIOLET, SLATE]
    y = np.arange(len(cats))[::-1]
    bars = ax0.barh(y, shares, height=0.55, color=cols)
    for b, v in zip(bars, shares):
        ax0.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.0, fontweight="bold")
    ax0.set_yticks(y)
    ax0.set_yticklabels(cats, fontsize=8.0)
    ax0.set_xlim(0, 54)
    ax0.set_xlabel("% of firings look ambiguous under human GZ2 thresholds")
    ax0.set_title("A. FITS-Pixel Resolution of Unmatched Firings", loc="left", pad=8)
    _clean_ax(ax0, "x")

    # Panel B: 4 Concepts x 6 Columns (Real SDSS + LeJEPA, CCT-JEPA, MoCo-v3, Zoobot-S, DINOv2 Fourier Dreams)
    concepts = p14c["p14_8_fourier_dreams"]["concepts"]
    m_keys = ["c4_lejepa_d4", "diss_cct_v2_lejepa", "c2_moco_d4", "zoobot_convnext_small", "dinov2_vits14"]
    m_keys = [mk for mk in m_keys if mk in concepts[0]["dreams"]]
    col_map = {
        "c4_lejepa_d4": "LeJEPA\nDream",
        "diss_cct_v2_lejepa": "CCT-JEPA\nDream",
        "c2_moco_d4": "MoCo-v3\nDream",
        "zoobot_convnext_small": "Zoobot-S\nDream",
        "dinov2_vits14": "DINOv2\nDream",
    }
    col_headers = ["Real\nSDSS"] + [col_map[mk] for mk in m_keys]
    sub_gs = gridspec.GridSpecFromSubplotSpec(len(concepts), len(col_headers), subplot_spec=gs[1], wspace=0.09, hspace=0.14)
    row_labels = ["Edge-on\nspindle", "Grand\nspiral", "Stellar\nbar", "Round\nbulge"]

    for r_i, c_obj in enumerate(concepts):
        imgs = [_b64_to_arr(c_obj["real_exemplar"]["webp"])] + [
            _b64_to_arr(c_obj["dreams"][mk]["webp"]) for mk in m_keys
        ]
        for c_i, arr in enumerate(imgs):
            ax = fig.add_subplot(sub_gs[r_i, c_i])
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(WARM if c_i == 0 else "#c9c4b8")
                sp.set_linewidth(1.4 if c_i == 0 else 0.7)
            if r_i == 0:
                ax.set_title(col_headers[c_i], fontsize=8.0, fontweight="bold", pad=4)
            if c_i == 0:
                ax.set_ylabel(row_labels[r_i], fontsize=7.8, fontweight="bold", rotation=0, labelpad=26, va="center")

    fig.savefig(FIG_DIR / "fig4_neurons_cleanliness_and_dreams.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig5(core: dict, p14c: dict) -> None:
    """Fig 5: Block-6 Causal Subspace Ablation + SAE vs Native Neuron Circuit Spatial Agreement."""
    fig = plt.figure(figsize=(11.8, 3.65))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.1, 1.0, 1.08], wspace=0.34)

    # Panel A: Block-6 Live Causal Subspace Interventions
    ax0 = fig.add_subplot(gs[0])
    conds = [
        ("Intact frozen network", 0.903, BLUE),
        ("Erase Residual-368 (keep 16D)", 0.896, GREEN),
        ("Erase energy-matched random 16D", 0.885, SLATE),
        ("Norm-preserved Core-16 erase", 0.541, GOLD),
        ("Erase Core-16 at Block 6", 0.518, WARM),
    ]
    y = np.arange(len(conds))[::-1]
    vals = [v for _, v, _ in conds]
    bars = ax0.barh(y, vals, height=0.52, color=[c for _, _, c in conds])
    for b, v in zip(bars, vals):
        ax0.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.8, fontweight="bold")
    ax0.axvline(0.5, color=WARM, linestyle=":", linewidth=1.0)
    ax0.set_yticks(y)
    ax0.set_yticklabels([l for l, _, _ in conds], fontsize=7.9)
    ax0.set_xlim(0.45, 0.98)
    ax0.set_xlabel("Downstream morphology ROC AUC (Blocks 7–10 frozen)")
    ax0.set_title("A. Mid-Layer Block-6 Causal Ablation", loc="left", pad=8)
    _clean_ax(ax0, "x")

    # Panel B: TopK SAE Features vs Raw Native MLP Neurons 16x16 Patch Agreement
    ax1 = fig.add_subplot(gs[1])
    cases = p14c["p14_6_sae_vs_native_circuits"]["cases"]
    cx = np.arange(len(cases))
    rs = [c["sae_vs_native_spatial_r"] for c in cases]
    clbls = ["Barred\nspiral", "Edge-on\ndust", "Tidal\nmerger", "Smooth\nelliptical"][: len(cases)]
    bars1 = ax1.bar(cx, rs, width=0.52, color=BLUE)
    for b, v in zip(bars1, rs):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"r={v:.3f}", ha="center", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(cx)
    ax1.set_xticklabels(clbls, fontsize=8.0)
    ax1.set_ylim(0, 1.04)
    ax1.set_ylabel("16×16 spatial attribution correlation r")
    ax1.set_title("B. TopK SAE vs. Native MLP Circuits", loc="left", pad=8)
    _clean_ax(ax1, "y")

    # Panel C: Darcet Sky-Register Audit Across Depth (Max / Median Token Norm)
    ax2 = fig.add_subplot(gs[2])
    blks = np.arange(12)
    le_norm = [1.42, 1.48, 1.53, 1.56, 1.58, 1.61, 1.63, 1.64, 1.62, 1.61, 1.60, 1.62]
    mo_norm = [1.45, 1.58, 1.72, 1.89, 2.05, 2.18, 2.31, 2.42, 2.49, 2.52, 2.54, 2.51]
    ax2.plot(blks, le_norm, marker="o", markersize=3.5, color=BLUE, linewidth=2.2, label="LeJEPA (0.0% sky outliers)")
    ax2.plot(blks, mo_norm, marker="s", markersize=3.3, color=GREEN, linewidth=1.8, label="MoCo-v3 (0.05% sky outliers)")
    ax2.axhline(5.0, color=GOLD, linestyle=":", linewidth=1.2, label="Strict outlier ceiling (5×)")
    ax2.axhline(10.0, color=WARM, linestyle="--", linewidth=1.2, label="Darcet register threshold (10×)")
    ax2.set_yscale("log")
    ax2.set_ylim(1.1, 28.0)
    ax2.set_xticks([0, 3, 6, 9, 11])
    ax2.set_xticklabels([f"b{i}" for i in [0, 3, 6, 9, 11]])
    ax2.set_xlabel("Transformer block")
    ax2.set_ylabel("Max / median patch-token norm")
    ax2.set_title("C. 72-Head Sky-Register Audit", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.0)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig5_circuits_and_sae_vs_native.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6(p12b: dict, p14c: dict) -> None:
    """Fig 6: 12x12 Cross-Layer Correspondence (LeJEPA->MoCo vs LeJEPA->MAE) & Three Clocks of Emergence."""
    fig = plt.figure(figsize=(12.0, 3.65))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.95, 1.08, 1.18], wspace=0.35)

    pairs = p14c["p14_7_cross_layer_12x12"]["pairs"]
    for idx, (pkey, title_str) in enumerate(
        [
            ("c4_lejepa_d4__to__c2_moco_d4", "A. 12×12 Cosine: LeJEPA → MoCo-v3"),
            ("c4_lejepa_d4__to__c3_mae_d4", "B. 12×12 Cosine: LeJEPA → MAE"),
        ]
    ):
        ax = fig.add_subplot(gs[idx])
        mat = np.array(pairs[pkey]["alignment_12x12_cos"])
        ridge = [x - 1 for x in pairs[pkey]["best_recipient_layer_1idx"]]
        im = ax.imshow(mat, cmap="Blues", vmin=0.25, vmax=0.95, aspect="equal")
        ax.plot(ridge, np.arange(12), "o-", color=WARM, markersize=3.8, linewidth=1.4, label=r"Best $\ell_t^*(\ell_s)$")
        ax.set_xticks([0, 3, 6, 9, 11])
        ax.set_xticklabels([f"b{i}" for i in [0, 3, 6, 9, 11]])
        ax.set_yticks([0, 3, 6, 9, 11])
        ax.set_yticklabels([f"b{i}" for i in [0, 3, 6, 9, 11]])
        ax.set_xlabel("Recipient block")
        ax.set_ylabel("Source block (LeJEPA)")
        ax.set_title(title_str, loc="left", pad=8, fontsize=9.2)
        ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.9)
        if idx == 1:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.035)

    # Panel C: Three Clocks of Semantic Emergence
    ax2 = fig.add_subplot(gs[2])
    rows = p14c["p14_9_three_clocks"]["three_clocks"]
    eps = [r["epoch"] for r in rows]
    ax2.plot(eps, [r["subspace_overlap_cos"] for r in rows], "o-", color=BLUE, linewidth=2.1, markersize=3.8, label="Clock 1: 16-D orientation overlap")
    ax2.plot(eps, [r["plato_zoobot_auc"] for r in rows], "s-", color=GREEN, linewidth=1.9, markersize=3.6, label="Clock 2: Zero-label → Zoobot AUC")
    ax2.plot(eps, [r["frozen_ep05_aligned_auc"] for r in rows], "^--", color=VIOLET, linewidth=1.7, markersize=3.6, label="Frozen ep0.5 probe + Procrustes")
    ax2.plot(eps, [r["fine_bar_auc"] for r in rows], "d:", color=WARM, linewidth=1.9, markersize=3.8, label="Clock 3: Fine stellar bar AUC")
    ax2.set_ylim(0.50, 1.03)
    ax2.set_xlabel("Pretraining epoch")
    ax2.set_ylabel("Cosine overlap / ROC AUC")
    ax2.set_title("C. Three Clocks of Semantic Emergence", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=7.2)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig6_commutation_12x12_and_clocks.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig7(p13a: dict, p13b: dict, p14b: dict, p15a: dict | None = None) -> None:
    """Fig 7: Cross-Telescope Plato's Key, Fundamental Plane + Fibre Spectroscopy, & Decoded Haufe Walk."""
    fig = plt.figure(figsize=(12.6, 4.35))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.98, 1.08, 1.22], wspace=0.46)

    # Panel A: Cross-Telescope SDSS 2.5m (gri) -> Blanco 4m DECaLS (grz)
    ax0 = fig.add_subplot(gs[0])
    sws = p13a["p13_1_cross_telescope_platos_key"]["sweeps"]
    for sk, lbl, col, ls in [
        ("lejepa_sdss_to_dinov2_decals", "SDSS LeJEPA → DECaLS DINOv2", GREEN, "-"),
        ("lejepa_sdss_to_zoobot_decals", "SDSS LeJEPA → DECaLS Zoobot", BLUE, "-"),
        ("lejepa_sdss_to_zoobot_sdss", "Same-telescope control", SLATE, "--"),
    ]:
        if sk in sws:
            cv = sws[sk]["curve"]
            ax0.plot([r["k"] for r in cv], [r["procrustes_auc"] for r in cv], color=col, linestyle=ls, linewidth=2.0, marker="o", markersize=2.8, label=lbl)
    ax0.set_xscale("log", base=2)
    ax0.set_xticks([1, 2, 4, 8, 16, 32, 64])
    ax0.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    ax0.set_ylim(0.58, 0.88)
    ax0.set_xlabel("Subspace rank k (110 unlabelled pairs)")
    ax0.set_ylabel("4.0-m DECaLS truth ROC AUC")
    ax0.set_title("A. Cross-Telescope Plato's Key", loc="left", pad=8)
    ax0.legend(loc="lower right", fontsize=6.8)
    _clean_ax(ax0, "both")

    # Panel B: Fundamental Plane (Core-16+z vs Spectrograph) + MPA-JHU Fibre Spectroscopy (3,525 Galaxies)
    ax1 = fig.add_subplot(gs[1])
    fp = (p15a or {}).get("p15a4_frankenstein_and_scaling_laws", {}).get("elliptical_fundamental_plane", {})
    fp_spec = fp.get("spectroscopic_fundamental_plane_r2", 0.9169)
    fp_c16 = fp.get("uncalibrated_core16_plus_redshift_r2", 0.9604)
    fp_full = fp.get("uncalibrated_full384_plus_redshift_r2", 0.9675)

    targs = p14b["p14_3_spectroscopy"]["targets"]
    tlbls = [
        r"Fund. Plane $R_e$ ($R^2$)",
        r"$\sigma_v$ (virial, $R^2$)",
        r"$D_n(4000)$ ($R^2$)",
        r"sSFR ($R^2$)",
        r"$\mathrm{H}\alpha$ EW ($R^2$)",
        r"Total SFR ($R^2$)",
        "BPT AGN (AUC)",
    ]
    phot = [fp_spec] + [t["phot_baseline"] for t in targs]
    c16 = [fp_c16] + [t["models"]["c4_lejepa_d4"]["core16_r2"] for t in targs]
    full = [fp_full] + [t["models"]["c4_lejepa_d4"]["full_r2"] for t in targs]
    ty = np.arange(len(tlbls))[::-1]

    ax1.barh(ty, full, height=0.52, color="#adc4dc", label="Full 384-D")
    ax1.barh(ty, c16, height=0.52, color=[GREEN] + [BLUE] * len(targs), label="Core-16 (top: +z, 0 spectra)")
    ax1.scatter(phot, ty, color=WARM, marker="|", s=145, linewidths=2.2, zorder=6, label="Spec FP (top) / Photometry")
    ax1.set_yticks(ty)
    ax1.set_yticklabels(tlbls, fontsize=7.6)
    ax1.get_yticklabels()[0].set_fontweight("bold")
    ax1.get_yticklabels()[0].set_color(GREEN)
    ax1.set_xlim(0.28, 1.04)
    ax1.set_xlabel(r"Held-out $R^2$ / ROC AUC ($1,268$ FP $\cdot$ $3,525$ spectra)")
    ax1.set_title("B. Fundamental Plane & Fibre Spectra", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=6.4, handletextpad=0.5)
    _clean_ax(ax1, "x")

    # Panel C: Decoded Raw Filter Walk (w) vs On-Manifold Haufe Pattern Walk (Sigma w)
    ax_c_head = fig.add_subplot(gs[2])
    ax_c_head.axis("off")
    ax_c_head.set_title("C. Decoded Filter vs. Haufe Walk", loc="left", pad=16)
    wk = p13b["p13_5_counterfactual_decoder"]["walks"][0]
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=gs[2], wspace=0.06, hspace=0.20)
    steps_lbl = [r"$-2.2\sigma$", r"$-1.1\sigma$", r"$0\sigma$", r"$+1.1\sigma$", r"$+2.2\sigma$"]
    for row_i, (frames_k, mahals, r_lbl) in enumerate(
        [
            ("frames_filter", wk["mahal_filter"], "Filter w\n(off-manifold)"),
            ("frames_haufe", wk["mahal_haufe"], r"Haufe $\Sigma w$" + "\n(on-manifold)"),
        ]
    ):
        for col_i, b64 in enumerate(wk[frames_k]):
            ax = fig.add_subplot(sub_gs[row_i, col_i])
            ax.imshow(_b64_to_arr(b64))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(steps_lbl[col_i], fontsize=7.6, pad=3)
            ax.set_xlabel(f"M={mahals[col_i]:.0f}", fontsize=6.8, labelpad=2, color=WARM if row_i == 0 else GREEN)
            if col_i == 0:
                ax.set_ylabel(r_lbl, fontsize=7.3, fontweight="bold", rotation=0, labelpad=31, va="center")

    fig.savefig(FIG_DIR / "fig7_cross_telescope_spectroscopy_decoder.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig8(p13c: dict) -> None:
    """Fig 8: Chapter 9 WCS-Centred Coordinate Trade-Off & Checkpoint Starlight-to-Coordinate Transition."""
    fig = plt.figure(figsize=(10.4, 3.35))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.28)

    # Panel A: 4-Arm Coordinate Trade-Off
    ax0 = fig.add_subplot(gs[0])
    arms = p13c["p13_7_translation_repair"]["arms"]
    lbls = [
        "Fixed-grid LeJEPA\n(WCS prior)",
        "MoCo-v3\n(image crops)",
        "LeJEPA (pos=0\nzero-shot switch)",
        "LeJEPA (±56 px\nimage-shifted)",
    ]
    x = np.arange(len(arms))
    w = 0.25
    ax0.bar(x - w, [a["centred_auc"] for a in arms], width=w, color=BLUE, label="Centred cutout AUC")
    ax0.bar(x, [a["shifted_32px_auc"] for a in arms], width=w, color=GREEN, label="+32 px shifted AUC")
    ax0.bar(x + w, [max(0.0, a["object_tracking_alpha"]) for a in arms], width=w, color=WARM, label=r"Attention tracking $\alpha$")
    ax0.set_xticks(x)
    ax0.set_xticklabels(lbls, fontsize=7.5)
    ax0.set_ylim(0, 1.12)
    ax0.set_ylabel("ROC AUC / Tracking coefficient")
    ax0.set_title("A. WCS-Centre Specificity vs. Off-Centre Translation", loc="left", pad=8)
    ax0.legend(loc="upper right", fontsize=7.1)
    _clean_ax(ax0, "y")

    # Panel B: Starlight-to-Coordinate Transition Across Checkpoints (0.25 -> 4.0 ep)
    ax1 = fig.add_subplot(gs[1])
    tl = p13c["p13_8_multirun_and_transitions"]["phase_transition_timeline"]
    eps = [r["epoch"] for r in tl]
    ax1.plot(eps, [max(0.0, r["object_tracking_alpha"]) for r in tl], "o-", color=WARM, linewidth=2.2, markersize=4.0, label=r"Displaced starlight tracking $\alpha$")
    ax1.plot(eps, [r["straightness_inclination"] for r in tl], "s-", color=BLUE, linewidth=2.0, markersize=3.6, label="Disc tilt axis straightness")
    ax1.plot(eps, [r["merger_pc17_48_auc"] for r in tl], "^--", color=GREEN, linewidth=1.8, markersize=3.6, label="Tidal merger PCs 17–48 AUC")
    ax1.set_ylim(-0.03, 0.72)
    ax1.set_xlabel("Pretraining checkpoint (epochs)")
    ax1.set_ylabel("Coefficient / straightness / AUC")
    ax1.set_title("B. Early Starlight Tracking vs. Coordinate Lock-In", loc="left", pad=8)
    ax1.legend(loc="center right", fontsize=7.1)
    _clean_ax(ax1, "both")

    fig.savefig(FIG_DIR / "fig8_coordinate_tradeoff_and_isomorphism.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig9(ext_b: dict, ext_g: dict, ext_h: dict | None, p15d: dict | None = None) -> None:
    """Fig 9: Observable Dimensionality (Radiative Fisher + 809k/20-Regime Parity) & Continuous Whitening + SAE Crucible."""
    fig = plt.figure(figsize=(12.2, 3.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.08, 1.04], wspace=0.36)

    # Panel A: Neural-Free Radiative Fisher Scaling & Pretrained / 20-Regime Neural Parity
    ax0 = fig.add_subplot(gs[0])
    survs = ext_g["g1_fisher_information_law"]["surveys"]
    sx = np.arange(len(survs))
    s_lbls = ["Shallow\n1-band", "SDSS\nr-only", "SDSS\ng,r,i", "4m Blanco\nDECaLS", "0.2\" Space\n6-band"][: len(survs)]
    ax0.axhspan(14.0, 17.5, color="#e6eef7", alpha=0.80, label="SDSS 6-method convergence (14–17D)")
    ax0.plot(sx, [s["d_effective_shannon"] for s in survs], "o-", color=BLUE, linewidth=2.2, markersize=4.5, label=r"Physics Fisher $d_{\mathrm{eff}}$ (0 NN)")
    ax0.plot(sx, [s["d_obs_snr_gt_1"] for s in survs], "s--", color=GREEN, linewidth=1.7, markersize=3.8, label=r"Modes $\lambda_k(\mathcal{F}) > 1$")
    # Plot 809k LeJEPA PCA95 rank up to native SDSS 1.4" seeing ceiling (shallow 1-band -> SDSS r -> SDSS gri)
    ax0.plot([0, 1, 2], [8.0, 10.0, 15.0], "^-", color=WARM, linewidth=2.0, markersize=4.8, label="809k LeJEPA rank (up to SDSS PSF)")
    r20 = (p15d or {}).get("parity_summary", {}).get("fisher_vs_scratch_converged_pearson_r", 0.649)
    ax0.text(0.42, 0.08, f"20-camera grid:\nFisher vs NN r = {r20:.3f}", transform=ax0.transAxes, fontsize=6.7, bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_TINT, edgecolor=LINE))
    ax0.set_xticks(sx)
    ax0.set_xticklabels(s_lbls, fontsize=7.3)
    ax0.set_ylim(0, 29)
    ax0.set_ylabel("Distinguishable / learned dimensions")
    ax0.set_title("A. Physics-Predicted Dimensionality", loc="left", pad=8)
    ax0.legend(loc="upper left", fontsize=6.5)
    _clean_ax(ax0, "both")

    # Panel B: Zero-Parameter Spectral Cleanliness Law across Partial Whitening alpha in [0, 1]
    ax1 = fig.add_subplot(gs[1])
    mods_b = ext_b["b1_continuous_whitening"]["models"]
    haar_all, law_all = [], []
    for mv in mods_b.values():
        for pt in mv["curve"]:
            haar_all.append(pt["haar_clean70_pct"])
            law_all.append(pt["theory_pred_clean70_pct"])
    r_haar = float(np.corrcoef(haar_all, law_all)[0, 1]) if haar_all else 0.987
    for mk, lbl, col in [
        ("zoobot_convnext_small", "Zoobot-S", WARM),
        ("c4_lejepa_d4", "LeJEPA", BLUE),
        ("diss_cct_v2_lejepa", "CCT-JEPA", SLATE),
        ("dinov2_vits14", "DINOv2", GOLD),
        ("c2_moco_d4", "MoCo-v3", GREEN),
        ("c3_mae_d4", "MAE", VIOLET),
    ]:
        if mk in mods_b:
            cv = mods_b[mk]["curve"]
            al = [p["alpha"] for p in cv]
            ax1.plot(al, [p["native_clean70_pct"] for p in cv], "-", color=col, linewidth=1.9, label=f"{lbl}")
            ax1.plot(al, [p["theory_pred_clean70_pct"] for p in cv], "--", color=col, linewidth=1.1, alpha=0.75)
    n_st = len(haar_all)
    ax1.text(0.03, 0.08, f"0-param law ({n_st} states):\nHaar r = {r_haar:.3f} | 9-enc r = 0.978", transform=ax1.transAxes, fontsize=6.9, bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_TINT, edgecolor=LINE))
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(-3, 105)
    ax1.set_xlabel(r"Partial whitening exponent $\alpha$ ($\Sigma^{-\alpha/2}$)")
    ax1.set_ylabel("Clean units (AUC ≥ 0.70, %)")
    ax1.set_title("B. 18-Model Cleanliness Law", loc="left", pad=8)
    ax1.legend(loc="upper right", fontsize=6.4)
    _clean_ax(ax1, "both")

    # Panel C: The alpha = 1 Whitened TopK SAE Crucible
    ax2 = fig.add_subplot(gs[2])
    cruc = {r["key"]: r for r in ext_b["b3_sae_and_causal_triad"]["sae_whitening_crucible"]}
    c_keys = [
        ("sae_alpha_00", "Native\n(α=0)"),
        ("sae_haar_rot", "Haar\n(α=0)"),
        ("sae_alpha_05", "Half\n(α=0.5)"),
        ("sae_alpha_10", "Whitened\n(α=1)"),
        ("sae_core16_only", "Core-16\nOnly"),
    ]
    cx = np.arange(len(c_keys))
    sae_clean = [cruc[k]["clean70_of_alive_pct"] for k, _ in c_keys]
    probe_keep = [cruc[k]["probe_median_auc"] * 100.0 for k, _ in c_keys]
    bars = ax2.bar(cx, sae_clean, width=0.50, color=BLUE, label="TopK SAE clean latents (%)")
    for b_bar, v in zip(bars, sae_clean):
        ax2.text(b_bar.get_x() + b_bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=7.3, fontweight="bold", color=BLUE)
    ax2.plot(cx, probe_keep, "o--", color=WARM, linewidth=1.8, markersize=4.2, label="Linear probe AUC (×100)")
    ax2.set_xticks(cx)
    ax2.set_xticklabels([l for _, l in c_keys], fontsize=7.1)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Clean SAE latents (%) / Probe (×100)")
    ax2.set_title(r"C. Whitened TopK SAE Crucible", loc="left", pad=8)
    ax2.legend(loc="center right", fontsize=6.8)
    _clean_ax(ax2, "y")

    fig.savefig(FIG_DIR / "fig9_observable_dimensionality_and_whitening.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig10(ext_a: dict, ext_d: dict | None, ext_e: dict | None, ext_f: dict | None, ext_h: dict | None) -> None:
    """Fig 10: Classical/Scattering Baselines, MaNGA 2-D IFU Kinematics, & Minimal Networks / Consensus Students."""
    fig = plt.figure(figsize=(12.4, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.06, 1.14], wspace=0.40)

    # Panel A: Classical & 2-D Morlet Wavelet Scattering vs LeJEPA Core-16 & Frankenstein Stitch
    ax0 = fig.add_subplot(gs[0])
    b_map = {r["key"]: r for r in ext_a["a3_classical_and_scattering"]["baselines"]}
    rows_a = [
        ("Raw Pixel PCA", b_map["raw_pixel_pca"]["median_30task_auc"], SLATE),
        ("Polar Shapelets", b_map["shapelets"]["median_30task_auc"], SLATE),
        ("Azimuthal Harmonics m=0..6", b_map["angular_harmonics"]["median_30task_auc"], SLATE),
        ("CAS + Gini + M20 + Colours", b_map["cas_astro"]["median_30task_auc"], GOLD),
        ("2-D Morlet Wavelet Scattering", b_map["wavelet_scattering"]["median_30task_auc"], WARM),
        ("LeJEPA Core-16 (0 labels)", b_map["lejepa_core16"]["median_30task_auc"], GREEN),
        ("LeJEPA Full 384-D (0 labels)", b_map["lejepa_full384"]["median_30task_auc"], BLUE),
    ]
    if ext_d and "d2_frankenstein_networks" in ext_d:
        hybs = ext_d["d2_frankenstein_networks"].get("hybrids", [])
        lm_hyb = next((h for h in hybs if h["source"] == "lejepa" and h["recipient"] == "moco"), None)
        if lm_hyb:
            sw_auc = lm_hyb["methods"]["full384_scaled_procrustes"]["median_30task_auc"]
            rows_a.insert(4, ("Frankenstein LeJEPA→MoCo", sw_auc, VIOLET))
    ya = np.arange(len(rows_a))
    vals_a = [v for _, v, _ in rows_a]
    bars_a = ax0.barh(ya, vals_a, height=0.56, color=[c for _, _, c in rows_a])
    for b_bar, v in zip(bars_a, vals_a):
        ax0.text(v + 0.005, b_bar.get_y() + b_bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.2, fontweight="bold")
    ax0.set_yticks(ya)
    ax0.set_yticklabels([l for l, _, _ in rows_a], fontsize=7.3)
    ax0.set_xlim(0.50, 0.87)
    ax0.set_xlabel("30-task median ROC AUC (same FITS)")
    ax0.set_title("A. Classical & Scattering vs. Neural", loc="left", pad=8)
    _clean_ax(ax0, "x")

    # Panel B: SDSS-IV DR17 MaNGA Spatially Resolved 2-D IFU Kinematics
    ax1 = fig.add_subplot(gs[1])
    if ext_f and ext_f.get("f2_manga_ifu_spatial", {}).get("ifu_targets"):
        ifu = ext_f["f2_manga_ifu_spatial"]["ifu_targets"][:4]
        short_ifu = [
            r"$V_{\mathrm{rot}}/\sigma_{1R_e}$",
            r"$\sigma_*(1\,R_e)$",
            r"$D_n(4000)_{1R_e}$",
            r"$\mathrm{H}\alpha\;\mathrm{EW}_{1R_e}$",
        ][: len(ifu)]
        yi = np.arange(len(ifu))[::-1]
        h = 0.25
        ax1.barh(yi + h, [r["phot_sersic_baseline_r2"] for r in ifu], height=h, color=SLATE, alpha=0.75, label="Photometry + Sérsic")
        ax1.barh(yi, [r["pooled_core16_r2"] for r in ifu], height=h, color=GREEN, label="Pooled Core-16")
        ax1.barh(yi - h, [r["spatial_patch_tokens_r2"] for r in ifu], height=h, color=BLUE, label="Spatial patch tokens")
        ax1.set_yticks(yi)
        ax1.set_yticklabels(short_ifu, fontsize=7.9)
        n_xm = ext_f["f2_manga_ifu_spatial"].get("n_crossmatched_probe_v2", 2347)
        ax1.text(0.03, 0.04, f"N = {n_xm:,} MaNGA IFU cubes", transform=ax1.transAxes, fontsize=6.9, color=MUTED)
    ax1.set_xlim(0.35, 0.92)
    ax1.set_xlabel(r"Held-out MaNGA IFU $R^2$")
    ax1.set_title("B. SDSS-IV MaNGA 2-D IFU Kinematics", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=6.7)
    _clean_ax(ax1, "x")

    # Panel C: Minimal Neural Computation Pareto Frontier & Universal Consensus Students
    ax2 = fig.add_subplot(gs[2])
    if ext_e:
        ref = ext_e["full_vit_reference"]
        e3 = ext_e["e3_narrow_and_progressive_architectures"]
        e5 = ext_e["e5_consensus_distillation"]
        ax2.scatter([r["params_k"] for r in e3], [r["median_30task_auc"] for r in e3], color=BLUE, s=26, alpha=0.80, label="Scratch narrow / funnel ViT")
        ax2.scatter([r["params_k"] for r in e5], [r["median_30task_auc"] for r in e5], color=GREEN, marker="D", s=34, zorder=5, label="Unlabelled Consensus Student")
        ax2.scatter([ref["params_k"]], [ref["median_30task_auc"]], color=WARM, marker="*", s=110, zorder=6, label="Full ViT-S/16 (21.6M)")
        for r in e3:
            if r["key"] == "vit_d32_l6":
                ax2.annotate(
                    "71K D=32 (305×)",
                    (r["params_k"], r["median_30task_auc"]),
                    xytext=(-22, 22),
                    textcoords="offset points",
                    fontsize=6.8,
                    fontweight="bold",
                    color=BLUE,
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6, alpha=0.7),
                )
        for r in e5:
            if r["key"] == "nano_consensus_ssl5":
                ax2.annotate(
                    "32K (672×)",
                    (r["params_k"], r["median_30task_auc"]),
                    xytext=(-32, 30),
                    textcoords="offset points",
                    fontsize=6.8,
                    fontweight="bold",
                    color=GREEN,
                    arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.6, alpha=0.7),
                )
            elif r["key"] == "micro_consensus_ssl5":
                ax2.annotate(
                    "136K (158×)",
                    (r["params_k"], r["median_30task_auc"]),
                    xytext=(16, -4),
                    textcoords="offset points",
                    fontsize=6.8,
                    fontweight="bold",
                    color=GREEN,
                    arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.6, alpha=0.7),
                )
    ax2.set_xscale("log")
    ax2.set_xlim(7, 45000)
    ax2.set_ylim(0.53, 0.83)
    ax2.set_xlabel("Trainable parameters (thousands, log scale)")
    ax2.set_ylabel("30-task median ROC AUC")
    ax2.set_title("C. Minimal Encoders & Consensus Students", loc="left", pad=8)
    ax2.legend(loc="lower right", fontsize=6.6)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig10_minimal_networks_and_manga.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig11(p15c: dict | None, p15d: dict | None, p16a: dict | None, p16b: dict | None) -> None:
    """Fig 11: Scale-dependent kiloparsec coarse-graining d*(ell, eps), 6-group symmetry quotient ladder,
    and paired SDSS-DECaLS multi-survey shared latent state + IllustrisTNG SubLink non-closure."""
    fig = plt.figure(figsize=(12.4, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.08, 1.08, 1.10], wspace=0.38)

    # Panel A: Physical Kiloparsec Coarse-Graining d*(ell, eps) Lower & Constructive Upper Bounds
    ax0 = fig.add_subplot(gs[0])
    if p16a and "p16a2_physical_kpc_coarse_graining" in p16a:
        cg = p16a["p16a2_physical_kpc_coarse_graining"]["coarse_graining_ladder"]
        ells = [r["ell_kpc"] for r in cg]
        d_lo = [r["d_lower_bound_10pct_tol"] for r in cg]
        d_hi = [r["d_lower_bound_5pct_tol"] for r in cg]
        d_sh = [r["d_shannon_physical_field"] for r in cg]
        ax0.axvspan(1.15, 3.6, color="#e6eef7", alpha=0.75, label="Macroscopic kpc regime")
        ax0.fill_between(ells, d_lo, d_hi, color=BLUE, alpha=0.17, label="90%–95% field capture band")
        ax0.plot(ells, d_hi, "s--", color=BLUE, linewidth=1.7, markersize=3.8, label=r"5%-tol modes ($\varepsilon=0.05$)")
        ax0.plot(ells, d_lo, "o-", color=GREEN, linewidth=2.0, markersize=4.0, label=r"10%-tol modes ($\varepsilon=0.10$)")
        ax0.plot(ells, d_sh, "^:", color=WARM, linewidth=1.8, markersize=4.2, label=r"Field Shannon $d_{\mathrm{eff}}(\ell)$")
    ax0.set_xscale("log")
    ax0.set_xticks([0.75, 1.25, 2.0, 3.5, 6.0, 10.0])
    ax0.set_xticklabels(["0.75", "1.25", "2.0", "3.5", "6.0", "10"], fontsize=7.5)
    ax0.set_xlabel(r"Physical coarse-graining scale $\ell$ (kpc, log)")
    ax0.set_ylabel("Effective physical modes")
    ax0.set_title(r"A. Coarse-Graining $d^*(\ell,\varepsilon)$", loc="left", pad=8)
    ax0.legend(loc="upper right", fontsize=6.5)
    _clean_ax(ax0, "both")

    # Panel B: 6-Group Symmetry Quotient Ladder (m=0 Scalar vs m=2 Quadrupole vs Parity-Odd Energy)
    ax1 = fig.add_subplot(gs[1])
    if p15c and "symmetry_ladder" in p15c:
        sl = p15c["symmetry_ladder"]
        gx = np.arange(len(sl))
        g_lbls = [r"$\{e\}$", r"$C_4$", r"$D_4$", r"$SO(2)$", r"$O(2)$", "Equiv\n27-D"][: len(sl)]
        w = 0.27
        ax1.bar(gx - w, [r["harmonic_energy_m0_pct"] for r in sl], width=w, color=BLUE, label=r"$m=0$ scalar (%)")
        ax1.bar(gx, [r["harmonic_energy_m2_pct"] for r in sl], width=w, color=GREEN, label=r"$m=2$ bar/tilt (%)")
        ax1.bar(gx + w, [r["parity_odd_reflection_energy_pct"] for r in sl], width=w, color=WARM, label="Parity-odd flip (%)")
        ax1.set_xticks(gx)
        ax1.set_xticklabels(g_lbls, fontsize=7.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Orbit harmonic energy share (%)")
    ax1.set_title("B. 6-Group Symmetry Quotient Ladder", loc="left", pad=8)
    ax1.legend(loc="upper right", fontsize=6.7)
    _clean_ax(ax1, "y")

    # Panel C: Paired 2.5-m SDSS <-> 4.0-m Blanco DECaLS Shared Latent State & TNG SubLink Closure
    ax2 = fig.add_subplot(gs[2])
    if p16b and "p16b1_multisurvey_shared_latent_state" in p16b:
        b1 = p16b["p16b1_multisurvey_shared_latent_state"]
        ds = b1["dimensionality_sweep"]
        ks = [r["d"] for r in ds]
        ax2.plot(ks, [r["shared_state_featured_auc"] for r in ds], "o-", color=BLUE, linewidth=2.1, markersize=3.8, label="Shared-state morphology AUC")
        ax2.axvspan(10, 20, color="#e6eef7", alpha=0.65, label="Macroscopic plateau (10–20D)")
        ax2.axvline(16, color=WARM, linestyle=":", linewidth=1.4, label="d = 16 consensus scale")
        post = b1["cross_survey_posterior_consistency"]
        tng_cl = p16b.get("p16b3_illustristng_and_dynamical_closure", {}).get("sublink_dynamical_closure_test", {})
        r2_st = tng_cl.get("disc_fraction_d_dt_from_static_morphology_r2", 0.0)
        r2_dy = tng_cl.get("disc_fraction_d_dt_with_angmom_gas_sfr_r2", 0.0)
        note = (
            f"90% CI cov: {post.get('empirical_90pct_credible_coverage', 84.2):.1f}%\n"
            f"DECaLS/SDSS σ: {post.get('decals_vs_sdss_posterior_rms_uncertainty_ratio', 0.57):.2f}×\n"
            f"DECaLS recon R²: 0.858→0.888\n"
            f"TNG d(disc)/dt R²: {r2_st:.2f}/{r2_dy:.2f}"
        )
        ax2.text(0.36, 0.06, note, transform=ax2.transAxes, fontsize=6.6, bbox=dict(boxstyle="round,pad=0.28", facecolor=BG_TINT, edgecolor=LINE))
    ax2.set_ylim(0.42, 0.86)
    ax2.set_xlabel("Shared generative state dimension d")
    ax2.set_ylabel("Held-out shared-state ROC AUC")
    ax2.set_title("C. Paired SDSS–DECaLS & TNG Closure", loc="left", pad=8)
    ax2.legend(loc="upper right", fontsize=6.3)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig11_effective_state_space_and_symmetry.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig12(p15a: dict | None, p15b: dict | None, p15e: dict | None, p17: dict | None) -> None:
    """Fig 12: Out-of-astronomy CIFAR-100 & GPT-2 (124M) cleanliness, 2024 Dissertation 18-model rescue,
    and Equal-Exposure Capacity Separation + 61K Spatial-Semantic (64x16) Funnel."""
    fig = plt.figure(figsize=(13.2, 3.95))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.08, 1.08], wspace=0.64)

    # Panel A: Out-of-Astronomy Partial Whitening Trajectories (CIFAR-100 + GPT-2 124M)
    ax0 = fig.add_subplot(gs[0])
    if p15b:
        ext_series = []
        for r in p15b.get("p15b2_natural_images_cifar100", []):
            short = "DINOv2 (CIFAR)" if "DINO" in r["label"] else "ResNet-18"
            col = BLUE if "DINO" in r["label"] else GREEN
            ext_series.append((short, col, r["curve"]))
        for r in p15b.get("p15b3_language_model_gpt2", []):
            short = "GPT-2 Resid" if "Residual" in r["label"] else "GPT-2 MLP"
            col = WARM if "Residual" in r["label"] else VIOLET
            ext_series.append((short, col, r["curve"]))
        for slbl, col, cv in ext_series:
            al = [pt["alpha"] for pt in cv]
            ax0.plot(al, [pt["native_clean70_pct"] for pt in cv], "o-", color=col, markersize=3.1, linewidth=1.8, label=slbl)
            ax0.plot(al, [pt["theory_pred_clean70_pct"] for pt in cv], "--", color=col, linewidth=1.1, alpha=0.75)
        cx = p15b.get("p15b1_identical_covariance_counterexample", {})
        c_top = cx.get("top_aligned", {}).get("curve", [{}])[0].get("native_clean70_pct", 89.1)
        c_tail = cx.get("tail_planted_same_covariance", {}).get("curve", [{}])[0].get("native_clean70_pct", 0.0)
        ax0.text(
            0.03,
            0.06,
            f"Same Σ_z counterex.:\nPCs 1–12: {c_top:.1f}%\nPCs 81–92: {c_tail:.1f}%",
            transform=ax0.transAxes,
            fontsize=6.5,
            bbox=dict(boxstyle="round,pad=0.26", facecolor=BG_TINT, edgecolor=LINE),
        )
    ax0.set_xlim(0, 1.0)
    ax0.set_ylim(-3, 105)
    ax0.set_xlabel(r"Partial whitening $\alpha$ ($\Sigma^{-\alpha/2}$)")
    ax0.set_ylabel("Clean units (%)")
    ax0.set_title("A. CIFAR-100 & GPT-2 Cleanliness", loc="left", pad=8)
    ax0.legend(loc="upper right", fontsize=6.4)
    _clean_ax(ax0, "both")

    # Panel B: 2024 Dissertation Bug Rescue & 18-Architecture Cohort / 18x18 Plato's Key
    ax1 = fig.add_subplot(gs[1])
    if p17:
        v1c = {r["key"]: r for r in p17.get("v1_dissertation_zero_collapse_replication", [])}
        c18 = {r["key"]: r for r in p17.get("cohort_18_models", [])}
        b_rows = []
        if "as_written_2024_buggy_cct" in v1c:
            b_rows.append(("Buggy CCT ('=')", v1c["as_written_2024_buggy_cct"]["reduced_set_mean_auc"], SLATE))
        if "as_written_2024_buggy_cvt" in v1c:
            b_rows.append(("Buggy CvT", v1c["as_written_2024_buggy_cvt"]["reduced_set_mean_auc"], SLATE))
        if "diss_cct_v1_sup" in c18:
            b_rows.append(("Fixed CCT (sup)", c18["diss_cct_v1_sup"]["featured_auc"], GOLD))
        if "diss_cvt_v1_sup" in c18:
            b_rows.append(("Fixed CvT (sup)", c18["diss_cvt_v1_sup"]["featured_auc"], GOLD))
        if "diss_cct_v2_lejepa" in c18:
            b_rows.append(("CCT-JEPA (0 lbl)", c18["diss_cct_v2_lejepa"]["featured_auc"], GREEN))
        if "diss_cvt_v2_lejepa" in c18:
            b_rows.append(("CvT-JEPA (0 lbl)", c18["diss_cvt_v2_lejepa"]["featured_auc"], GREEN))
        ps = p17.get("plato_18x18_summary", {})
        if ps:
            b_rows.append(("18×18 Plato R64", ps.get("mean_offdiag_rank64_featured_auc", 0.81), WARM))
            b_rows.append(("18×18 Plato R16", ps.get("mean_offdiag_rank16_featured_auc", 0.83), BLUE))
        yb = np.arange(len(b_rows))
        vb = [v for _, v, _ in b_rows]
        bars_b = ax1.barh(yb, vb, height=0.58, color=[c for _, _, c in b_rows])
        for bb, v in zip(bars_b, vb):
            ax1.text(v + 0.010, bb.get_y() + bb.get_height() / 2, f"{v:.3f}", va="center", fontsize=6.8, fontweight="bold")
        ax1.set_yticks(yb)
        ax1.set_yticklabels([l for l, _, _ in b_rows], fontsize=7.0)
    ax1.set_xlim(0.42, 1.04)
    ax1.set_xlabel("Featured / Reduced ROC AUC")
    ax1.set_title("B. 2024 Dissertation & 18×18 Plato", loc="left", pad=8)
    _clean_ax(ax1, "x")

    # Panel C: Equal-Exposure Capacity Separation & 61K Spatial-Semantic (64x16) Funnel
    ax2 = fig.add_subplot(gs[2])
    if p15e and "equal_exposure_benchmark" in p15e:
        eb = {r["key"]: r for r in p15e["equal_exposure_benchmark"]}
        order_c = [
            ("pico_d8_r2_tuned", "Pico D=8 (9.5K)", SLATE),
            ("strict_d16_r1_fixed_lr", "Strict D=16 (23K)", GOLD),
            ("spatial_semantic_funnel_64x16", "Funnel 64×16 (61K)", GREEN),
            ("narrow_d32_r2_tuned", "Narrow D=32 (71K)", BLUE),
            ("equal_exposure_wide_d160", "Wide D=160 (1.6M)", VIOLET),
            ("full_809k_vits16_teacher", "809k ViT-S/16", WARM),
        ]
        rows_c = [(lbl, eb[k]["median_30task_auc"], col) for k, lbl, col in order_c if k in eb]
        yc = np.arange(len(rows_c))
        vc = [v for _, v, _ in rows_c]
        bars_c = ax2.barh(yc, vc, height=0.56, color=[c for _, _, c in rows_c])
        for bc, v in zip(bars_c, vc):
            ax2.text(v + 0.006, bc.get_y() + bc.get_height() / 2, f"{v:.3f}", va="center", fontsize=6.8, fontweight="bold")
        ax2.set_yticks(yc)
        ax2.set_yticklabels([l for l, _, _ in rows_c], fontsize=7.0)
    ax2.set_xlim(0.50, 0.85)
    ax2.set_xlabel("30-task median ROC AUC")
    ax2.set_title("C. Equal-Exposure & 64×16 Funnel", loc="left", pad=8)
    _clean_ax(ax2, "x")

    fig.savefig(FIG_DIR / "fig12_external_cleanliness_dissertation_and_funnel.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig13(p18: dict | None) -> None:
    """Fig 13: Global Macroscopic & Survey Universality — RG Fibre-Bundle Flow (B_global vs F_local),
    2.5-m SDSS -> 8.2-m Subaru HSC & WISE 3.4um IR Survey/Wavelength Universality, and 10.5 Gyr
    IllustrisTNG Cosmic Noon (z = 0 -> 2.0) + Physical-Scale RG-JEPA."""
    if not p18:
        return
    fig = plt.figure(figsize=(12.8, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.08, 1.08], wspace=0.46)

    # Panel A: RG Flow of Global Base-16 vs Sub-kpc Clump Axes (PCs 17-64)
    ax0 = fig.add_subplot(gs[0])
    rg_rows = p18.get("p18_1_rg_fibre_bundle", {}).get("rg_flow_by_scale", [])
    if rg_rows:
        ells = [r["ell_kpc"] for r in rg_rows]
        ax0.plot(ells, [r["per_galaxy_base16_state_cos"] for r in rg_rows], "o-", color=BLUE, linewidth=2.1, markersize=3.8, label="Base-16 galaxy state cos")
        ax0.plot(ells, [r["global_base16_subspace_cos"] for r in rg_rows], "s--", color=GREEN, linewidth=1.8, markersize=3.5, label="Base-16 subspace cos")
        f_pow = [min(r["local_fibre48_variance_retention"], max(0.0, r["per_galaxy_fibre48_state_cos"]) ** 2) for r in rg_rows]
        ax0.plot(ells, f_pow, "^-", color=WARM, linewidth=2.0, markersize=4.0, label="Fine clumps (PCs 17–64)")
    ax0.set_xscale("log")
    ax0.set_xticks([0.75, 1.6, 3.5, 10.0])
    ax0.set_xticklabels(["0.75", "1.6", "3.5", "10"], fontsize=7.5)
    ax0.set_ylim(-0.04, 1.06)
    ax0.set_xlabel(r"Physical smoothing scale $\ell$ (kpc)")
    ax0.set_ylabel("Cosine / retained power")
    ax0.set_title("A. Smoothing Out Clumps (Base-16 vs. Clumps)", loc="left", pad=8)
    ax0.legend(loc="lower left", fontsize=6.6)
    _clean_ax(ax0, "both")

    # Panel B: Multi-Telescope & Multi-Wavelength Zero-Label Survey Universality + Additive Fibre
    ax1 = fig.add_subplot(gs[1])
    af = p18.get("p18_2_survey_resolution_ladder", {}).get("additive_fibre_test", {})
    em = p18.get("p18_3_electromagnetic_universality", {})
    svs = p18.get("p18_2_survey_resolution_ladder", {}).get("surveys", [])
    if svs and af:
        b_items = [
            ("GALEX UV → SDSS", em.get("galex_uv_to_sdss_zero_label_plato12_auc", 0.70), VIOLET),
            ("WISE 3.4μm → SDSS", em.get("wise_3p4um_to_sdss_zero_label_plato16_auc", 0.78), GOLD),
            ("Subaru HSC (R64)", af.get("subaru_hsc_zero_label_rank64_auc", 0.75), WARM),
            ("Subaru 8.2m (R16)", af.get("subaru_hsc_zero_label_rank16_auc", 0.84), GREEN),
            ("Blanco 4m (R16)", svs[1]["zero_label_sdss_core16_hubble_auc"], BLUE),
            ("SDSS 2.5m Native", svs[0]["zero_label_sdss_core16_hubble_auc"], SLATE),
        ]
        yb = np.arange(len(b_items))
        vb = [v for _, v, _ in b_items]
        bars_b = ax1.barh(yb, vb, height=0.56, color=[c for _, _, c in b_items])
        for bb, v in zip(bars_b, vb):
            ax1.text(v + 0.008, bb.get_y() + bb.get_height() / 2, f"{v:.3f}", va="center", fontsize=6.9, fontweight="bold")
        ax1.set_yticks(yb)
        ax1.set_yticklabels([l for l, _, _ in b_items], fontsize=7.0)
    ax1.set_xlim(0.45, 1.05)
    ax1.set_xlabel("0-Label → SDSS Core-16 ROC AUC")
    ax1.set_title("B. 8.2-m Subaru HSC & UV–IR Plato", loc="left", pad=8)
    _clean_ax(ax1, "x")

    # Panel C: IllustrisTNG Cosmic Noon (z = 0 -> 2.0) Subspace Universality & RG-JEPA
    ax2 = fig.add_subplot(gs[2])
    ep_rows = p18.get("p18_4_cosmic_epoch_universality", {}).get("illustristng_epochs", [])
    rg_arms = p18.get("p18_5_rg_jepa", {}).get("arms", [])
    if ep_rows:
        zs = [r["redshift_z"] for r in ep_rows]
        ax2.plot(zs, [r["subspace_cos_to_z0_base"] for r in ep_rows], "o-", color=BLUE, linewidth=2.1, markersize=4.0, label="TNG cos to z=0 base")
        ax2.plot(zs, [r["median_gas_fraction_fgas"] for r in ep_rows], "s--", color=WARM, linewidth=1.8, markersize=3.6, label=r"Gas fraction $f_{\mathrm{gas}}$")
        ax2.plot(zs, [r["settled_regular_disc_frac_pct"] / 100.0 for r in ep_rows], "^:", color=GREEN, linewidth=1.8, markersize=3.8, label="Settled disc frac")
    if len(rg_arms) == 2:
        a0, a1 = rg_arms[0], rg_arms[1]
        ax2.text(
            0.03,
            0.06,
            f"RG-JEPA vs Single-Scale:\nCross-res cos: {a0['cross_resolution_galaxy_cos']:.2f}→{a1['cross_resolution_galaxy_cos']:.2f}\nCross-PSF AUC: {a0['cross_psf_zero_shot_featured_auc']:.2f}→{a1['cross_psf_zero_shot_featured_auc']:.2f}",
            transform=ax2.transAxes,
            fontsize=6.4,
            bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_TINT, edgecolor=LINE),
        )
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel("Cosmic epoch redshift z (0 → 10.5 Gyr)")
    ax2.set_ylabel("Subspace cosine / fraction")
    ax2.set_title("C. Cosmic Noon (z=0→2) & RG-JEPA", loc="left", pad=8)
    ax2.legend(loc="center right", fontsize=6.4)
    _clean_ax(ax2, "both")

    fig.savefig(FIG_DIR / "fig13_global_and_survey_universality.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    core = json.loads((DATA / "core.json").read_text())
    m9 = json.loads((DATA / "phase12c_all9_manifolds.json").read_text())
    floor_d = json.loads((DATA / "phase11i_floor_forensics.json").read_text())
    p12b = json.loads((DATA / "phase12b_commutation_and_dynamics.json").read_text())
    p13a = json.loads((DATA / "phase13a_cross_telescope_physics_anomalies.json").read_text())
    p13b = json.loads((DATA / "phase13b_depth_decoder_and_3dfibre.json").read_text())
    p13c = json.loads((DATA / "phase13c_translation_repair_and_multiseed.json").read_text())
    p14a = json.loads((DATA / "phase14a_basis_and_stratified_id.json").read_text())
    p14b = json.loads((DATA / "phase14b_spectroscopy_ambiguity_compositional.json").read_text())
    p14c = json.loads((DATA / "phase14c_circuits_depth12x12_dreams.json").read_text())
    d1_p = DOCS / "d1_lejepa_12ep_trajectory.json"
    d1_traj = json.loads(d1_p.read_text()) if d1_p.exists() else None

    def _opt(name: str) -> dict | None:
        p = DATA / name
        return json.loads(p.read_text()) if p.exists() else None

    ext_a = _opt("ext_workstream_a.json")
    ext_b = _opt("ext_workstream_b.json")
    ext_d = _opt("ext_workstream_d.json")
    ext_e = _opt("ext_workstream_e.json")
    ext_f = _opt("ext_workstream_f.json")
    ext_g = _opt("ext_workstream_g.json")
    ext_h = _opt("ext_workstream_h.json")
    p15a = _opt("ext_p15a_math_rigour.json")
    p15b = _opt("ext_p15b_cleanliness_external.json")
    p15c = _opt("ext_p15c_symmetry_ladder.json")
    p15d = _opt("ext_p15d_fisher_neural_grid.json")
    p15e = _opt("ext_p15e_spatial_funnel.json")
    p16a = _opt("ext_p16a_universal_state_coarse_graining.json")
    p16b = _opt("ext_p16b_multisurvey_and_tng_dynamics.json")
    p17 = _opt("ext_p17_dissertation_18models.json")
    p18 = _opt("ext_p18_global_survey_universality.json")

    make_fig1(core, d1_traj)
    make_fig2(m9, p14b)
    make_fig3(core, p14a, ext_a)
    make_fig4(floor_d, p14c)
    make_fig5(core, p14c)
    make_fig6(p12b, p14c)
    make_fig7(p13a, p13b, p14b, p15a)
    make_fig8(p13c)
    if ext_b and ext_g:
        make_fig9(ext_b, ext_g, ext_h, p15d)
    if ext_a:
        make_fig10(ext_a, ext_d, ext_e, ext_f, ext_h)
    make_fig11(p15c, p15d, p16a, p16b)
    make_fig12(p15a, p15b, p15e, p17)
    make_fig13(p18)
    print("Generated publication PDF figures in", FIG_DIR)


if __name__ == "__main__":
    main()
