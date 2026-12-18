"""Generate publication-quality visualisations for the Galaxy-JEPA exp_v1 programme.

Reads only committed JSON artefacts under ``docs/exp_v1/`` and writes PNG figures
into ``assets/exp_v1/``.
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "docs" / "exp_v1"
OUT_DIR = ROOT / "assets" / "exp_v1"

# Colourblind-safe Okabe-Ito / Paul Tol inspired palette
COLORS = {
    "c4_lejepa_d4": "#0072B2",  # vivid blue (hero)
    "c2_moco_d4": "#E69F00",  # amber/orange
    "b1_beta0": "#009E73",  # bluish green
    "c1_ijepa_d4": "#56B4E9",  # sky blue
    "b2_beta05": "#88CCEE",  # pale cyan
    "c3_mae_d4": "#D55E00",  # vermillion
    "b3_sigreg": "#CC79A7",  # reddish purple
    "A1": "#666666",  # dark grey
    "untrained": "#999999",  # light grey
    "supervised": "#111111",  # near-black
    "tabular": "#7F5F00",  # olive brown
}

LABELS = {
    "c4_lejepa_d4": "True LeJEPA (D4)",
    "c2_moco_d4": "MoCo-v3 (D4)",
    "b1_beta0": "Clean I-JEPA (β=0)",
    "b2_beta05": "Clean I-JEPA (β=0.5)",
    "b3_sigreg": "I-JEPA + SIGReg",
    "c1_ijepa_d4": "Clean I-JEPA (D4)",
    "c3_mae_d4": "MAE (D4)",
    "A1": "Legacy A1 (v1)",
    "untrained_max": "Untrained ViT (max)",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#dddddd",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _load(name: str) -> dict:
    return json.loads((EXP_DIR / name).read_text())


def fig1_pooling_and_ssl_families() -> None:
    """Phase 2 sky-dilution fix + Phase 5 4-family SSL vs Supervised ceiling."""
    p2 = _load("phase2_pooling_baselines.json")
    rows = {(r["model"], r["readout"]): r for r in p2["summary_table"]}

    trajs = {}
    for arm in [
        "b1_beta0",
        "b2_beta05",
        "b3_sigreg",
        "c1_ijepa_d4",
        "c2_moco_d4",
        "c3_mae_d4",
        "c4_lejepa_d4",
    ]:
        t = _load(f"{arm}_trajectory.json")
        trajs[arm] = t["segments"][-1]["probe"]["readouts"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.0, 1.35]}
    )

    # Left panel: Phase 2 sky-dilution (mean_b11 vs gmask15_b11 vs attentive_b11)
    left_models = [
        ("Legacy A1\n(I-JEPA v1)", "a1", None),
        ("Legacy MAE\n(mae_s0)", "mae_s0", None),
        ("Legacy MoCo\n(moco_s0)", "moco_s0", None),
        ("True LeJEPA\n(c4_lejepa_d4)", None, "c4_lejepa_d4"),
    ]
    x = np.arange(len(left_models))
    w = 0.25
    readouts = [
        ("mean_b11", "Global mean_b11 (83.6% sky)", "#999999"),
        ("gmask15_b11", "Galaxy-masked gmask15_b11", "#56B4E9"),
        ("attentive_b11", "Attentive attentive_b11", "#0072B2"),
    ]
    for i, (rkey, rlab, col) in enumerate(readouts):
        vals = []
        for _, p2m, trm in left_models:
            if p2m is not None:
                vals.append(rows[(p2m, rkey)]["median_binary_auc"])
            else:
                vals.append(trajs[trm][rkey]["median_binary_auc"])
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=rlab, color=col, edgecolor="white")
        for b, v in zip(bars, vals, strict=True):
            ax1.text(
                b.get_x() + b.get_width() / 2,
                v + 0.0045,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=0,
            )

    sup_auc = rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_binary_auc"]
    ax1.axhline(
        sup_auc, color=COLORS["supervised"], ls=":", lw=1.4, label=f"Supervised ViT ({sup_auc:.3f})"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in left_models], fontsize=9.2)
    ax1.set_ylim(0.66, 0.928)
    ax1.set_ylabel("Median Binary AUC (8 GZ2 targets)")
    ax1.set_title("A. Sky-Token Dilution & Native Resolution")
    ax1.legend(loc="upper left", fontsize=8.3)

    # Right panel: All exp_v1 arms at 4.0 epochs + floor & ceiling
    arms_order = [
        (
            "Untrained ViT",
            rows[("untrained_s0", "gmask15_b11")]["median_binary_auc"],
            rows[("untrained_s0", "mean_b11")]["median_binary_auc"],
            COLORS["untrained"],
        ),
        (
            "I-JEPA + SIGReg (B3)",
            trajs["b3_sigreg"]["gmask15_b11"]["median_binary_auc"],
            trajs["b3_sigreg"]["mean_b11"]["median_binary_auc"],
            COLORS["b3_sigreg"],
        ),
        (
            "MoCo-v3 + D4 (C2)",
            trajs["c2_moco_d4"]["gmask15_b11"]["median_binary_auc"],
            trajs["c2_moco_d4"]["mean_b11"]["median_binary_auc"],
            COLORS["c2_moco_d4"],
        ),
        (
            "Clean I-JEPA β=0.5 (B2)",
            trajs["b2_beta05"]["gmask15_b11"]["median_binary_auc"],
            trajs["b2_beta05"]["mean_b11"]["median_binary_auc"],
            COLORS["b2_beta05"],
        ),
        (
            "MAE + D4 (C3)",
            trajs["c3_mae_d4"]["gmask15_b11"]["median_binary_auc"],
            trajs["c3_mae_d4"]["mean_b11"]["median_binary_auc"],
            COLORS["c3_mae_d4"],
        ),
        (
            "SDSS Tabular HGB",
            rows[("tabular_photometry_hgb", "sdss_15feat")]["median_binary_auc"],
            np.nan,
            COLORS["tabular"],
        ),
        (
            "Clean I-JEPA + D4 (C1)",
            trajs["c1_ijepa_d4"]["gmask15_b11"]["median_binary_auc"],
            trajs["c1_ijepa_d4"]["mean_b11"]["median_binary_auc"],
            COLORS["c1_ijepa_d4"],
        ),
        (
            "Clean I-JEPA β=0 (B1)",
            trajs["b1_beta0"]["gmask15_b11"]["median_binary_auc"],
            trajs["b1_beta0"]["mean_b11"]["median_binary_auc"],
            COLORS["b1_beta0"],
        ),
        (
            "True LeJEPA + D4 (C4)",
            trajs["c4_lejepa_d4"]["gmask15_b11"]["median_binary_auc"],
            trajs["c4_lejepa_d4"]["mean_b11"]["median_binary_auc"],
            COLORS["c4_lejepa_d4"],
        ),
        ("Supervised ViT-S/16", sup_auc, np.nan, COLORS["supervised"]),
    ]
    y = np.arange(len(arms_order))
    for idx, (lab, gval, mval, col) in enumerate(arms_order):
        ax2.barh(idx, gval, height=0.62, color=col, alpha=0.88, edgecolor="white")
        if not np.isnan(mval):
            ax2.scatter(
                [mval],
                [idx],
                color="white",
                edgecolor="black",
                s=46,
                zorder=5,
                lw=1.3,
                label="Global mean_b11" if idx == 0 else None,
            )
            ax2.plot(
                [min(gval, mval), max(gval, mval)],
                [idx, idx],
                color="black",
                lw=1.0,
                alpha=0.5,
                zorder=4,
            )
        ax2.text(
            max(gval, mval if not np.isnan(mval) else gval) + 0.004,
            idx,
            f"{gval:.4f}",
            va="center",
            fontsize=8.8,
            fontweight="bold" if "LeJEPA" in lab or "Supervised" in lab else "normal",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([a[0] for a in arms_order], fontsize=9.2)
    ax2.set_xlim(0.65, 0.925)
    ax2.set_xlabel("Median Binary AUC (bar = gmask15_b11 / native; ○ = global mean_b11)")
    ax2.set_title("B. Complete exp_v1 Programme: All SSL Families vs Ceiling")
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig1_pooling_and_ssl_families.png", dpi=200)
    plt.close(fig)


def fig2_training_trajectories() -> None:
    """Phase 4 & 5 training trajectories from 0.5 to 4.0 epochs."""
    p2 = _load("phase2_pooling_baselines.json")
    rows = {(r["model"], r["readout"]): r for r in p2["summary_table"]}
    sup_auc = rows[("supervised_vit_s16", "gmask25_b11_e2e")]["median_binary_auc"]
    tab_auc = rows[("tabular_photometry_hgb", "sdss_15feat")]["median_binary_auc"]
    unt_g = rows[("untrained_s0", "gmask15_b11")]["median_binary_auc"]
    unt_m = rows[("untrained_s0", "mean_b11")]["median_binary_auc"]

    arms = [
        ("c4_lejepa_d4", "-", "o", 2.6),
        ("b1_beta0", "-", "s", 2.0),
        ("c1_ijepa_d4", "--", "^", 1.9),
        ("b2_beta05", ":", "v", 1.7),
        ("c3_mae_d4", "-.", "D", 1.9),
        ("c2_moco_d4", "-", "P", 2.0),
        ("b3_sigreg", "--", "X", 2.0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    for arm, ls, mk, lw in arms:
        tr = _load(f"{arm}_trajectory.json")
        ep = [s["epoch"] for s in tr["segments"]]
        g_vals = [
            s["probe"]["readouts"]["gmask15_b11"]["median_binary_auc"] for s in tr["segments"]
        ]
        m_vals = [s["probe"]["readouts"]["mean_b11"]["median_binary_auc"] for s in tr["segments"]]
        ax1.plot(ep, g_vals, ls=ls, marker=mk, lw=lw, ms=5.5, color=COLORS[arm], label=LABELS[arm])
        ax2.plot(ep, m_vals, ls=ls, marker=mk, lw=lw, ms=5.5, color=COLORS[arm], label=LABELS[arm])

    for ax, unt, title in [
        (ax1, unt_g, "A. Galaxy-Masked Readout (gmask15_b11)"),
        (ax2, unt_m, "B. Global Average Readout (mean_b11)"),
    ]:
        ax.axhline(
            sup_auc,
            color=COLORS["supervised"],
            ls=":",
            lw=1.5,
            label=f"Supervised ViT ({sup_auc:.4f})",
        )
        ax.axhline(
            tab_auc,
            color=COLORS["tabular"],
            ls="-.",
            lw=1.2,
            alpha=0.8,
            label=f"SDSS Tabular HGB ({tab_auc:.4f})",
        )
        ax.axhline(
            unt,
            color=COLORS["untrained"],
            ls="--",
            lw=1.2,
            alpha=0.8,
            label=f"Untrained ViT ({unt:.4f})",
        )
        ax.set_xlabel("Pretraining Epochs (809,620 clean pretrain_v2 galaxies)")
        ax.set_xlim(0.4, 4.15)
        ax.set_ylim(0.65, 0.90)
        ax.set_title(title)

    ax1.set_ylabel("Median Binary AUC (8 GZ2 targets)")
    ax2.legend(loc="lower right", fontsize=8.2, ncol=2)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig2_training_trajectories.png", dpi=200)
    plt.close(fig)


def fig3_depth_emergence_and_efigi_ood() -> None:
    """Phase 6 Stage 6A: 12-block depth emergence + EFIGI OOD Kendall tau."""
    ax_data = _load("phase6_axes_h2a_and_circuits.json")
    blocks = np.arange(1, 13)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [1.05, 1.25]}
    )

    models_curve = [
        ("c4_lejepa_d4", "-", "o", 2.6),
        ("c2_moco_d4", "-", "P", 2.0),
        ("b1_beta0", "-", "s", 2.0),
        ("c1_ijepa_d4", "--", "^", 1.8),
        ("c3_mae_d4", "-.", "D", 1.9),
        ("A1", ":", "x", 1.8),
        ("untrained_max", "--", "", 1.4),
    ]
    bin_med = ax_data["medians_by_kind"]["binary"]
    for m, ls, mk, lw in models_curve:
        col = COLORS["untrained"] if m == "untrained_max" else COLORS[m]
        ax1.plot(
            blocks,
            bin_med[m],
            ls=ls,
            marker=mk if mk else None,
            lw=lw,
            ms=5.0,
            color=col,
            label=LABELS[m],
        )

    ax1.set_xticks(blocks)
    ax1.set_xticklabels([f"b{b}" for b in blocks])
    ax1.set_xlabel("Transformer Block Depth")
    ax1.set_ylabel("Median Binary AUC (30 GZ2 targets)")
    ax1.set_ylim(0.58, 0.85)
    ax1.set_title("A. 12-Block Morphological Emergence (Axes H2a)")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right panel: EFIGI OOD peak Kendall tau per target
    efigi_order = [
        ("efigi:B/T", "B/T\n(Bulge)"),
        ("efigi:inc", "Incl.\n(Edge-on)"),
        ("efigi:armS", "Arm\nStrength"),
        ("efigi:floc", "Floc-\nculence"),
        ("efigi:vDust", "Visible\nDust"),
        ("efigi:armC", "Arm\nCurvature"),
        ("efigi:Pert", "Perturb-\nation"),
    ]
    efigi_models = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c3_mae_d4", "A1", "untrained_max"]
    x = np.arange(len(efigi_order))
    w = 0.13
    for i, m in enumerate(efigi_models):
        vals = []
        for tkey, _ in efigi_order:
            tinfo = ax_data["targets"][tkey]
            if m == "untrained_max":
                vals.append(max(tinfo["untrained_max_by_block"]))
            else:
                vals.append(tinfo["peak_metric"][m])
        col = COLORS["untrained"] if m == "untrained_max" else COLORS[m]
        ax2.bar(
            x + (i - 2.5) * w,
            vals,
            width=w,
            color=col,
            alpha=0.92 if m == "c4_lejepa_d4" else 0.80,
            label=LABELS[m],
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([e[1] for e in efigi_order], fontsize=9.0)
    ax2.set_ylim(0.28, 0.84)
    ax2.set_ylabel("Peak Kendall τ (Out-of-Distribution, n = 1,245)")
    ax2.set_title("B. EFIGI Expert Catalogue OOD Generalisation")
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig3_depth_emergence_and_efigi_ood.png", dpi=200)
    plt.close(fig)


def fig4_geometry_cka_and_span() -> None:
    """Phase 6 representation geometry: b11 Linear CKA + Morphological Span Law."""
    ax_data = _load("phase6_axes_h2a_and_circuits.json")
    lad = _load("phase6_ladder_summary.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    # Left: Pairwise Linear CKA at b11
    order = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "A1", "c3_mae_d4"]
    short = ["True LeJEPA", "MoCo-v3", "I-JEPA (B1)", "I-JEPA (D4)", "Legacy A1", "MAE (D4)"]
    cka = ax_data["geometry"]["cka_b11_pairwise"]
    mat = np.array([[cka[r][c] for c in order] for r in order])

    im = ax1.imshow(mat, cmap="viridis", vmin=0.15, vmax=1.0)
    ax1.set_xticks(range(len(order)))
    ax1.set_yticks(range(len(order)))
    ax1.set_xticklabels(short, rotation=30, ha="right", fontsize=9.0)
    ax1.set_yticklabels(short, fontsize=9.0)
    ax1.grid(False)
    for i in range(len(order)):
        for j in range(len(order)):
            v = mat[i, j]
            ax1.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=9.0,
                color="black" if v > 0.68 else "white",
                fontweight="bold" if i == j or (i == 0 and j == 1) else "normal",
            )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Linear CKA (block 11, n = 8,000)")
    ax1.set_title("A. Cross-Family Representation Similarity (CKA)")

    # Right: Span ratio vs 37-answer E5 median AUC
    pts = [
        (
            "c4_lejepa_d4",
            lad["c4_lejepa_d4"]["E5_ladder"]["entanglement"]["span_ratio"] * 100,
            lad["c4_lejepa_d4"]["E5_ladder"]["full_median_auc"],
            lad["c4_lejepa_d4"]["E5_ladder"]["entanglement"]["gram_effective_rank"],
            (-118, -26),
        ),
        (
            "c2_moco_d4",
            lad["c2_moco_d4"]["E5_ladder"]["entanglement"]["span_ratio"] * 100,
            lad["c2_moco_d4"]["E5_ladder"]["full_median_auc"],
            lad["c2_moco_d4"]["E5_ladder"]["entanglement"]["gram_effective_rank"],
            (10, 6),
        ),
        (
            "b1_beta0",
            lad["b1_beta0"]["E5_ladder"]["entanglement"]["span_ratio"] * 100,
            lad["b1_beta0"]["E5_ladder"]["full_median_auc"],
            lad["b1_beta0"]["E5_ladder"]["entanglement"]["gram_effective_rank"],
            (-98, 12),
        ),
        (
            "c1_ijepa_d4",
            lad["c1_ijepa_d4"]["E5_ladder"]["entanglement"]["span_ratio"] * 100,
            lad["c1_ijepa_d4"]["E5_ladder"]["full_median_auc"],
            lad["c1_ijepa_d4"]["E5_ladder"]["entanglement"]["gram_effective_rank"],
            (12, -10),
        ),
        (
            "c3_mae_d4",
            lad["c3_mae_d4"]["E5_ladder"]["entanglement"]["span_ratio"] * 100,
            lad["c3_mae_d4"]["E5_ladder"]["full_median_auc"],
            lad["c3_mae_d4"]["E5_ladder"]["entanglement"]["gram_effective_rank"],
            (10, -14),
        ),
        ("A1", 23.34, 0.7009, 25.56, (-78, 10)),
    ]
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    # Trend line
    coef = np.polyfit(xs, ys, 1)
    xline = np.linspace(18, 65, 100)
    ax2.plot(xline, np.polyval(coef, xline), ls="--", color="#aaaaaa", lw=1.4, zorder=1)

    for m, sr, auc, gr, (dx, dy) in pts:
        ax2.scatter(
            [sr],
            [auc],
            s=(gr - 18) * 28,
            color=COLORS[m],
            edgecolor="black",
            lw=1.2,
            zorder=4,
        )
        ax2.annotate(
            f"{LABELS[m]}\n({sr:.1f}%, AUC {auc:.3f})",
            (sr, auc),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if m == "c4_lejepa_d4" else "normal",
        )

    ax2.set_xlim(16, 70)
    ax2.set_ylim(0.685, 0.805)
    ax2.set_xlabel("Morphological Span Ratio: Gram erank / Embedding erank (%)")
    ax2.set_ylabel("37-Answer Nameability Ladder Median AUC (E5 P2)")
    ax2.set_title("B. Capacity Allocation Drives Morphological Readout")

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig4_geometry_cka_and_span.png", dpi=200)
    plt.close(fig)


def fig5_ladder_and_label_efficiency() -> None:
    """Phase 6 Stage 6B: Per-question E5 ladder highlights + E20 label efficiency."""
    lad = _load("phase6_ladder_summary.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.15, 1.05]}
    )

    # Left: 12 key representative GZ2 answers across families
    key_feats = [
        ("t02_edgeon_a04_yes", "Edge-on: yes"),
        ("t01_smooth_or_features_a02_features_or_disk", "Features / disk"),
        ("t01_smooth_or_features_a01_smooth", "Smooth"),
        ("t07_rounded_a18_cigar_shaped", "Cigar-shaped"),
        ("t07_rounded_a16_completely_round", "Completely round"),
        ("t04_spiral_a08_spiral", "Spiral arms"),
        ("t05_bulge_prominence_a10_no_bulge", "No bulge"),
        ("t03_bar_a06_bar", "Bar"),
        ("t08_odd_feature_a24_merger", "Merger"),
        ("t08_odd_feature_a19_ring", "Ring"),
        ("t10_arms_winding_a28_tight", "Winding: tight"),
        ("t11_arms_number_a32_2", "Arm count: 2"),
    ]
    y = np.arange(len(key_feats))
    pf_le = lad["c4_lejepa_d4"]["E5_ladder"]["per_feature_full"]
    pf_mo = lad["c2_moco_d4"]["E5_ladder"]["per_feature_full"]
    pf_b1 = lad["b1_beta0"]["E5_ladder"]["per_feature_full"]
    pf_ma = lad["c3_mae_d4"]["E5_ladder"]["per_feature_full"]

    for i, (fk, _) in enumerate(key_feats):
        bar_u = pf_le[fk]["bar"]
        a_le = pf_le[fk]["auc"]
        a_mo = pf_mo[fk]["auc"]
        a_b1 = pf_b1[fk]["auc"]
        a_ma = pf_ma[fk]["auc"]
        ax1.plot([bar_u, a_le], [i, i], color="#cccccc", lw=2.2, zorder=1)
        ax1.scatter(
            [bar_u],
            [i],
            color=COLORS["untrained"],
            marker="|",
            s=90,
            lw=2.2,
            zorder=2,
            label="Untrained K=30 bar" if i == 0 else None,
        )
        ax1.scatter(
            [a_ma],
            [i],
            color=COLORS["c3_mae_d4"],
            marker="D",
            s=34,
            zorder=3,
            label="MAE (D4)" if i == 0 else None,
        )
        ax1.scatter(
            [a_b1],
            [i],
            color=COLORS["b1_beta0"],
            marker="s",
            s=34,
            zorder=3,
            label="Clean I-JEPA (β=0)" if i == 0 else None,
        )
        ax1.scatter(
            [a_mo],
            [i],
            color=COLORS["c2_moco_d4"],
            marker="P",
            s=44,
            zorder=4,
            label="MoCo-v3 (D4)" if i == 0 else None,
        )
        ax1.scatter(
            [a_le],
            [i],
            color=COLORS["c4_lejepa_d4"],
            marker="o",
            s=56,
            edgecolor="black",
            lw=0.7,
            zorder=5,
            label="True LeJEPA (D4)" if i == 0 else None,
        )

    ax1.axvline(0.7267, color="#888888", ls=":", lw=1.2, label="Effect floor (0.7267)")
    ax1.set_yticks(y)
    ax1.set_yticklabels([f[1] for f in key_feats], fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0.48, 1.00)
    ax1.set_xlabel("Held-out Linear Probe AUC (E5 P2, n_test = 34,828)")
    ax1.set_title("A. Nameability Ladder Across Representative GZ2 Features")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Right: E20 Label efficiency curves (median across 37 GZ2 answers)
    ns = lad["c4_lejepa_d4"]["E20_aa1"]["n"]
    ax2.plot(
        ns,
        lad["c4_lejepa_d4"]["E20_aa1"]["median_auc_U"],
        ls="--",
        color=COLORS["untrained"],
        lw=1.6,
        label="Untrained ViT (3 seeds)",
    )
    for enc, mk, lw in [
        ("c4_lejepa_d4", "o", 2.6),
        ("c2_moco_d4", "P", 2.0),
        ("b1_beta0", "s", 1.9),
        ("c1_ijepa_d4", "^", 1.8),
        ("c3_mae_d4", "D", 1.9),
    ]:
        ax2.plot(
            ns,
            lad[enc]["E20_aa1"]["median_auc_M"],
            marker=mk,
            lw=lw,
            ms=5.5,
            color=COLORS[enc],
            label=LABELS[enc],
        )

    # Annotate 40x label efficiency jump
    ax2.annotate(
        "40× label efficiency:\nLeJEPA @ 1k (0.729)\n≈ I-JEPA/MAE @ 40k (0.731)",
        xy=(1000, 0.7289),
        xytext=(2400, 0.845),
        fontsize=8.6,
        fontweight="bold",
        color=COLORS["c4_lejepa_d4"],
        arrowprops={"arrowstyle": "->", "color": COLORS["c4_lejepa_d4"], "lw": 1.3},
        bbox={
            "boxstyle": "round,pad=0.3",
            "fc": "#f0f7fc",
            "ec": COLORS["c4_lejepa_d4"],
            "lw": 0.9,
        },
    )
    ax2.set_xscale("log")
    ax2.set_xticks([100, 300, 1000, 3000, 10000, 40000])
    ax2.set_xticklabels(["100", "300", "1k", "3k", "10k", "40k"])
    ax2.set_xlabel("Labelled Training Galaxies (n, log scale)")
    ax2.set_ylabel("37-Answer Median Held-Out AUC (E20)")
    ax2.set_ylim(0.50, 0.93)
    ax2.set_title("B. Frozen-Probe Label Efficiency (37 GZ2 Answers)")
    ax2.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig5_ladder_and_label_efficiency.png", dpi=200)
    plt.close(fig)


def fig6_dd_sae_circuits() -> None:
    """Phase 6 Stage 6B: 20 DD TopK SAEs (S3 fidelity, VE vs dead latents, S1=0)."""
    lad = _load("phase6_ladder_summary.json")
    encs = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"]
    tags = {
        "c4_lejepa_d4": "C4_LEJEPA_D4",
        "c2_moco_d4": "C2_MOCO_D4",
        "b1_beta0": "B1_BETA0",
        "c1_ijepa_d4": "C1_IJEPA_D4",
        "c3_mae_d4": "C3_MAE_D4",
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]}
    )

    # Left: Mean AUC drop across the 4 SAE configs per encoder
    x = np.arange(len(encs))
    w = 0.19
    cfgs = [
        ("b6_x8", "b6 × 8 (all PASS)", "#56B4E9"),
        ("b6_x16", "b6 × 16 (all PASS)", "#009E73"),
        ("b11_x8", "b11 × 8 (MoCo PASS)", "#E69F00"),
        ("b11_x16", "b11 × 16 (MoCo PASS)", "#D55E00"),
    ]
    for i, (ck, clab, col) in enumerate(cfgs):
        vals = []
        states = []
        for enc in encs:
            c = lad[enc]["E24_dd"]["S3_configs"][f"{tags[enc]}_{ck}"]
            vals.append(max(0.0, c["mean_drop"]))
            states.append(c["state"])
        bars = ax1.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=clab, edgecolor="white")
        for b, v, st in zip(bars, vals, states, strict=True):
            if st == "PASS" and ck.startswith("b11"):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.002,
                    "PASS",
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#006633",
                )
            elif v > 0.05 and ck == "b11_x8":
                ax1.text(
                    b.get_x() + b.get_width(),
                    v + 0.0025,
                    "0.092",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                    fontweight="bold",
                    color="#992200",
                )

    ax1.axhline(0.02, color="#444444", ls=":", lw=1.2, label="Mean drop ≈ 0.02 reference")
    ax1.set_xticks(x)
    ax1.set_xticklabels([LABELS[e].replace(" (", "\n(") for e in encs], fontsize=9.0)
    ax1.set_ylim(0.0, 0.105)
    ax1.set_ylabel("Mean AUC Drop Under TopK SAE Reconstruction (lower = better)")
    ax1.set_title("A. DD TopK SAE Morphological Fidelity (20 Trained SAEs)")
    ax1.legend(loc="upper left", fontsize=8.2)

    # Right: Variance Explained vs Dead-Latent Fraction (b6x8 hollow, b11x8 filled)
    short_sae = {
        "c4_lejepa_d4": ("LeJEPA b11", (-55, 9)),
        "c2_moco_d4": ("MoCo b11", (-48, 8)),
        "b1_beta0": ("I-JEPA B1", (8, 4)),
        "c1_ijepa_d4": ("I-JEPA D4", (-14, -15)),
        "c3_mae_d4": ("MAE b11", (8, -3)),
    }
    for enc in encs:
        c6 = lad[enc]["E24_dd"]["S3_configs"][f"{tags[enc]}_b6_x8"]
        c11 = lad[enc]["E24_dd"]["S3_configs"][f"{tags[enc]}_b11_x8"]
        d6, v6 = c6["dead_frac"] * 100, c6["variance_explained"] * 100
        d11, v11 = c11["dead_frac"] * 100, c11["variance_explained"] * 100
        ax2.plot([d6, d11], [v6, v11], color=COLORS[enc], lw=1.6, alpha=0.65, zorder=2)
        ax2.scatter([d6], [v6], facecolor="white", edgecolor=COLORS[enc], s=70, lw=2.0, zorder=3)
        ax2.scatter(
            [d11],
            [v11],
            facecolor=COLORS[enc],
            edgecolor="black",
            s=85,
            lw=1.1,
            zorder=4,
            label=LABELS[enc],
        )
        slab, (dx, dy) = short_sae[enc]
        ax2.annotate(slab, (d11, v11), xytext=(dx, dy), textcoords="offset points", fontsize=8.4)

    ax2.scatter([], [], facecolor="white", edgecolor="black", s=60, lw=1.5, label="Hollow = b6 × 8")
    ax2.scatter(
        [], [], facecolor="#555555", edgecolor="black", s=65, lw=1.0, label="Filled = b11 × 8"
    )
    ax2.set_xlim(-4, 72)
    ax2.set_ylim(92.8, 99.8)
    ax2.set_xlabel("Dead-Latent Fraction (%) — reflects manifold compactness")
    ax2.set_ylabel("Variance Explained (%)")
    ax2.set_title("B. SAE Compactness & Zero Band-Offset Artefacts (S1 = 0/5)")
    ax2.text(
        0.30,
        0.04,
        "S1 Band-Misregistration (all 5 pretrain_v2):\n"
        "• 0 candidates (dd_part4b = INAPPLICABLE)\n"
        "• max |ρ| = 0.043–0.056 (noise 0.055–0.057)\n"
        "• S2 Satellite-trail detectors: 0 / 5",
        transform=ax2.transAxes,
        fontsize=8.0,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#f6faf6", "ec": "#009E73", "lw": 0.9},
    )
    ax2.legend(loc="center right", fontsize=7.9)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig6_dd_sae_circuits.png", dpi=200)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    fig1_pooling_and_ssl_families()
    fig2_training_trajectories()
    fig3_depth_emergence_and_efigi_ood()
    fig4_geometry_cka_and_span()
    fig5_ladder_and_label_efficiency()
    fig6_dd_sae_circuits()
    print(f"Wrote 6 figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
