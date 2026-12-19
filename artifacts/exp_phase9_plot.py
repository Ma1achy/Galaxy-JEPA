"""Generate Fig 13: Phase 9 16D Platonic Galaxy Subspace 4-panel publication figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/exp_v1/phase9_subspace.json").read_text())
OUT_FIG = ROOT / "assets/exp_v1/fig13_phase9_platonic_subspace.png"


def main() -> None:
    p12 = DATA["pillar12_rank_sweep"]
    p3 = DATA["pillar3_reverse_engineering"]
    p4 = DATA["pillar4_residual_decomposition"]
    p5 = DATA["pillar5_training_evolution"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.8), dpi=170)
    plt.subplots_adjust(hspace=0.36, wspace=0.26)

    # Panel A: Full Rank Sweep k = 1..64..384 (log x-axis) across 3 LeJEPA pairs + Ridge control
    ax = axes[0, 0]
    specs = [
        ("c4_lejepa_d4_to_zoobot_convnext_small", "LeJEPA → Zoobot-S (Procrustes)", "#005b96", "-"),
        ("c4_lejepa_d4_to_dinov2_vits14", "LeJEPA → DINOv2 (Procrustes)", "#d35400", "-"),
        ("c4_lejepa_d4_to_c2_moco_d4", "LeJEPA → MoCo-v3 (Procrustes)", "#8e44ad", "-"),
    ]
    for pkey, lbl, col, ls in specs:
        rows = p12["pair_sweeps"][pkey]
        ks = [r["k"] for r in rows]
        vs = [r["procrustes_xfer_auc"] for r in rows]
        ax.plot(ks, vs, label=lbl, color=col, ls=ls, lw=2.1)
        best = max(rows, key=lambda r: r["procrustes_xfer_auc"])
        ax.scatter([best["k"]], [best["procrustes_xfer_auc"]], color=col, s=46, zorder=5, edgecolor="white", lw=1.0)

    # Also plot Ridge control on Zoobot -> LeJEPA
    z_rows = p12["pair_sweeps"]["zoobot_convnext_small_to_c4_lejepa_d4"]
    ax.plot(
        [r["k"] for r in z_rows],
        [r["ridge_xfer_auc"] for r in z_rows],
        label="Zoobot-S → LeJEPA (Ridge control)",
        color="#27ae60",
        ls="--",
        lw=2.0,
    )
    ax.axvspan(12, 16, color="#005b96", alpha=0.10, label="Intrinsic ID Peak (k = 12–16)")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 14, 32, 64, 128, 384])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Subspace Rank k (log scale)")
    ax.set_ylabel("Zero-Shot Transfer AUC (8 Headline Targets)")
    ax.set_title("A. Full Rank Sweep (k = 1..384): Procrustes Peaks at k = 12–14", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Residual Decomposition z = z_shared(16D) + z_residual (LeJEPA & Zoobot)
    ax = axes[0, 1]
    cats = ["Common\nMorph (AUC)", "Rare\nMorph (AUC)", "Merger\n(AUC)", "Dust Lane\n(AUC)", "Star/Art\n(AUC)", "PetroSus\n(AUC)"]
    l4 = p4["c4_lejepa_d4"]
    z4 = p4["zoobot_convnext_small"]
    l_16 = [
        l4["summary"]["common_auc_shared_16d"],
        l4["summary"]["rare_auc_shared_16d"],
        l4["rare_morphology"]["merger"]["shared_16d"],
        l4["rare_morphology"]["dust_lane"]["shared_16d"],
        l4["rare_morphology"]["star_or_art"]["shared_16d"],
        l4["observational_nuisances"]["petrorad_suspect_auc"]["shared_16d"],
    ]
    l_res = [
        l4["summary"]["common_auc_residual"],
        l4["summary"]["rare_auc_residual"],
        l4["rare_morphology"]["merger"]["residual"],
        l4["rare_morphology"]["dust_lane"]["residual"],
        l4["rare_morphology"]["star_or_art"]["residual"],
        l4["observational_nuisances"]["petrorad_suspect_auc"]["residual"],
    ]
    z_16 = [
        z4["summary"]["common_auc_shared_16d"],
        z4["summary"]["rare_auc_shared_16d"],
        z4["rare_morphology"]["merger"]["shared_16d"],
        z4["rare_morphology"]["dust_lane"]["shared_16d"],
        z4["rare_morphology"]["star_or_art"]["shared_16d"],
        z4["observational_nuisances"]["petrorad_suspect_auc"]["shared_16d"],
    ]
    z_res = [
        z4["summary"]["common_auc_residual"],
        z4["summary"]["rare_auc_residual"],
        z4["rare_morphology"]["merger"]["residual"],
        z4["rare_morphology"]["dust_lane"]["residual"],
        z4["rare_morphology"]["star_or_art"]["residual"],
        z4["observational_nuisances"]["petrorad_suspect_auc"]["residual"],
    ]
    xb = np.arange(len(cats))
    wb = 0.20
    ax.bar(xb - 1.5 * wb, l_16, wb, label="LeJEPA 16D (96.5% var)", color="#005b96")
    ax.bar(xb - 0.5 * wb, l_res, wb, label="LeJEPA 368D Residual", color="#85c1e9")
    ax.bar(xb + 0.5 * wb, z_16, wb, label="Zoobot 16D (83.7% var)", color="#1e8449")
    ax.bar(xb + 1.5 * wb, z_res, wb, label="Zoobot 752D Residual", color="#82e0aa")
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0.50, 1.03)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("B. Residual Decomposition: z = z_shared(16D) + z_residual", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.3, ncol=2, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: CCA Canonical Correlations (LeJEPA <-> Zoobot) & Intrinsic Dimensionality
    ax = axes[1, 0]
    ccas = p3["cca_test_canonical_correlations_16"]
    xc = np.arange(1, len(ccas) + 1)
    bars = ax.bar(xc, ccas, color="#2980b9", alpha=0.88, width=0.68)
    top_ann = [
        (1, ccas[0] + 0.02, "Incl.\n(expAB)"),
        (2, ccas[1] + 0.02, "Size/\nMag"),
        (3, ccas[2] + 0.02, "SNR &\nSpiral"),
        (4, ccas[3] + 0.02, "SNR &\nz"),
    ]
    for xi, yi, txt in top_ann:
        ax.text(xi, yi, txt, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1a5276")
    ax.set_xticks(xc)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Canonical Variate Index (LeJEPA ↔ Zoobot-S)")
    ax.set_ylabel("Held-Out Test Canonical Correlation (ρ)")
    ax.set_title("C. Shared 16D Platonic Basis (CCA) & Intrinsic Dimensionality", fontweight="bold", fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    # Inset box with TwoNN / erank
    id_lines = [
        "Intrinsic Dim (erank / TwoNN):",
        f"• LeJEPA: {p3['intrinsic_dimensionality']['c4_lejepa_d4']['erank']:.1f} / {p3['intrinsic_dimensionality']['c4_lejepa_d4']['twonn_id']:.1f}",
        f"• Zoobot-S: {p3['intrinsic_dimensionality']['zoobot_convnext_small']['erank']:.1f} / {p3['intrinsic_dimensionality']['zoobot_convnext_small']['twonn_id']:.1f}",
        f"• MoCo-v3: {p3['intrinsic_dimensionality']['c2_moco_d4']['erank']:.1f} / {p3['intrinsic_dimensionality']['c2_moco_d4']['twonn_id']:.1f}",
        f"• DINOv2: {p3['intrinsic_dimensionality']['dinov2_vits14']['erank']:.1f} / {p3['intrinsic_dimensionality']['dinov2_vits14']['twonn_id']:.1f}",
    ]
    ax.text(
        0.54,
        0.95,
        "\n".join(id_lines),
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8f9fa", "edgecolor": "#bdc3c7"},
    )

    # Panel D: Training-Time Subspace Evolution (ep 0.5 -> 4.0)
    ax = axes[1, 1]
    tr = p5["trajectory"]
    eps = [r["epoch"] for r in tr]
    ov = [r["subspace_overlap_with_ep4"] for r in tr]
    cka = [r["cka_zoobot_full"] for r in tr]
    l1 = ax.plot(eps, ov, "o-", color="#005b96", lw=2.3, ms=5.5, label="16D Subspace Overlap w/ ep4.0")
    ax.set_xlabel("c4_lejepa_d4 Pretraining Epoch")
    ax.set_ylabel("Subspace Overlap  (1/16 ‖U_tᵀ U_4‖_F²)", color="#005b96")
    ax.tick_params(axis="y", labelcolor="#005b96")
    ax.set_ylim(0.55, 1.03)
    ax.axvline(2.0, color="#7f8c8d", ls=":", lw=1.2)
    ax.text(2.04, 0.58, "Subspace locks\nby ep 2.0 (95.7%)", fontsize=7.8, color="#555")
    ax.grid(alpha=0.25)

    ax_r = ax.twinx()
    l2 = ax_r.plot(eps, cka, "s--", color="#c0392b", lw=2.1, ms=5.2, label="CKA vs. Supervised Zoobot-S")
    ax_r.set_ylabel("Linear CKA vs. Supervised Zoobot-S", color="#c0392b")
    ax_r.tick_params(axis="y", labelcolor="#c0392b")
    ax_r.set_ylim(0.20, 0.36)

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=7.8)
    ax.set_title("D. Training-Time Convergence: Subspace Lock-In & Zoobot Alignment", fontweight="bold", fontsize=10)

    fig.suptitle(
        "Phase 9: The 16-Dimensional Platonic Galaxy Subspace — Rank Sweep, Residual Decomposition & Evolution",
        fontsize=12.4,
        fontweight="bold",
        y=0.98,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
