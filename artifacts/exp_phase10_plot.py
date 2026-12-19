"""Generate Fig 16: Phase 10 Anatomy of the Platonic Subspace (6-panel flagship figure)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/exp_v1/phase10_flagship5.json").read_text())
OUT_FIG = ROOT / "assets/exp_v1/fig16_phase10_anatomy.png"


def main() -> None:
    e1 = DATA["exp1_spectral_tomography"]
    e2 = DATA["exp2_nuisance_conditioned_platos_key"]
    e3 = DATA["exp3_multi_model_consensus"]
    e4 = DATA["exp4_goodfire_null_hierarchy"]
    e5 = DATA["exp5_b6_causal_subspace"]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.2), dpi=170)
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Spectral Information Tomography (LeJEPA 7 PCA bands)
    ax = axes[0, 0]
    bands = e1["c4_lejepa_d4"]["independent_bands"]
    b_labels = ["1–4", "5–8", "9–16", "17–32", "33–64", "65–128", "129–384"]
    metrics = ["common_auc", "rare_auc", "merger_auc", "petro_suspect_auc", "expAB_r", "snr_r"]
    m_labels = ["Common\n(AUC)", "Rare\n(AUC)", "Merger\n(AUC)", "PetroSus\n(AUC)", "expAB_r\n(R²)", "SNR_r\n(R²)"]
    mat = np.array([[b[m] for b in bands] for m in metrics], dtype=np.float32)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.95, aspect="auto")
    ax.set_xticks(range(len(b_labels)))
    ax.set_xticklabels(b_labels, fontsize=7.8, rotation=22, ha="right")
    ax.set_yticks(range(len(m_labels)))
    ax.set_yticklabels(m_labels, fontsize=7.8)
    for r in range(len(metrics)):
        for c in range(len(b_labels)):
            v = mat[r, c]
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.1, color="white" if v > 0.55 else "#111", fontweight="bold")
    ax.set_title("A. Spectral Information Tomography\n(LeJEPA Independent PCA Bands)", fontweight="bold", fontsize=9.6)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Nuisance-Conditioned Plato's Key (N0 -> N1 -> N2 -> N3)
    ax = axes[0, 1]
    n_keys = ["N0_raw", "N1_obs_only", "N2_obs_phot_z", "N3_maximal_with_size"]
    n_lbls = ["N0:\nRaw", "N1:\n−PSF,SNR", "N2:\n−Mag,z", "N3:\n−Size"]
    x = np.arange(len(n_keys))
    w = 0.25
    lz_xfr = [e2[k]["pairs"]["c4_lejepa_d4_to_zoobot_convnext_small"]["procrustes_16d_xfer_auc"] for k in n_keys]
    lz_nat = [e2[k]["pairs"]["c4_lejepa_d4_to_zoobot_convnext_small"]["native_16d_auc"] for k in n_keys]
    ld_xfr = [e2[k]["pairs"]["c4_lejepa_d4_to_dinov2_vits14"]["procrustes_16d_xfer_auc"] for k in n_keys]
    ax.bar(x - w, lz_xfr, w, label="LeJEPA → Zoobot-S (16D)", color="#005b96")
    ax.bar(x, lz_nat, w, label="LeJEPA Native (16D)", color="#7fb3d5")
    ax.bar(x + w, ld_xfr, w, label="LeJEPA → DINOv2 (16D)", color="#e67e22")
    ax.set_xticks(x)
    ax.set_xticklabels(n_lbls, fontsize=8.0)
    ax.set_ylim(0.55, 0.96)
    ax.set_ylabel("Locked Confirm 8-Target AUC")
    ax.set_title("B. Nuisance-Conditioned Plato's Key\n(Alignment Survives Nuisance Removal!)", fontweight="bold", fontsize=9.6)
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: 9-Model Consensus Anchor Efficiency + LOMO
    ax = axes[0, 2]
    ac = e3["p10_4_anchor_efficiency"]
    ns = [r["n_anchor"] for r in ac]
    ms = [r["xfer_auc_mean"] for r in ac]
    sds = [r["xfer_auc_std"] for r in ac]
    ax.errorbar(ns, ms, yerr=sds, fmt="o-", color="#005b96", lw=2.2, ms=5.5, capsize=3, label="LeJEPA → Zoobot-S (k=16)")
    ax.axhline(e3["p10_2_lomo_zero_shot"]["zoobot_convnext_small"], color="#27ae60", ls="--", lw=1.4, label=f"LOMO hold-out Zoobot-S ({e3['p10_2_lomo_zero_shot']['zoobot_convnext_small']:.3f})")
    ax.axhline(e3["p10_2_lomo_zero_shot"]["c4_lejepa_d4"], color="#8e44ad", ls=":", lw=1.5, label=f"LOMO hold-out LeJEPA ({e3['p10_2_lomo_zero_shot']['c4_lejepa_d4']:.3f})")
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 64, 256, 1024, 2500])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.75, 0.92)
    ax.set_xlabel("Unlabelled Anchor Galaxies (N)")
    ax.set_ylabel("Zero-Shot Transfer AUC")
    ax.set_title("C. 9-Model Consensus: Anchor Efficiency\n& Leave-One-Model-Out (LOMO)", fontweight="bold", fontsize=9.6)
    ax.legend(fontsize=7.2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel D: Goodfire Null-Model Hierarchy (Discovery -> Locked Confirm!)
    ax = axes[1, 0]
    null_keys = ["native", "haar_rotated", "lowrank16_gauss_null", "pca_whitened_rotated", "label_permuted"]
    null_lbls = ["Native\nNeurons", "Haar\nRotated", "LowRank-16\nGauss Null", "PCA\nWhitened", "Label\nPermuted"]
    xd = np.arange(len(null_keys))
    wd = 0.36
    l_v = [e4["c4_lejepa_d4"][k]["confirm_ge_065"] * 100 for k in null_keys]
    z_v = [e4["zoobot_convnext_small"][k]["confirm_ge_065"] * 100 for k in null_keys]
    b1 = ax.bar(xd - wd / 2, l_v, wd, label="True LeJEPA (384D)", color="#005b96")
    b2 = ax.bar(xd + wd / 2, z_v, wd, label="Zoobot-CNX-S (768D)", color="#16a085")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(null_lbls, fontsize=7.8)
    ax.set_ylim(0, 114)
    ax.set_ylabel("% Coherent Poles (Locked Confirm ≥ 0.65)")
    ax.set_title("D. Goodfire Null Hierarchy: Low-Rank\nAnisotropy Explains ~99% of Clean Poles", fontweight="bold", fontsize=9.6)
    ax.legend(fontsize=7.4, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel E: Live b6 Token-Level Causal Subspace Ablation (P10.11)
    ax = axes[1, 1]
    ab = e5["p10_11_ablation"]
    ab_keys = ["clean_b6", "keep_core_k16", "ablate_rand_k16", "ablate_core_k16", "keep_core_k32", "ablate_core_k32"]
    ab_lbls = ["Clean\nb6", "Keep\nCore16", "Ablate\nRand16", "Ablate\nCore16", "Keep\nCore32", "Ablate\nCore32"]
    ab_cols = ["#2c3e50", "#005b96", "#27ae60", "#c0392b", "#2980b9", "#e74c3c"]
    ab_vals = [ab[k]["mean"] for k in ab_keys]
    xe = np.arange(len(ab_keys))
    bars = ax.bar(xe, ab_vals, color=ab_cols, width=0.60)
    for bar, v in zip(bars, ab_vals, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xe)
    ax.set_xticklabels(ab_lbls, fontsize=7.8)
    ax.set_ylim(0.40, 1.04)
    ax.set_ylabel("6-Target Mean AUC (Frozen b7..b11)")
    ax.set_title("E. Live Mid-Layer (b6) Causal Ablation:\nCore16 vs. Random Rank-16 Subspace", fontweight="bold", fontsize=9.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Live b6 Core16 vs Residual368 Interchange Double Dissociation (P10.12)
    ax = axes[1, 2]
    ic = e5["p10_12_interchange"]["summary"]
    xf = np.arange(2)
    wf = 0.34
    donor_r = [ic["swap_core_corr_with_donor"], ic["swap_res_corr_with_donor"]]
    recip_r = [ic["swap_core_corr_with_recip"], ic["swap_res_corr_with_recip"]]
    bf1 = ax.bar(xf - wf / 2, donor_r, wf, label="Correlation w/ Donor (B)", color="#e67e22")
    bf2 = ax.bar(xf + wf / 2, recip_r, wf, label="Correlation w/ Recipient (A)", color="#005b96")
    for bars in (bf1, bf2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels(["Swap b6 Core16\n(Donor Core + Recip Res)", "Swap b6 Res368\n(Recip Core + Donor Res)"], fontsize=8.3)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Downstream Prob. Correlation (r)")
    ax.set_title("F. Live b6 Interchange Intervention:\nClean Causal Double Dissociation", fontweight="bold", fontsize=9.6)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 10 — Anatomy of the Platonic Subspace: Five Flagship Experiments (Locked 3-Way Split)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
