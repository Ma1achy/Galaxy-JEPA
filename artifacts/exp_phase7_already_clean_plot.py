"""Generate Fig 11: Phase 7C 'Neural Networks Are Already Clean' 4-panel figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/exp_v1/phase7_already_clean.json").read_text())
OUT_FIG = ROOT / "assets/exp_v1/fig11_already_clean_audit.png"

SHORT = {
    "c4_lejepa_d4": "LeJEPA",
    "c2_moco_d4": "MoCo-v3",
    "b1_beta0": "I-JEPA (b1)",
    "c1_ijepa_d4": "I-JEPA (c1)",
    "c3_mae_d4": "MAE",
    "zoobot_convnext_small": "Zoobot-CNX-S",
    "zoobot_convnext_nano": "Zoobot-CNX-N",
    "zoobot_maxvit_small": "Zoobot-MaxViT",
    "dinov2_vits14": "DINOv2-S/14",
}


def main() -> None:
    models = DATA["models"]
    ab = DATA["experiment_ab_models"]
    sae = DATA["experiment_c_sae_vs_native"]
    mlp = DATA["experiment_d_vit_mlp_vs_resid"]
    abl = DATA["experiment_e_causal_pole_ablation"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=170)
    plt.subplots_adjust(hspace=0.36, wspace=0.26)

    # Panel A: Best Single Native Neuron vs Random Rotation vs Full Linear Probe (all 9 models)
    ax = axes[0, 0]
    x = np.arange(len(models))
    w = 0.27
    v_full = [ab[m]["summary_8target"]["full_probe_mean"] for m in models]
    v_nat = [ab[m]["summary_8target"]["native_k1_mean"] for m in models]
    v_rot = [ab[m]["summary_8target"]["rot_k1_mean"] for m in models]
    ax.bar(x - w, v_full, w, label="Full Linear Probe", color="#2c3e50", alpha=0.88)
    ax.bar(x, v_nat, w, label="Best Single Native Neuron (k=1)", color="#005b96")
    ax.bar(x + w, v_rot, w, label="Best Single Random-Rotated Axis", color="#e67e22", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in models], rotation=28, ha="right", fontsize=8.3)
    ax.set_ylim(0.55, 1.00)
    ax.set_ylabel("Mean 8-Target ROC-AUC")
    ax.set_title("A. Privileged-Basis Test (9 Models): Native vs. Random Rotation", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: % Coherent Neuron Poles (AUC >= 0.65) Native vs Random Rotation
    ax = axes[0, 1]
    p_nat = [ab[m]["pole_audit_native"]["coherent_rates"]["auc_ge_065"] * 100 for m in models]
    p_rot = [ab[m]["pole_audit_rotated"]["coherent_rates"]["auc_ge_065"] * 100 for m in models]
    w2 = 0.36
    ax.bar(x - w2 / 2, p_nat, w2, label="Native Neuron Poles", color="#16a085")
    ax.bar(x + w2 / 2, p_rot, w2, label="Random-Rotated Poles (Control)", color="#95a5a6")
    ax.axhline(90.0, color="#c0392b", ls="--", lw=1.2, label="Goodfire ~90% Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[m] for m in models], rotation=28, ha="right", fontsize=8.3)
    ax.set_ylim(40, 108)
    ax.set_ylabel("% of Poles with Primary Job (AUC ≥ 0.65)")
    ax.set_title("B. Coherent-Pole Rate: Native ≈ Random Rotation!", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Head-to-Head Native Neurons vs Trained DD TopK SAEs + ViT GELU MLP
    ax = axes[1, 0]
    cats = [
        "LeJEPA\nNative k=1",
        "LeJEPA\nSAE x8 k=1",
        "LeJEPA\nSAE x16 k=1",
        "LeJEPA\nb11 MLP (nat)",
        "LeJEPA\nb11 MLP (rot)",
        "MoCo\nNative k=1",
        "MoCo\nSAE x8 k=1",
        "MoCo\nSAE x16 k=1",
    ]
    vals = [
        sae["c4_lejepa_d4"]["b11_x8"]["native_k1_mean"],
        sae["c4_lejepa_d4"]["b11_x8"]["sae_k1_mean"],
        sae["c4_lejepa_d4"]["b11_x16"]["sae_k1_mean"],
        mlp["c4_lejepa_d4"]["layers"]["b11_mlp"]["native_best1_mean_7target"],
        mlp["c4_lejepa_d4"]["layers"]["b11_mlp"]["rot_best1_mean_7target"],
        sae["c2_moco_d4"]["b11_x8"]["native_k1_mean"],
        sae["c2_moco_d4"]["b11_x8"]["sae_k1_mean"],
        sae["c2_moco_d4"]["b11_x16"]["sae_k1_mean"],
    ]
    cols = [
        "#005b96",
        "#7fb3d5",
        "#a9cce3",
        "#1f618d",
        "#e67e22",
        "#8e44ad",
        "#bb8fce",
        "#d2b4de",
    ]
    xc = np.arange(len(cats))
    bars = ax.bar(xc, vals, color=cols, width=0.62)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.8, rotation=18, ha="right")
    ax.set_ylim(0.62, 0.92)
    ax.set_ylabel("Best Single-Unit ROC-AUC")
    ax.set_title("C. Native Neurons Beat TopK SAEs; b11 GELU MLP +0.010 vs. Rot", fontweight="bold", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Causal Pole Ablation ("Santa Test" for Galaxies) — clamp top-3 native vs rotated
    ax = axes[1, 1]
    t_names = ["smooth", "edge_on", "bar", "spiral"]
    xd = np.arange(len(t_names))
    w3 = 0.25
    l_nat = [abl["c4_lejepa_d4"][t]["ablations"]["k3"]["native_drop"] for t in t_names]
    z_nat = [abl["zoobot_convnext_small"][t]["ablations"]["k3"]["native_drop"] for t in t_names]
    m_nat = [abl["c2_moco_d4"][t]["ablations"]["k3"]["native_drop"] for t in t_names]
    ax.bar(xd - w3, l_nat, w3, label="LeJEPA (clamp top-3 native)", color="#005b96")
    ax.bar(xd, z_nat, w3, label="Zoobot-CNX-S (clamp top-3 native)", color="#27ae60")
    ax.bar(xd + w3, m_nat, w3, label="MoCo-v3 (clamp top-3 native)", color="#8e44ad")
    ax.axhline(0.0, color="#333", lw=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels(["Smooth", "Edge-On", "Bar", "Spiral"], fontsize=9)
    ax.set_ylabel("Target Prob. Drop (ΔP)")
    ax.set_title("D. Causal Top-3 Pole Ablation ('Santa Test'): Redundant Distributed Coding", fontweight="bold", fontsize=10)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 7C: Testing 'Neural Networks Are Already Clean' (Goodfire) Across 9 Galaxy Models, SAEs & ViT MLPs",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
