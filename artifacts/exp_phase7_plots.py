"""Generate publication figures (fig7..fig9) for Phase 7 (Plato's Key + DECaLS Referee)."""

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

SHORT = {
    "c4_lejepa_d4": "True LeJEPA",
    "c2_moco_d4": "MoCo-v3",
    "b1_beta0": "I-JEPA (B1)",
    "c1_ijepa_d4": "I-JEPA (D4)",
    "c3_mae_d4": "MAE (D4)",
    "zoobot_convnext_nano": "Zoobot-Nano",
    "zoobot_convnext_small": "Zoobot-Small",
    "zoobot_maxvit_small": "Zoobot-MaxViT",
    "dinov2_vits14": "DINOv2 (Nat)",
}

COLORS = {
    "c4_lejepa_d4": "#0072B2",
    "c2_moco_d4": "#E69F00",
    "b1_beta0": "#009E73",
    "c1_ijepa_d4": "#56B4E9",
    "c3_mae_d4": "#D55E00",
    "zoobot_convnext_nano": "#882255",
    "zoobot_convnext_small": "#AA4499",
    "zoobot_maxvit_small": "#CC6677",
    "dinov2_vits14": "#555555",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.0,
            "axes.titlesize": 11.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def fig7_prh_and_platos_key() -> None:
    d = json.loads((EXP_DIR / "phase7_platos_key.json").read_text())
    order = [
        "zoobot_convnext_small",
        "zoobot_convnext_nano",
        "zoobot_maxvit_small",
        "c4_lejepa_d4",
        "c2_moco_d4",
        "b1_beta0",
        "c1_ijepa_d4",
        "c3_mae_d4",
        "dinov2_vits14",
    ]
    labels = [SHORT[m] for m in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.0))

    # Left: 9x9 Linear CKA
    cka = np.array([[d["cka"][r][c] for c in order] for r in order])
    im1 = ax1.imshow(cka, cmap="viridis", vmin=0.05, vmax=1.0)
    ax1.set_xticks(range(len(order)))
    ax1.set_yticks(range(len(order)))
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.8)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.grid(False)
    for i in range(len(order)):
        for j in range(len(order)):
            v = cka[i, j]
            ax1.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color="black" if v > 0.65 else "white",
                fontweight="bold" if (i == 3 and j in (0, 1)) or i == j else "normal",
            )
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04).set_label("Linear CKA (n = 2,000 test)")
    ax1.set_title("A. Cross-Architecture PRH Alignment (Linear CKA)")

    # Right: 9x9 Plato's Key Zero-Shot Probe Transfer
    xf = np.array([[d["platos_key_transfer_8"][r][c] for c in order] for r in order])
    im2 = ax2.imshow(xf, cmap="magma", vmin=0.55, vmax=0.98)
    ax2.set_xticks(range(len(order)))
    ax2.set_yticks(range(len(order)))
    ax2.set_xticklabels(labels, rotation=38, ha="right", fontsize=8.8)
    ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.grid(False)
    for i in range(len(order)):
        for j in range(len(order)):
            v = xf[i, j]
            ax2.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color="black" if v > 0.85 else "white",
                fontweight="bold" if i == j or (i == 3 and j in (0, 8)) else "normal",
            )
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04).set_label(
        "Zero-Shot Probe Median AUC (8 GZ2 targets)"
    )
    ax2.set_xlabel("Recipient Model (Frozen Native Probes)")
    ax2.set_ylabel("Donor Model (Procrustes-Rotated)")
    ax2.set_title("B. Plato's Key Zero-Shot Transfer (Orthogonal Procrustes)")

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig7_phase7_prh_and_platos_key.png", dpi=200)
    plt.close(fig)


def fig8_causal_patching_and_pca() -> None:
    d = json.loads((EXP_DIR / "phase7_platos_key.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    # Left: Mid-layer b6 causal activation patching
    patch = d["midlayer_b6_causal_patching"]
    pairs = [
        ("c4_lejepa_d4->b1_beta0", "LeJEPA → I-JEPA"),
        ("c4_lejepa_d4->c2_moco_d4", "LeJEPA → MoCo-v3"),
        ("b1_beta0->c1_ijepa_d4", "I-JEPA(B1) → I-JEPA(D4)"),
        ("b1_beta0->c4_lejepa_d4", "I-JEPA → LeJEPA"),
        ("c4_lejepa_d4->c3_mae_d4", "LeJEPA → MAE"),
        ("c2_moco_d4->c4_lejepa_d4", "MoCo-v3 → LeJEPA"),
    ]
    x = np.arange(len(pairs))
    w = 0.25
    nat = [patch[k]["recipient_native_auc"] for k, _ in pairs]
    swp = [patch[k]["procrustes_b6_swap_auc"] for k, _ in pairs]
    unr = [patch[k]["unrotated_b6_swap_auc"] for k, _ in pairs]

    ax1.bar(x - w, nat, width=w, color="#333333", label="Recipient Native (b1..b11)")
    bars_s = ax1.bar(x, swp, width=w, color="#0072B2", label="Plato's Key b6 Swap (Procrustes)")
    ax1.bar(x + w, unr, width=w, color="#bbbbbb", label="Unrotated b6 Swap (Control)")
    for b, (k, _) in zip(bars_s, pairs, strict=True):
        ret = patch[k]["above_chance_retention"] * 100
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.012,
            f"{ret:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#005b96",
        )
    ax1.axhline(0.5, color="#888888", ls=":", lw=1.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in pairs], rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylim(0.35, 1.04)
    ax1.set_ylabel("Recipient Native Probe Median AUC (n = 600)")
    ax1.set_title("A. Mid-Layer (b6) Causal Activation Patching (% Retention)")
    ax1.legend(loc="upper right", fontsize=8.3)

    # Right: PCA Rank Compression Sweep
    pca = d["pca_compression"]
    dims = ["8", "16", "32", "64", "128", "256", "full"]
    xp = np.arange(len(dims))
    styles = [
        ("zoobot_convnext_small->c4_lejepa_d4", "Zoobot-Small → True LeJEPA", "#AA4499", "o"),
        ("c4_lejepa_d4->c2_moco_d4", "True LeJEPA → MoCo-v3", "#E69F00", "s"),
        ("c4_lejepa_d4->zoobot_convnext_small", "True LeJEPA → Zoobot-Small", "#0072B2", "D"),
        ("dinov2_vits14->c4_lejepa_d4", "DINOv2 (Nat) → True LeJEPA", "#555555", "^"),
    ]
    for key, lbl, col, mk in styles:
        vals = [pca[key][k] for k in dims]
        ax2.plot(xp, vals, marker=mk, lw=2.3, ms=6.0, color=col, label=lbl)

    ax2.annotate(
        "k=16 Platonic peak:\n0.955 (beats native 0.951!)",
        xy=(1, pca["zoobot_convnext_small->c4_lejepa_d4"]["16"]),
        xytext=(2.3, 0.952),
        fontsize=8.3,
        fontweight="bold",
        color="#882255",
        arrowprops={"arrowstyle": "->", "color": "#882255", "lw": 1.2},
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fdf2f8", "ec": "#AA4499", "lw": 0.9},
    )
    ax2.set_xticks(xp)
    ax2.set_xticklabels(dims)
    ax2.set_xlabel("PCA Subspace Dimension (k) Before Orthogonal Procrustes")
    ax2.set_ylabel("Zero-Shot Transfer Median AUC (8 GZ2 targets)")
    ax2.set_ylim(0.58, 0.99)
    ax2.set_title("B. Low-Rank Platonic Subspace Compression (k = 8 .. full)")
    ax2.legend(loc="lower left", fontsize=8.3)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig8_phase7_causal_patching_and_pca.png", dpi=200)
    plt.close(fig)


def fig9_decals_referee() -> None:
    d = json.loads((EXP_DIR / "phase7_decals_referee.json").read_text())
    encs = ["c4_lejepa_d4", "c3_mae_d4", "c2_moco_d4", "c1_ijepa_d4", "b1_beta0"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2))

    # Left: DECaLS Winding Referee (n = 1,454)
    x = np.arange(len(encs))
    w = 0.34
    raw = [d["encoders"][e]["winding_referee"]["raw_spearman"] for e in encs]
    part = [d["encoders"][e]["winding_referee"]["partial_spearman"] for e in encs]
    ax1.bar(x - w / 2, raw, width=w, color="#88CCEE", label="Raw Spearman ρ")
    bars = ax1.bar(
        x + w / 2,
        part,
        width=w,
        color=[COLORS[e] for e in encs],
        label="Partial ρ (visibility controlled)",
    )
    for b, v in zip(bars, part, strict=True):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 0.008,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels([SHORT[e] for e in encs], fontsize=9.2)
    ax1.set_ylim(0.0, 0.60)
    ax1.set_ylabel("Spearman ρ vs Independent DECaLS Winding (n = 1,454)")
    ax1.set_title("A. DECaLS Winding Referee (100% Retention Beyond Visibility)")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right: AUC on SDSS-uncertain galaxies (0.4..0.6) settled by deeper DECaLS imaging
    qs = [
        ("edge_on", "Edge-On\n(n=30)"),
        ("smooth_featured", "Smooth/Feat\n(n=83)"),
        ("bar", "Bar\n(n=45)"),
        ("spiral", "Spiral\n(n=123)"),
    ]
    xq = np.arange(len(qs))
    wq = 0.16
    for i, e in enumerate(["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"]):
        vals = [d["encoders"][e]["paired_sign_tests"][qk]["auc_on_sdss_uncertain"] for qk, _ in qs]
        ax2.bar(xq + (i - 2) * wq, vals, width=wq, color=COLORS[e], label=SHORT[e])
    ax2.axhline(0.5, color="#777777", ls=":", lw=1.2, label="Chance (0.50)")
    ax2.set_xticks(xq)
    ax2.set_xticklabels([ql for _, ql in qs], fontsize=9.2)
    ax2.set_ylim(0.32, 0.92)
    ax2.set_ylabel("AUC Against Deeper DECaLS Truth (SDSS-Only Input!)")
    ax2.set_title("B. SDSS-Uncertain Galaxies Settled by Deeper DECaLS Imaging")
    ax2.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "fig9_phase7_decals_referee.png", dpi=200)
    plt.close(fig)


def main() -> None:
    _style()
    fig7_prh_and_platos_key()
    fig8_causal_patching_and_pca()
    fig9_decals_referee()
    print("Wrote fig7..fig9 to", OUT_DIR)


if __name__ == "__main__":
    main()
