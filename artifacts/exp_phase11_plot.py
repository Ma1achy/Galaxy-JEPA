"""Generate Fig 17: Phase 11 Semantic Mechanics (4-panel publication figure)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "docs/exp_v1/phase11_semantic_mechanics.json").read_text())
OUT_FIG = ROOT / "assets/exp_v1/fig17_phase11_semantic_mechanics.png"


def main() -> None:
    p1 = DATA["priority1_energy_controls"]
    p2 = DATA["priority2_causal_rank_sweep"]
    p3 = DATA["priority3_within_model_Cij"]
    p4 = DATA["priority4_cross_model_transplantation"]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.8), dpi=170)
    plt.subplots_adjust(hspace=0.38, wspace=0.28)

    # Panel A: Priority 1 — Energy-Matched & Norm-Preserving Causal Controls
    ax = axes[0, 0]
    keys = [
        "clean_b6",
        "ablate_rand16",
        "energy_matched_isotropic",
        "keep_core16",
        "ablate_core16",
        "ablate_core16_norm_preserved",
        "energy_matched_random_subspace",
    ]
    lbls = [
        "Clean\nb6",
        "Ablate\nRand16",
        "Energy-Match\nIsotropic\n(−84.7%)",
        "Keep ONLY\nCore16\n(84.7% E)",
        "Ablate\nCore16",
        "Ablate Core16\n(Norm-Restored)",
        "Energy-Match\nRand (k=326!)",
    ]
    cols = ["#2c3e50", "#27ae60", "#16a085", "#005b96", "#c0392b", "#922b21", "#e67e22"]
    vals = [p1[k]["mean"] for k in keys]
    xa = np.arange(len(keys))
    bars = ax.bar(xa, vals, color=cols, width=0.62)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xa)
    ax.set_xticklabels(lbls, fontsize=7.2)
    ax.set_ylim(0.55, 1.00)
    ax.set_ylabel("5-Target Mean AUC (Frozen b7..b10)")
    ax.set_title("A. Energy-Matched & Norm-Preserving Controls at b6", fontweight="bold", fontsize=9.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Priority 2 (P11.1) — Causal Rank Sweep S(k) & N(k)
    ax = axes[0, 1]
    rows = p2["rows"]
    ks = [r["k"] for r in rows]
    sk = [r["sufficiency_S"] for r in rows]
    nk = [r["necessity_N"] for r in rows]
    vk = [r["var_frac"] for r in rows]
    ax.plot(ks, sk, "o-", color="#005b96", lw=2.3, ms=5.0, label="Causal Sufficiency S(k) [Keep k]")
    ax.plot(ks, nk, "s--", color="#c0392b", lw=2.1, ms=4.8, label="Causal Necessity N(k) [Remove k]")
    ax.plot(ks, vk, ":", color="#7f8c8d", lw=1.8, label="b6 Token Variance Fraction")
    ax.axhline(0.90, color="#27ae60", ls=":", lw=1.2)
    ax.axvline(p2["d_causal_90"], color="#27ae60", ls="--", lw=1.2, label=f"d_causal(90%) = {p2['d_causal_90']}")
    ax.axvline(p2["d_causal_95"], color="#8e44ad", ls="--", lw=1.2, label=f"d_causal(95%) = {p2['d_causal_95']}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 24, 32, 48, 64, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel("Subspace Rank k at blocks[6] (log2 scale)")
    ax.set_ylabel("Normalised Causal Score")
    ax.set_title("B. Causal Rank Sweep (P11.1): d_causal(90%) = 24, d_causal(95%) = 48", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Priority 3 (P11.4) — 5x5 Within-LeJEPA Rank-1 Causal Interaction Matrix C_ij
    ax = axes[1, 0]
    ckeys = DATA["meta"]["concepts"]
    cmat = np.array([[p3["causal_interaction_Cij"][a][b] for b in ckeys] for a in ckeys], dtype=np.float32)
    im = ax.imshow(cmat, cmap="RdBu_r", vmin=-0.18, vmax=0.18)
    ax.set_xticks(range(len(ckeys)))
    ax.set_xticklabels(ckeys, fontsize=8.5, rotation=20, ha="right")
    ax.set_yticks(range(len(ckeys)))
    ax.set_yticklabels([f"do({c})" for c in ckeys], fontsize=8.5)
    for r in range(len(ckeys)):
        for c in range(len(ckeys)):
            v = cmat[r, c]
            ax.text(c, r, f"{v:+.3f}", ha="center", va="center", fontsize=7.6, color="white" if abs(v) > 0.10 else "#111", fontweight="bold")
    ax.set_xlabel("Downstream Output Concept ΔP(y_j)")
    ax.set_ylabel("Rank-1 b6 Intervention do(c_i)")
    ax.set_title("C. Within-LeJEPA 5×5 Causal Interaction Matrix C_ij (P11.4)", fontweight="bold", fontsize=9.8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel D: Priority 4 (P11.5) — Cross-Model Causal Concept Transplantation (LeJEPA -> MoCo-v3)
    ax = axes[1, 1]
    l2m = p4["LeJEPA_to_MoCo"]["concepts"]
    xd = np.arange(len(ckeys))
    wd = 0.27
    on_s = [l2m[c]["on_target_shift"] for c in ckeys]
    off_s = [l2m[c]["mean_abs_offtarget"] for c in ckeys]
    rnd_s = [l2m[c]["random_dir_control_shift"] for c in ckeys]
    b1 = ax.bar(xd - wd, on_s, wd, label="On-Target Shift ΔP (LeJEPA → MoCo)", color="#005b96")
    ax.bar(xd, off_s, wd, label="Mean |Off-Target| Drift", color="#95a5a6")
    ax.bar(xd + wd, rnd_s, wd, label="Norm-Matched Random-Dir Control", color="#e67e22")
    for bar, c in zip(b1, ckeys, strict=True):
        pct = l2m[c]["frac_of_gap_bridged"] * 100
        y_txt = max(bar.get_height(), 0.0) + 0.012
        ax.text(bar.get_x() + bar.get_width() / 2, y_txt, f"{pct:.0f}%\ngap", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#005b96")
    ax.axhline(0, color="#333", lw=0.9)
    ax.set_xticks(xd)
    ax.set_xticklabels(ckeys, fontsize=8.5)
    ax.set_ylim(-0.06, 0.46)
    ax.set_ylabel("MoCo-v3 Output Probability Shift (ΔP)")
    ax.set_title("D. Cross-Model Rank-1 Concept Transplant: LeJEPA → MoCo-v3 (b6)", fontweight="bold", fontsize=9.8)
    ax.legend(fontsize=7.3, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Phase 11 — Semantic Mechanics: Energy Controls, Causal Dimensionality & Cross-Model Concept Transplantation",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
