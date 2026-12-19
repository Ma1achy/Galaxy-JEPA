"""Generate 3D + 2D visualisations of the shapes of all found directions & pure physical axes
in True LeJEPA (c4_lejepa_d4), plus compact 3D trajectory JSON for the interactive rotatable
3D explorer in exp_v1_paper.html.

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  assets/exp_v1/fig15_axis_shapes_3d_2d.png
  docs/exp_v1/phase9b_axis_shapes_3d.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
OUT_FIG = ROOT / "assets/exp_v1/fig15_axis_shapes_3d_2d.png"
OUT_JSON = ROOT / "docs/exp_v1/phase9b_axis_shapes_3d.json"

SEED = 20261219


def _compute_pure_axes(df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, np.ndarray, int]]:
    """Return list of (key, label, group, score, mask, n_bins)."""
    out = []

    # 1. Smooth Ellipticity (Round -> Cigar)
    c0 = df["t07_rounded_a16_completely_round_fraction"].to_numpy(np.float32)
    c1 = df["t07_rounded_a17_in_between_fraction"].to_numpy(np.float32)
    c2 = df["t07_rounded_a18_cigar_shaped_fraction"].to_numpy(np.float32)
    tot = c0 + c1 + c2
    m = (df["t01_smooth_or_features_a01_smooth_fraction"].to_numpy(np.float32) >= 0.6) & (tot >= 0.7)
    out.append(("smooth_ellipticity", "Smooth Ellipticity (Round→Cigar)", "straight", (c1 + 2 * c2) / np.maximum(tot, 1e-6), m, 7))

    # 2. Physical Inclination (1 - expAB_r)
    v = df["expAB_r"].to_numpy(np.float32)
    m = np.isfinite(v)
    s = np.zeros_like(v)
    s[m] = 1.0 - v[m]
    out.append(("inclination", "Physical Inclination (1−expAB)", "straight", s, m, 7))

    # 3. Bulge Prominence (None -> Dominant)
    b0 = df["t05_bulge_prominence_a10_no_bulge_fraction"].to_numpy(np.float32)
    b1 = df["t05_bulge_prominence_a11_just_noticeable_fraction"].to_numpy(np.float32)
    b2 = df["t05_bulge_prominence_a12_obvious_fraction"].to_numpy(np.float32)
    b3 = df["t05_bulge_prominence_a13_dominant_fraction"].to_numpy(np.float32)
    bt = b0 + b1 + b2 + b3
    m = (
        (df["t01_smooth_or_features_a02_features_or_disk_fraction"].to_numpy(np.float32) >= 0.5)
        & (df["t02_edgeon_a04_yes_fraction"].to_numpy(np.float32) <= 0.2)
        & (bt >= 0.7)
    )
    out.append(("bulge_prominence", "Pure Bulge (None→Dominant)", "gentle", (b1 + 2 * b2 + 3 * b3) / np.maximum(bt, 1e-6), m, 7))

    # 4. Angular Size (log10 petroRad_r)
    v = df["petroRad_r"].to_numpy(np.float32)
    m = np.isfinite(v) & (v > 0.5)
    s = np.zeros_like(v)
    s[m] = np.log10(v[m])
    out.append(("angular_size", "Angular Size (log petroRad)", "gentle", s, m, 7))

    # 5. Redshift (specz)
    v = df["specz"].to_numpy(np.float32)
    m = np.isfinite(v) & (v > 0.005) & (v < 0.25)
    s = np.zeros_like(v)
    s[m] = v[m]
    out.append(("redshift", "Redshift (specz)", "gentle", s, m, 7))

    # 6. Spiral Winding (Tight -> Loose)
    w0 = df["t10_arms_winding_a28_tight_fraction"].to_numpy(np.float32)
    w1 = df["t10_arms_winding_a29_medium_fraction"].to_numpy(np.float32)
    w2 = df["t10_arms_winding_a30_loose_fraction"].to_numpy(np.float32)
    wt = w0 + w1 + w2
    m = (df["t04_spiral_a08_spiral_fraction"].to_numpy(np.float32) >= 0.5) & (wt >= 0.6)
    out.append(("spiral_winding", "Pure Winding (Tight→Loose)", "arc", (w1 + 2 * w2) / np.maximum(wt, 1e-6), m, 6))

    # 7. Arm Count (1 -> 5+)
    a1 = df["t11_arms_number_a31_1_fraction"].to_numpy(np.float32)
    a2 = df["t11_arms_number_a32_2_fraction"].to_numpy(np.float32)
    a3 = df["t11_arms_number_a33_3_fraction"].to_numpy(np.float32)
    a4 = df["t11_arms_number_a34_4_fraction"].to_numpy(np.float32)
    a5 = df["t11_arms_number_a36_more_than_4_fraction"].to_numpy(np.float32)
    at = a1 + a2 + a3 + a4 + a5
    m = (df["t04_spiral_a08_spiral_fraction"].to_numpy(np.float32) >= 0.5) & (at >= 0.6)
    out.append(("arm_count", "Pure Arm Count (1→5+)", "arc", (a1 + 2 * a2 + 3 * a3 + 4 * a4 + 5 * a5) / np.maximum(at, 1e-6), m, 6))

    # 8. Brightness (-modelMag_r)
    v = df["modelMag_r"].to_numpy(np.float32)
    m = np.isfinite(v)
    s = np.zeros_like(v)
    s[m] = -v[m]
    out.append(("brightness", "Brightness (−modelMag_r)", "arc", s, m, 7))

    return out


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    X_all = z["real"].astype(np.float32)
    n_tr = 39997
    rng = np.random.default_rng(SEED)
    te_sel = np.sort(n_tr + rng.choice(len(ids) - n_tr, size=10000, replace=False))

    sc = StandardScaler().fit(X_all[:10000])
    X_te = sc.transform(X_all[te_sel])

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    te_df = meta.loc[ids[te_sel]].copy()

    # Global 3D PCA coordinates of the galaxy manifold
    pca3 = PCA(n_components=3, random_state=SEED).fit(X_te)
    P3 = pca3.transform(X_te)  # (10000, 3)

    # Compute 3D bin-centroid paths + local-2D-PCA curves for all 8 pure axes
    axes_specs = _compute_pure_axes(te_df)
    curves_3d = {}
    for key, label, grp, score, mask, n_bins in axes_specs:
        P_sub = P3[mask]
        X_sub = X_te[mask]
        y_sub = score[mask]
        qs = np.linspace(0, 100, n_bins + 1)
        edges = np.percentile(y_sub, qs)
        pts3 = []
        pts_hi = []
        vals = []
        for bi in range(n_bins):
            bm = (y_sub >= edges[bi]) & (y_sub <= edges[bi + 1] if bi == n_bins - 1 else y_sub < edges[bi + 1])
            if int(bm.sum()) < 5:
                continue
            pts3.append(P_sub[bm].mean(axis=0))
            pts_hi.append(X_sub[bm].mean(axis=0))
            vals.append(float(y_sub[bm].mean()))
        C3 = np.stack(pts3, axis=0)
        Chi = np.stack(pts_hi, axis=0)
        # Local 2D PCA of the bin centroids themselves (shows intrinsic curvature directly!)
        C2_loc = PCA(n_components=2, random_state=SEED).fit_transform(Chi)
        seg = sum(float(np.linalg.norm(Chi[i + 1] - Chi[i])) for i in range(len(Chi) - 1))
        straight = float(np.linalg.norm(Chi[-1] - Chi[0]) / max(seg, 1e-8))
        curves_3d[key] = {
            "label": label,
            "group": grp,
            "straightness": round(straight, 3),
            "pts_3d": [[round(float(x), 3) for x in row] for row in C3],
            "pts_local_2d": [[round(float(x), 3) for x in row] for row in C2_loc],
            "bin_vals": [round(v, 3) for v in vals],
        }

    # =========================================================================
    # FIGURE 15: 2x3 (Top row = 3D Manifold Curves; Bottom row = 2D Non-Linear Shapes)
    # =========================================================================
    fig = plt.figure(figsize=(16.2, 10.6), dpi=170)

    # Background cloud subsample (1,800 galaxies)
    bg_idx = rng.choice(len(P3), size=1800, replace=False)
    bg = P3[bg_idx]
    bg_feat = te_df["t01_smooth_or_features_a02_features_or_disk_fraction"].to_numpy(np.float32)[bg_idx]

    palette = {
        "smooth_ellipticity": "#e74c3c",
        "inclination": "#005b96",
        "bulge_prominence": "#16a085",
        "angular_size": "#8e44ad",
        "redshift": "#d35400",
        "spiral_winding": "#c0392b",
        "arm_count": "#2980b9",
        "brightness": "#f39c12",
    }

    top_groups = [
        ("straight", "A. 3D Straight 1D Lines\n(Ellipticity & Inclination)", 24, -55),
        ("gentle", "B. 3D Gentle 1D Curves\n(Bulge, Size & Redshift)", 22, -45),
        ("arc", "C. 3D Curved Arcs / Horseshoes\n(Winding, Arm Count & Brightness)", 26, -35),
    ]
    for idx, (grp, title, elev, azim) in enumerate(top_groups):
        ax = fig.add_subplot(2, 3, idx + 1, projection="3d")
        ax.scatter(bg[:, 0], bg[:, 1], bg[:, 2], c=bg_feat, cmap="coolwarm", s=4, alpha=0.14, linewidths=0)
        for key, info in curves_3d.items():
            if info["group"] != grp:
                continue
            pts = np.array(info["pts_3d"])
            col = palette[key]
            ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], color=col, lw=3.2, label=f"{info['label']} (str={info['straightness']:.2f})")
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=col, s=38, edgecolor="white", lw=0.8, zorder=5)
            # Mark start (circle) and end (star)
            ax.scatter([pts[-1, 0]], [pts[-1, 1]], [pts[-1, 2]], color=col, marker="*", s=140, edgecolor="black", lw=0.6, zorder=6)
        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("PC1", fontsize=8, labelpad=1)
        ax.set_ylabel("PC2", fontsize=8, labelpad=1)
        ax.set_zlabel("PC3", fontsize=8, labelpad=1)
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=6)
        ax.legend(fontsize=7.0, loc="upper left", framealpha=0.88)

    # Panel D (2D): 1D Band / Slab shape — Smooth Round vs In-Between vs Cigar!
    ax4 = fig.add_subplot(2, 3, 4)
    f_sm = te_df["t01_smooth_or_features_a01_smooth_fraction"].to_numpy(np.float32) >= 0.6
    r_rnd = te_df["t07_rounded_a16_completely_round_fraction"].to_numpy(np.float32)
    r_mid = te_df["t07_rounded_a17_in_between_fraction"].to_numpy(np.float32)
    r_cig = te_df["t07_rounded_a18_cigar_shaped_fraction"].to_numpy(np.float32)
    m_rnd = f_sm & (r_rnd >= 0.7)
    m_mid = f_sm & (r_mid >= 0.7)
    m_cig = f_sm & (r_cig >= 0.6)
    ax4.scatter(P3[m_rnd, 0], P3[m_rnd, 1], s=10, alpha=0.45, color="#3498db", label="Completely Round")
    ax4.scatter(P3[m_mid, 0], P3[m_mid, 1], s=10, alpha=0.50, color="#f39c12", label="In-Between (Middle Slab!)")
    ax4.scatter(P3[m_cig, 0], P3[m_cig, 1], s=16, alpha=0.75, color="#c0392b", label="Cigar-Shaped")
    pts_el = np.array(curves_3d["smooth_ellipticity"]["pts_3d"])
    ax4.plot(pts_el[:, 0], pts_el[:, 1], "k-o", lw=2.2, ms=5, label="Ellipticity Trajectory")
    ax4.set_xlabel("PC1")
    ax4.set_ylabel("PC2")
    ax4.set_title("D. 2D Slice: 'In-Between' = Middle Band / Slab", fontsize=9.8, fontweight="bold")
    ax4.legend(fontsize=7.4, loc="best")
    ax4.grid(alpha=0.25)

    # Panel E (2D): Intrinsic Curvature of Pure Axes (Local 2D PCA of each axis's bin centroids)
    ax5 = fig.add_subplot(2, 3, 5)
    show_keys = ["inclination", "bulge_prominence", "angular_size", "spiral_winding", "arm_count", "brightness"]
    for key in show_keys:
        info = curves_3d[key]
        c2 = np.array(info["pts_local_2d"])
        # Normalise span to unit chord length so curvature shape is directly comparable!
        span = float(np.linalg.norm(c2[-1] - c2[0])) + 1e-8
        c2_n = (c2 - c2[0]) / span
        # Align start->end along +x axis so bending in y directly shows curvature!
        ang = np.arctan2(c2_n[-1, 1], c2_n[-1, 0])
        R = np.array([[np.cos(-ang), -np.sin(-ang)], [np.sin(-ang), np.cos(-ang)]])
        c2_rot = c2_n @ R.T
        if c2_rot[:, 1].mean() < 0:
            c2_rot[:, 1] *= -1
        ax5.plot(c2_rot[:, 0], c2_rot[:, 1], "-o", color=palette[key], lw=2.3, ms=5, label=f"{info['label'].split('(')[0].strip()} ({info['straightness']:.2f})")
    ax5.axhline(0, color="#888", ls="--", lw=1.0, label="Perfect Straight Line")
    ax5.set_xlabel("Normalised Progress Along Axis (0 = Start → 1 = End)")
    ax5.set_ylabel("Orthogonal Curvature Deviation (PC2)")
    ax5.set_title("E. Direct 2D Shape Comparison: Straight Line vs. Curved Arc", fontsize=9.8, fontweight="bold")
    ax5.legend(fontsize=7.3, loc="upper right")
    ax5.grid(alpha=0.25)

    # Panel F (2D): Radial Outlier Shell — Normal Galaxies vs Mergers vs Stars/Artefacts!
    ax6 = fig.add_subplot(2, 3, 6)
    pca16w = PCA(n_components=16, whiten=True, random_state=SEED).fit(X_te)
    rad16 = np.linalg.norm(pca16w.transform(X_te), axis=1)
    f_norm = te_df["t06_odd_a15_no_fraction"].to_numpy(np.float32) >= 0.90
    f_merg = te_df["t08_odd_feature_a24_merger_fraction"].to_numpy(np.float32) >= 0.45
    f_art = te_df["t01_smooth_or_features_a03_star_or_artifact_fraction"].to_numpy(np.float32) >= 0.25
    f_dust = te_df["t08_odd_feature_a38_dust_lane_fraction"].to_numpy(np.float32) >= 0.35

    ax6.scatter(P3[f_norm, 0][::4], rad16[f_norm][::4], s=8, alpha=0.22, color="#7f8c8d", label=f"Normal Galaxies (med r={np.median(rad16[f_norm]):.1f})")
    ax6.scatter(P3[f_dust, 0], rad16[f_dust], s=22, alpha=0.72, color="#16a085", label=f"Dust Lanes (med r={np.median(rad16[f_dust]):.1f})")
    ax6.scatter(P3[f_merg, 0], rad16[f_merg], s=20, alpha=0.65, color="#e67e22", label=f"Mergers (med r={np.median(rad16[f_merg]):.1f})")
    ax6.scatter(P3[f_art, 0], rad16[f_art], s=36, alpha=0.90, color="#c0392b", marker="^", edgecolor="white", lw=0.4, label=f"Stars/Artefacts (med r={np.median(rad16[f_art]):.1f})")
    ax6.set_xlabel("Manifold PC1 (Smooth ↔ Featured)")
    ax6.set_ylabel("Whitened 16D Radial Distance ‖z‖_w")
    ax6.set_ylim(0, min(18.0, float(np.percentile(rad16, 99.7))))
    ax6.set_title("F. 2D Radial Shell: Anomalies & Artefacts Live on the Outer Halo", fontsize=9.8, fontweight="bold")
    ax6.legend(fontsize=7.3, loc="upper right")
    ax6.grid(alpha=0.25)

    fig.suptitle(
        "Visualising the 3D & 2D Shapes of Found Galaxy Directions in True LeJEPA (c4_lejepa_d4)",
        fontsize=12.6,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    # Save compact JSON for the interactive rotatable 3D explorer in exp_v1_paper.html
    sub_cloud = rng.choice(len(P3), size=650, replace=False)
    cloud = [
        {
            "x": round(float(P3[i, 0]), 2),
            "y": round(float(P3[i, 1]), 2),
            "z": round(float(P3[i, 2]), 2),
            "f": round(float(te_df["t01_smooth_or_features_a02_features_or_disk_fraction"].iloc[i]), 2),
            "e": round(float(te_df["t02_edgeon_a04_yes_fraction"].iloc[i]), 2),
            "s": round(float(te_df["t04_spiral_a08_spiral_fraction"].iloc[i]), 2),
            "b": round(float(te_df["t03_bar_a06_bar_fraction"].iloc[i]), 2),
        }
        for i in sub_cloud
    ]
    OUT_JSON.write_text(json.dumps({"cloud": cloud, "curves": curves_3d}, separators=(",", ":")))
    print(f"[Axis Shapes 3D/2D] Saved {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB) & {OUT_JSON} ({OUT_JSON.stat().st_size // 1024} KB) in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
