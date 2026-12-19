"""Phase 9B — Exhaustive Geometry of All 37 GZ2 Morphologies & Pure Physical/Ordinal Directions.

Answers two core questions on label-free True LeJEPA (c4_lejepa_d4) & supervised Zoobot-S:
  Part 1 (All 37 Raw GZ2 Answers — Linear vs. Simplest Nonlinear Shape):
    For every single one of the 37 raw GZ2 morphology answers, compare 5 geometric models:
      1. Linear 1D hyperplane (LogisticRegression)
      2. 1D Band / Slab (quadratic function of a single learned 1D axis — captures "middle"
         classes like in-between roundness, medium winding, just-noticeable bulge!)
      3. Radial Shell / Outlier Distance (||z - mu||_2 + Mahalanobis — captures rare
         anomalies that live as an outer halo rather than one fixed direction!)
      4. 2D Curved Surface (degree-2 polynomial on top-2 discriminative axes)
      5. Full 384-D Nonlinear MLP (2-layer ReLU upper bound)
    Classifies every GZ2 morphology by its simplest sufficient shape:
      [Linear 1D], [1D Band / Slab], [Radial Shell], [2D Curve], [Higher-D Nonlinear],
      or [Unresolved / Weak].

  Part 2 (Pure Conditional Ordinal & Physical Directions):
    Fits pure conditional directions on the physically appropriate parent population:
      - Bulge Prominence (none -> just noticeable -> obvious -> dominant, face-on featured)
      - Spiral Winding (tight -> medium -> loose, spirals only)
      - Spiral Arm Count (1 -> 2 -> 3 -> 4 -> 5+, spirals only)
      - Smooth Ellipticity (completely round -> in-between -> cigar, smooth galaxies)
      - Physical Inclination (1 - expAB_r), Angular Size (log petroRad_r),
        Apparent Brightness (-modelMag_r), Redshift (specz)
    For each, measures:
      - Single-direction Spearman rho & R^2 vs. Nonlinear MLP R^2 (linearity gap)
      - Centroid-path Straightness Ratio (1.00 = straight line, <0.85 = curved arc)
      - % variance of ordinal bin centroids on 1D line (PC1) vs 2D plane (PC1+PC2)
      - Pairwise cosine matrix between the pure conditional directions (disentanglement!)
      - Real SDSS galaxy traversal figure along the 4 pure ordinal axes!

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase9b_shapes_and_pure_dirs.json
  assets/exp_v1/fig14_shapes_and_pure_directions.png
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
from astropy.io import fits as astro_fits
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase9b_shapes_and_pure_dirs.json"
OUT_FIG = ROOT / "assets/exp_v1/fig14_shapes_and_pure_directions.png"

SEED = 20261219
N_TR = 12000
N_TE = 8000


def _lupton_rgb(raw: np.ndarray) -> np.ndarray:
    g, r, i_b = raw[0], raw[1], raw[2]
    g = g - np.median(g)
    r = r - np.median(r)
    i_b = i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    return np.clip(rgb / (float(np.percentile(rgb, 99.85)) + 1e-6), 0.0, 1.0)


def _get_raw_gz2_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if (c.startswith("t0") or c.startswith("t1")) and c.endswith("_fraction"):
            if "debiased" not in c and "weighted" not in c:
                cols.append(c)
    return sorted(cols)


def _short_gz2(col: str) -> str:
    base = col.replace("_fraction", "")
    parts = base.split("_")
    q = parts[0]
    for i, p in enumerate(parts):
        if p.startswith("a") and len(p) == 3 and p[1:].isdigit():
            return f"{q}:{'_'.join(parts[i + 1 :])}"
    return base


def _part1_all37_shapes(
    X_tr: np.ndarray, X_te: np.ndarray, tr_df: pd.DataFrame, te_df: pd.DataFrame
) -> list[dict]:
    """Compare 5 geometric families on all 37 raw GZ2 answers in c4_lejepa_d4."""
    print("[Phase 9B] Part 1: Testing 5 geometric shapes across all 37 raw GZ2 answers...")
    cols = _get_raw_gz2_cols(tr_df)

    # Precompute radial distance from manifold centre (in top-16 whitened PCA & full space)
    pca16 = PCA(n_components=16, whiten=True, random_state=SEED).fit(X_tr)
    r16_tr = np.linalg.norm(pca16.transform(X_tr), axis=1, keepdims=True)
    r16_te = np.linalg.norm(pca16.transform(X_te), axis=1, keepdims=True)
    rfull_tr = np.linalg.norm(X_tr, axis=1, keepdims=True)
    rfull_te = np.linalg.norm(X_te, axis=1, keepdims=True)
    R_tr = np.hstack([r16_tr, rfull_tr])
    R_te = np.hstack([r16_te, rfull_te])

    # Precompute top-32 PCA for fast MLP & 2D quadratic fits
    pca32 = PCA(n_components=32, random_state=SEED).fit(X_tr)
    Z32_tr = pca32.transform(X_tr)
    Z32_te = pca32.transform(X_te)

    # Known ordered parent axes for testing 1D Band / Slab geometry:
    # e.g., if a class is a "middle" category (in_between, medium winding, just_noticeable,
    # obvious, 3 arms, etc.), we also allow a 1D quadratic on its parent ordinal axis!
    # Plus for ANY class we fit a 1D quadratic on its own linear direction + PC1 of positive vs neg.
    rows = []
    for col in cols:
        sname = _short_gz2(col)
        v_tr = tr_df[col].to_numpy(dtype=np.float32)
        v_te = te_df[col].to_numpy(dtype=np.float32)

        # Adaptive threshold for rare classes while keeping strict separation
        hi, lo = 0.60, 0.20
        if int((v_tr >= hi).sum()) < 40 or int((v_te >= hi).sum()) < 25:
            hi, lo = 0.35, 0.05
        if int((v_tr >= hi).sum()) < 25 or int((v_te >= hi).sum()) < 15:
            hi, lo = 0.20, 0.02

        tr_m = np.isfinite(v_tr) & ((v_tr >= hi) | (v_tr <= lo))
        te_m = np.isfinite(v_te) & ((v_te >= hi) | (v_te <= lo))
        y_tr = (v_tr[tr_m] >= hi).astype(int)
        y_te = (v_te[te_m] >= hi).astype(int)

        if int(y_tr.sum()) < 15 or int(y_te.sum()) < 10:
            continue

        # 1. Pure Linear 1D Hyperplane (full 384D)
        clf_lin = LogisticRegression(
            C=0.5, max_iter=300, class_weight="balanced", solver="lbfgs"
        ).fit(X_tr[tr_m], y_tr)
        s_lin_tr = clf_lin.decision_function(X_tr[tr_m])[:, None]
        s_lin_te = clf_lin.decision_function(X_te[te_m])[:, None]
        auc_lin = float(roc_auc_score(y_te, s_lin_te[:, 0]))

        # 2. 1D Band / Slab: quadratic along 1D (either linear score OR top-1 class-difference PC)
        # Specifically: find the 1D axis of maximum variance difference between pos & neg!
        X_pos = Z32_tr[tr_m][y_tr == 1]
        X_neg = Z32_tr[tr_m][y_tr == 0]
        # Difference of second moments: E[xx^T | neg] - E[xx^T | pos] finds a slab axis where
        # positives have tight variance (in the middle) while negatives sit at both tails!
        C_pos = (X_pos.T @ X_pos) / max(len(X_pos), 1)
        C_neg = (X_neg.T @ X_neg) / max(len(X_neg), 1)
        eigvals, eigvecs = np.linalg.eigh(C_neg - C_pos)
        u_slab = eigvecs[:, -1]  # direction where pos is tightest relative to neg
        p_slab_tr = (Z32_tr[tr_m] @ u_slab)[:, None]
        p_slab_te = (Z32_te[te_m] @ u_slab)[:, None]
        poly1 = PolynomialFeatures(degree=2, include_bias=False)
        clf_slab = LogisticRegression(C=0.5, max_iter=200, class_weight="balanced").fit(
            poly1.fit_transform(p_slab_tr), y_tr
        )
        auc_slab = float(roc_auc_score(y_te, clf_slab.predict_proba(poly1.transform(p_slab_te))[:, 1]))
        # Also test 1D quadratic on linear score itself (captures curved tails)
        clf_linq = LogisticRegression(C=0.5, max_iter=200, class_weight="balanced").fit(
            poly1.fit_transform(s_lin_tr), y_tr
        )
        auc_1dq = max(
            auc_slab,
            float(roc_auc_score(y_te, clf_linq.predict_proba(poly1.transform(s_lin_te))[:, 1])),
        )

        # 3. Radial Shell / Outlier Distance (2 features: r16_whitened, r_full)
        clf_rad = LogisticRegression(C=0.5, max_iter=200, class_weight="balanced").fit(
            R_tr[tr_m], y_tr
        )
        auc_rad = float(roc_auc_score(y_te, clf_rad.predict_proba(R_te[te_m])[:, 1]))

        # 4. 2D Curved Surface (degree-2 poly on [linear_axis, slab_axis])
        P2_tr = np.hstack([s_lin_tr, p_slab_tr])
        P2_te = np.hstack([s_lin_te, p_slab_te])
        poly2 = PolynomialFeatures(degree=2, include_bias=False)
        clf_2d = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced").fit(
            poly2.fit_transform(P2_tr), y_tr
        )
        auc_2d = float(roc_auc_score(y_te, clf_2d.predict_proba(poly2.transform(P2_te))[:, 1]))

        # 5. Nonlinear MLP upper bound (on top-32 PCA = >98% variance, regularised)
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.1,
            max_iter=120,
            early_stopping=True,
            random_state=SEED,
        ).fit(Z32_tr[tr_m], y_tr)
        auc_mlp = float(roc_auc_score(y_te, mlp.predict_proba(Z32_te[te_m])[:, 1]))

        # Classify simplest sufficient shape (within 0.015 of MLP ceiling)
        best_nonlin = max(auc_lin, auc_1dq, auc_rad, auc_2d, auc_mlp)
        gap_lin = best_nonlin - auc_lin
        gap_2d = best_nonlin - auc_2d
        if best_nonlin < 0.65:
            shape = "Weak / Unresolved"
        elif gap_lin <= 0.015:
            shape = "Linear 1D Direction"
        elif (auc_1dq - auc_lin) >= 0.015 and (best_nonlin - auc_1dq) <= 0.025:
            shape = "1D Band / Slab"
        elif gap_2d <= 0.020 and (auc_2d - auc_lin) >= 0.015:
            shape = "2D Curved Surface"
        elif auc_rad >= auc_lin + 0.02:
            shape = "Radial Outlier Shell"
        else:
            shape = "Higher-D Nonlinear"

        rows.append(
            {
                "col": col,
                "name": sname,
                "n_pos_test": int(y_te.sum()),
                "auc_linear": round(auc_lin, 4),
                "auc_1d_band": round(auc_1dq, 4),
                "auc_radial": round(auc_rad, 4),
                "auc_2d_curve": round(auc_2d, 4),
                "auc_mlp": round(auc_mlp, 4),
                "nonlin_gain": round(max(0.0, auc_mlp - auc_lin), 4),
                "simplest_shape": shape,
            }
        )

    # Print summary sorted by nonlin_gain descending (most curved/nonlinear first!)
    counts = {}
    for r in rows:
        counts[r["simplest_shape"]] = counts.get(r["simplest_shape"], 0) + 1
    print(f"  Classified {len(rows)} / 37 GZ2 answers: {counts}")
    print("  Top 10 most nonlinear / non-1D-linear morphologies:")
    for r in sorted(rows, key=lambda x: -x["nonlin_gain"])[:10]:
        print(
            f"    {r['name']:26s} | lin={r['auc_linear']:.3f} band={r['auc_1d_band']:.3f} "
            f"2D={r['auc_2d_curve']:.3f} rad={r['auc_radial']:.3f} MLP={r['auc_mlp']:.3f} "
            f"(+{r['nonlin_gain']:.3f}) -> {r['simplest_shape']}"
        )
    return rows


def _part2_pure_ordinal_directions(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    tr_df: pd.DataFrame,
    te_df: pd.DataFrame,
) -> tuple[dict, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Fit pure conditional ordinal & physical directions and measure straightness vs curvature."""
    print("[Phase 9B] Part 2: Pure Conditional Ordinal & Physical Directions...")

    def _bulge_score(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c0 = df["t05_bulge_prominence_a10_no_bulge_fraction"].to_numpy(np.float32)
        c1 = df["t05_bulge_prominence_a11_just_noticeable_fraction"].to_numpy(np.float32)
        c2 = df["t05_bulge_prominence_a12_obvious_fraction"].to_numpy(np.float32)
        c3 = df["t05_bulge_prominence_a13_dominant_fraction"].to_numpy(np.float32)
        tot = c0 + c1 + c2 + c3
        # Condition strictly on face-on featured galaxies!
        mask = (
            (df["t01_smooth_or_features_a02_features_or_disk_fraction"].to_numpy(np.float32) >= 0.5)
            & (df["t02_edgeon_a04_yes_fraction"].to_numpy(np.float32) <= 0.2)
            & (tot >= 0.7)
        )
        score = (0.0 * c0 + 1.0 * c1 + 2.0 * c2 + 3.0 * c3) / np.maximum(tot, 1e-6)
        return score, mask

    def _winding_score(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c0 = df["t10_arms_winding_a28_tight_fraction"].to_numpy(np.float32)
        c1 = df["t10_arms_winding_a29_medium_fraction"].to_numpy(np.float32)
        c2 = df["t10_arms_winding_a30_loose_fraction"].to_numpy(np.float32)
        tot = c0 + c1 + c2
        mask = (df["t04_spiral_a08_spiral_fraction"].to_numpy(np.float32) >= 0.5) & (tot >= 0.6)
        score = (0.0 * c0 + 1.0 * c1 + 2.0 * c2) / np.maximum(tot, 1e-6)
        return score, mask

    def _arm_count_score(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c1 = df["t11_arms_number_a31_1_fraction"].to_numpy(np.float32)
        c2 = df["t11_arms_number_a32_2_fraction"].to_numpy(np.float32)
        c3 = df["t11_arms_number_a33_3_fraction"].to_numpy(np.float32)
        c4 = df["t11_arms_number_a34_4_fraction"].to_numpy(np.float32)
        c5 = df["t11_arms_number_a36_more_than_4_fraction"].to_numpy(np.float32)
        tot = c1 + c2 + c3 + c4 + c5
        mask = (df["t04_spiral_a08_spiral_fraction"].to_numpy(np.float32) >= 0.5) & (tot >= 0.6)
        score = (1.0 * c1 + 2.0 * c2 + 3.0 * c3 + 4.0 * c4 + 5.0 * c5) / np.maximum(tot, 1e-6)
        return score, mask

    def _ellipticity_score(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        c0 = df["t07_rounded_a16_completely_round_fraction"].to_numpy(np.float32)
        c1 = df["t07_rounded_a17_in_between_fraction"].to_numpy(np.float32)
        c2 = df["t07_rounded_a18_cigar_shaped_fraction"].to_numpy(np.float32)
        tot = c0 + c1 + c2
        mask = (df["t01_smooth_or_features_a01_smooth_fraction"].to_numpy(np.float32) >= 0.6) & (
            tot >= 0.7
        )
        score = (0.0 * c0 + 1.0 * c1 + 2.0 * c2) / np.maximum(tot, 1e-6)
        return score, mask

    def _phys_fn(col: str, fn=lambda x: x):
        def _f(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            v = df[col].to_numpy(np.float32)
            ok = np.isfinite(v)
            if col == "petroRad_r":
                ok &= v > 0.5
            if col == "snr_r":
                ok &= v > 1.0
            out = np.zeros_like(v)
            out[ok] = fn(v[ok])
            return out, ok
        return _f

    specs = [
        ("bulge_prominence", "Bulge Prominence (None → Dominant)", _bulge_score, 5),
        ("spiral_winding", "Spiral Winding (Tight → Loose)", _winding_score, 5),
        ("arm_count", "Spiral Arm Count (1 → 5+ Arms)", _arm_count_score, 5),
        ("smooth_ellipticity", "Smooth Ellipticity (Round → Cigar)", _ellipticity_score, 5),
        ("inclination", "Physical Inclination (1 − expAB_r)", _phys_fn("expAB_r", lambda x: 1.0 - x), 6),
        ("angular_size", "Angular Size (log10 petroRad_r)", _phys_fn("petroRad_r", np.log10), 6),
        ("brightness", "Apparent Brightness (−modelMag_r)", _phys_fn("modelMag_r", lambda x: -x), 6),
        ("redshift", "Spectroscopic Redshift (specz)", _phys_fn("specz", lambda x: x), 6),
    ]

    pca32 = PCA(n_components=32, random_state=SEED).fit(X_tr)
    Z32_tr = pca32.transform(X_tr)
    Z32_te = pca32.transform(X_te)

    results = {}
    unit_dirs = {}
    strip_data = {}

    for key, label, fn, n_bins in specs:
        y_tr_all, m_tr = fn(tr_df)
        y_te_all, m_te = fn(te_df)
        y_tr, y_te = y_tr_all[m_tr], y_te_all[m_te]

        # 1. Pure single linear direction (Ridge regression on conditioned parent population)
        reg = Ridge(alpha=50.0).fit(X_tr[m_tr], y_tr)
        pred_lin = reg.predict(X_te[m_te])
        r2_lin = float(r2_score(y_te, pred_lin))
        rho_lin = float(spearmanr(y_te, pred_lin)[0])

        w = reg.coef_.astype(np.float32)
        u = w / (np.linalg.norm(w) + 1e-8)
        unit_dirs[key] = u

        # 2. Nonlinear MLP upper bound on Z32
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 32),
            alpha=0.1,
            max_iter=150,
            early_stopping=True,
            random_state=SEED,
        ).fit(Z32_tr[m_tr], y_tr)
        pred_mlp = mlp.predict(Z32_te[m_te])
        r2_mlp = float(r2_score(y_te, pred_mlp))
        rho_mlp = float(spearmanr(y_te, pred_mlp)[0])

        # 3. Centroid trajectory geometry (straight line vs curved 1D arc!)
        qs = np.linspace(0, 100, n_bins + 1)
        edges = np.percentile(y_te, qs)
        centroids = []
        bin_means = []
        X_sub = X_te[m_te]
        for bi in range(n_bins):
            if bi == n_bins - 1:
                bm = (y_te >= edges[bi]) & (y_te <= edges[bi + 1])
            else:
                bm = (y_te >= edges[bi]) & (y_te < edges[bi + 1])
            if int(bm.sum()) < 5:
                continue
            centroids.append(X_sub[bm].mean(axis=0))
            bin_means.append(float(y_te[bm].mean()))
        C = np.stack(centroids, axis=0)  # (n_bins, 384)
        seg_lens = [float(np.linalg.norm(C[i + 1] - C[i])) for i in range(len(C) - 1)]
        chord = float(np.linalg.norm(C[-1] - C[0]))
        straightness = chord / max(sum(seg_lens), 1e-8)

        # PCA of the bin centroids: if PC1 explains >85%, it's a straight 1D line;
        # if PC1+PC2 explains >95% with PC2 > 15%, it's a clean 2D curved arc!
        p_c = PCA(n_components=min(3, len(C) - 1)).fit(C)
        c_pc1 = float(p_c.explained_variance_ratio_[0])
        c_pc2 = float(p_c.explained_variance_ratio_[1]) if len(p_c.explained_variance_ratio_) > 1 else 0.0

        results[key] = {
            "label": label,
            "n_train_cond": int(m_tr.sum()),
            "n_test_cond": int(m_te.sum()),
            "linear_r2": round(r2_lin, 4),
            "linear_spearman": round(rho_lin, 4),
            "mlp_r2": round(r2_mlp, 4),
            "mlp_spearman": round(rho_mlp, 4),
            "r2_nonlin_gap": round(max(0.0, r2_mlp - r2_lin), 4),
            "centroid_straightness": round(straightness, 4),
            "centroid_pc1_var": round(c_pc1, 4),
            "centroid_pc2_var": round(c_pc2, 4),
            "geometry_verdict": (
                "Straight 1D Line"
                if straightness >= 0.85 and c_pc1 >= 0.80
                else ("Gentle 1D Curve" if straightness >= 0.70 else "Curved 2D Arc / Horseshoe")
            ),
        }
        if key in ("bulge_prominence", "spiral_winding", "arm_count", "smooth_ellipticity"):
            proj = X_te[m_te] @ u
            strip_data[key] = (np.where(m_te)[0], proj, y_te)

        print(
            f"  {key:20s} (n={int(m_te.sum()):4d}) | lin rho={rho_lin:.3f} R2={r2_lin:.3f} "
            f"vs MLP R2={r2_mlp:.3f} | straight={straightness:.3f} PC1={c_pc1*100:.1f}% "
            f"-> {results[key]['geometry_verdict']}"
        )

    # Pairwise cosine matrix between the 8 pure conditional directions
    keys = [s[0] for s in specs]
    cos_mat = {a: {b: round(float(unit_dirs[a] @ unit_dirs[b]), 4) for b in keys} for a in keys}
    return {"directions": results, "cosine_matrix": cos_mat}, strip_data


def _plot_fig14(
    part1_rows: list[dict],
    part2_res: dict,
    strip_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    te_df: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=(15.5, 10.6), dpi=170)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.34, wspace=0.26)

    # Panel A: Linear vs Nonlinear MLP AUC for all 37 GZ2 answers (highlighting non-linear shapes!)
    ax1 = fig.add_subplot(gs[0, 0])
    shape_colors = {
        "Linear 1D Direction": "#005b96",
        "1D Band / Slab": "#e67e22",
        "2D Curved Surface": "#8e44ad",
        "Radial Outlier Shell": "#c0392b",
        "Higher-D Nonlinear": "#d35400",
        "Weak / Unresolved": "#95a5a6",
    }
    ax1.plot([0.5, 1.0], [0.5, 1.0], "--", color="#888", lw=1.1, label="Perfectly Linear (y = x)")
    ax1.fill_between([0.5, 1.0], [0.5, 1.0], [0.515, 1.015], color="#005b96", alpha=0.08)
    plotted = set()
    for r in part1_rows:
        sh = r["simplest_shape"]
        lbl = sh if sh not in plotted else None
        plotted.add(sh)
        ax1.scatter(
            r["auc_linear"],
            r["auc_mlp"],
            color=shape_colors.get(sh, "#333"),
            s=46,
            alpha=0.88,
            edgecolor="white",
            lw=0.7,
            label=lbl,
            zorder=4,
        )
        # Annotate the most nonlinear ones!
        if r["nonlin_gain"] >= 0.025:
            ax1.annotate(
                r["name"].split(":")[1].replace("_", " "),
                (r["auc_linear"], r["auc_mlp"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7.0,
                color="#222",
                fontweight="bold",
            )
    ax1.set_xlim(0.55, 1.00)
    ax1.set_ylim(0.55, 1.00)
    ax1.set_xlabel("Pure 1D Linear Hyperplane AUC")
    ax1.set_ylabel("Nonlinear 32D MLP Ceiling AUC")
    ax1.set_title("A. All 37 GZ2 Morphologies: Linear vs. Simplest Nonlinear Shape", fontweight="bold", fontsize=10)
    ax1.legend(fontsize=7.3, loc="lower right", frameon=True)
    ax1.grid(alpha=0.25)

    # Panel B: Pure Conditional Ordinal & Physical Directions (Linear Spearman & Straightness)
    ax2 = fig.add_subplot(gs[0, 1])
    p2_dirs = part2_res["directions"]
    keys = list(p2_dirs.keys())
    y_pos = np.arange(len(keys))
    rhos = [p2_dirs[k]["linear_spearman"] for k in keys]
    strs = [p2_dirs[k]["centroid_straightness"] for k in keys]
    h = 0.36
    ax2.barh(y_pos - h / 2, rhos, h, label="1D Linear Spearman |ρ|", color="#005b96")
    ax2.barh(y_pos + h / 2, strs, h, label="Centroid-Path Straightness (1=Line)", color="#16a085")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([p2_dirs[k]["label"].split("(")[0].strip() for k in keys], fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.08)
    ax2.set_xlabel("Score (0 → 1)")
    ax2.set_title("B. Pure Conditional Physical & Ordinal Directions", fontweight="bold", fontsize=10)
    ax2.legend(fontsize=7.6, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    # Bottom row: 4x5 real SDSS galaxy traversal strips along the 4 pure conditional ordinal axes!
    gs_bot = gs[1, :].subgridspec(4, 5, wspace=0.04, hspace=0.14)
    strip_order = [
        ("bulge_prominence", "Pure Bulge\n(None → Dom.)"),
        ("spiral_winding", "Pure Winding\n(Tight → Loose)"),
        ("arm_count", "Pure Arm Count\n(1 → 5+ Arms)"),
        ("smooth_ellipticity", "Pure Ellipticity\n(Round → Cigar)"),
    ]
    obj_ids_te = (
        te_df["object_id"].to_numpy() if "object_id" in te_df.columns else te_df.index.to_numpy()
    )
    pcts = [5, 25, 50, 75, 95]
    for r_i, (skey, row_lbl) in enumerate(strip_order):
        cond_idx, proj, y_vals = strip_data[skey]
        for c_i, pct in enumerate(pcts):
            ax = fig.add_subplot(gs_bot[r_i, c_i])
            target_p = float(np.percentile(proj, pct))
            order = np.argsort(np.abs(proj - target_p))
            rgb = None
            val_txt = ""
            for loc in order[:60]:
                g_pos = int(cond_idx[loc])
                oid = int(obj_ids_te[g_pos])
                fp = PROBE_DIR / f"{oid}.fits"
                if not fp.exists():
                    continue
                with astro_fits.open(fp, memmap=False) as hdul:
                    raw = np.asarray(hdul[0].data, dtype=np.float32)
                if raw.ndim == 3 and np.isfinite(raw).all():
                    rgb = _lupton_rgb(raw)[48:208, 48:208]
                    val_txt = f"{y_vals[loc]:.2f}"
                    break
            if rgb is not None:
                ax.imshow(rgb, origin="lower")
                ax.text(
                    4,
                    152,
                    f"p{pct} ({val_txt})",
                    color="white",
                    fontsize=7.2,
                    fontweight="bold",
                    va="top",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.2, "edgecolor": "none"},
                )
            if c_i == 0:
                ax.set_ylabel(row_lbl, fontsize=8.0, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Phase 9B: Exhaustive Geometry of All 37 GZ2 Morphologies & Pure Conditional Physical Directions (True LeJEPA)",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[Phase 9B] Saved {OUT_FIG} ({OUT_FIG.stat().st_size // 1024} KB)")


def main() -> None:
    t0 = time.time()
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    X_all = z["real"].astype(np.float32)
    n_tr_full = 39997

    rng = np.random.default_rng(SEED)
    tr_sel = np.sort(rng.choice(n_tr_full, size=N_TR, replace=False))
    te_sel = np.sort(n_tr_full + rng.choice(len(ids) - n_tr_full, size=N_TE, replace=False))

    sc = StandardScaler().fit(X_all[tr_sel])
    X_tr = sc.transform(X_all[tr_sel])
    X_te = sc.transform(X_all[te_sel])

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    tr_df = meta.loc[ids[tr_sel]].copy()
    te_df = meta.loc[ids[te_sel]].copy()

    p1 = _part1_all37_shapes(X_tr, X_te, tr_df, te_df)
    p2, strip_data = _part2_pure_ordinal_directions(X_tr, X_te, tr_df, te_df)
    _plot_fig14(p1, p2, strip_data, te_df)

    payload = {
        "meta": {"encoder": "c4_lejepa_d4", "n_train": N_TR, "n_test": N_TE, "elapsed_s": round(time.time() - t0, 1)},
        "part1_all37_shapes": p1,
        "part2_pure_ordinal_directions": p2,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 9B] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
