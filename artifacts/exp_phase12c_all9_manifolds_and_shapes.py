"""Phase 12C — Native Manifold Geometry & Physical Direction Shapes Across ALL 9 Models.

Explores each model's OWN native embedding space (not projected into a shared consensus space!)
across 9 architectures & training paradigms:
  1. c4_lejepa_d4          (True LeJEPA · ViT-S/16 · Multi-View + SIGReg)
  2. c2_moco_d4            (MoCo-v3 · ViT-S/16 · Contrastive InfoNCE)
  3. b1_beta0              (No-SIGReg Control · ViT-S/16 · Invariance only)
  4. c1_ijepa_d4           (I-JEPA · ViT-S/16 · Latent Masked Prediction)
  5. c3_mae_d4             (MAE · ViT-S/16 · Pixel Reconstruction)
  6. zoobot_convnext_small (Zoobot ConvNeXt-S · Supervised Astronomy CNN)
  7. zoobot_convnext_nano  (Zoobot ConvNeXt-Nano · Compact Supervised CNN)
  8. zoobot_maxvit_small   (Zoobot MaxViT-S · Supervised Hybrid Conv+Attention)
  9. dinov2_vits14         (DINOv2 ViT-S/14 · Natural-Image Foundation Model)

For every model, computes on the held-out 5,000-galaxy test split:
  - Native global geometry: dim, effective rank, top-3 & top-16 PCA variance %, mean pairwise
    unit cosine (cone anisotropy), and local TwoNN intrinsic dimensionality.
  - Matched 520-galaxy 3D PCA cloud (unit-box scaled so 3D camera projection is always crisp
    and smooth animated morphing works across all 9 models on the EXACT SAME galaxies!).
  - 8 physical & morphological trajectories traced via 7 quantile bins in FULL native space
    and projected to native 3D PCA:
      (1) Smooth -> Featured Disc
      (2) Face-On -> Edge-On Inclination (1 - expAB_r)
      (3) Unbarred -> Central Bar
      (4) No Bulge -> Dominant Bulge
      (5) Loose -> Tight Spiral Winding
      (6) 1 -> 4+ Spiral Arm Count
      (7) Compact -> Extended Angular Size (petroRad_r)
      (8) Faint -> Bright Luminosity (-modelMag_r)
  - Full-space 384D/768D straightness (1.0 = pure straight 1D line, <0.65 = curved/folded arc),
    3D projected straightness, linear Ridge R^2, quadratic polynomial R^2 (nonlinear curvature gain!),
    and the native 8x8 direction cosine entanglement matrix.

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase12c_all9_manifolds.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
CACHE_DIR = ROOT / "runs/exp_v1/phase7_platos_key"
OUT_JSON = ROOT / "docs/exp_v1/phase12c_all9_manifolds.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000

MODELS = [
    ("c4_lejepa_d4", "True LeJEPA", "SSL ViT", "ViT-S/16 · Multi-View + SIGReg"),
    ("c2_moco_d4", "MoCo-v3", "SSL ViT", "ViT-S/16 · Contrastive InfoNCE"),
    ("b1_beta0", "No-SIGReg (β=0)", "SSL ViT", "ViT-S/16 · Invariance without SIGReg"),
    ("c1_ijepa_d4", "I-JEPA", "SSL ViT", "ViT-S/16 · Latent Masked Patch"),
    ("c3_mae_d4", "MAE", "SSL ViT", "ViT-S/16 · Pixel Reconstruction"),
    ("zoobot_convnext_small", "Zoobot ConvNeXt-S", "Supervised Astro", "ConvNeXt-Small · GZ Supervised"),
    ("zoobot_convnext_nano", "Zoobot ConvNeXt-N", "Supervised Astro", "ConvNeXt-Nano · GZ Supervised"),
    ("zoobot_maxvit_small", "Zoobot MaxViT-S", "Supervised Astro", "MaxViT-Small · Hybrid Conv+Attn"),
    ("dinov2_vits14", "DINOv2 ViT-S/14", "Natural Image", "ViT-S/14 · LVD-142M Natural Images"),
]


def _erank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    p = (s**2) / max(float((s**2).sum()), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _twonn_id(X: np.ndarray, max_n: int = 1500) -> float:
    Xs = X[:max_n]
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(Xs)
    d, _ = nn.kneighbors(Xs)
    r1 = np.maximum(d[:, 1], 1e-9)
    r2 = np.maximum(d[:, 2], r1 + 1e-9)
    mu = np.sort(r2 / r1)
    # Trim top 5% outliers per Facco et al. 2017
    k = int(0.95 * len(mu))
    mu = mu[:k]
    emp_F = (np.arange(1, k + 1, dtype=np.float64)) / (k + 1.0)
    x = np.log(mu)
    y = -np.log(1.0 - emp_F)
    denom = float(np.dot(x, x))
    return float(np.dot(x, y) / max(denom, 1e-9))


def _build_axes_targets(df: pd.DataFrame) -> list[tuple[str, str, str, np.ndarray, np.ndarray]]:
    """Return 8 continuous physical & morphological variables with clean conditional masks:
    (key, short_label, color, values_0_to_1, valid_mask)."""
    n = len(df)
    all_m = np.ones(n, dtype=bool)
    feat = df["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy(np.float32)
    edge = df["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy(np.float32)
    spiral = df["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy(np.float32)
    bar = df["t03_bar_a06_bar_fraction"].fillna(0).to_numpy(np.float32)

    # Conditional face-on disc mask for bar / bulge / winding / arm count
    faceon_disc = (feat >= 0.35) & (edge < 0.45)
    faceon_spiral = faceon_disc & (spiral >= 0.40)

    # Bulge prominence continuous score: 0*no + 0.33*just_noticeable + 0.67*obvious + 1.0*dominant
    b0 = df["t05_bulge_prominence_a10_no_bulge_fraction"].fillna(0).to_numpy(np.float32)
    b1 = df["t05_bulge_prominence_a11_just_noticeable_fraction"].fillna(0).to_numpy(np.float32)
    b2 = df["t05_bulge_prominence_a12_obvious_fraction"].fillna(0).to_numpy(np.float32)
    b3 = df["t05_bulge_prominence_a13_dominant_fraction"].fillna(0).to_numpy(np.float32)
    b_sum = np.maximum(b0 + b1 + b2 + b3, 1e-5)
    bulge_score = (0.0 * b0 + 0.33 * b1 + 0.67 * b2 + 1.0 * b3) / b_sum

    # Spiral winding continuous score: 0*loose + 0.5*medium + 1.0*tight
    w_t = df["t10_arms_winding_a28_tight_fraction"].fillna(0).to_numpy(np.float32)
    w_m = df["t10_arms_winding_a29_medium_fraction"].fillna(0).to_numpy(np.float32)
    w_l = df["t10_arms_winding_a30_loose_fraction"].fillna(0).to_numpy(np.float32)
    w_sum = np.maximum(w_t + w_m + w_l, 1e-5)
    winding_score = (0.0 * w_l + 0.5 * w_m + 1.0 * w_t) / w_sum

    # Arm count continuous score: 1, 2, 3, 4, 5
    a1 = df["t11_arms_number_a31_1_fraction"].fillna(0).to_numpy(np.float32)
    a2 = df["t11_arms_number_a32_2_fraction"].fillna(0).to_numpy(np.float32)
    a3 = df["t11_arms_number_a33_3_fraction"].fillna(0).to_numpy(np.float32)
    a4 = df["t11_arms_number_a34_4_fraction"].fillna(0).to_numpy(np.float32)
    a5 = df["t11_arms_number_a36_more_than_4_fraction"].fillna(0).to_numpy(np.float32)
    a_sum = np.maximum(a1 + a2 + a3 + a4 + a5, 1e-5)
    arms_score = (0.0 * a1 + 0.25 * a2 + 0.50 * a3 + 0.75 * a4 + 1.0 * a5) / a_sum

    # Physical inclination (1 - expAB_r), size (log petroRad_r), brightness (-modelMag_r)
    inc = 1.0 - np.clip(df["expAB_r"].fillna(0.7).to_numpy(np.float32), 0.05, 1.0)
    size_raw = np.log10(np.clip(df["petroRad_r"].fillna(5.0).to_numpy(np.float32), 1.0, 60.0))
    size_01 = (size_raw - np.percentile(size_raw, 2)) / (np.percentile(size_raw, 98) - np.percentile(size_raw, 2) + 1e-6)
    mag_raw = -df["modelMag_r"].fillna(16.5).to_numpy(np.float32)
    mag_01 = (mag_raw - np.percentile(mag_raw, 2)) / (np.percentile(mag_raw, 98) - np.percentile(mag_raw, 2) + 1e-6)

    return [
        ("featured", "Smooth → Featured", "#2563eb", np.clip(feat, 0, 1), all_m),
        ("inclination", "Face-On → Edge-On", "#dc2626", np.clip(inc, 0, 1), all_m),
        ("bar", "Unbarred → Barred", "#7c3aed", np.clip(bar, 0, 1), faceon_disc),
        ("bulge", "No Bulge → Dominant", "#059669", np.clip(bulge_score, 0, 1), faceon_disc),
        ("winding", "Loose → Tight Winding", "#d97706", np.clip(winding_score, 0, 1), faceon_spiral),
        ("arms", "2-Arm → Multi-Arm", "#0891b2", np.clip(arms_score, 0, 1), faceon_spiral & (a_sum > 0.3)),
        ("size", "Compact → Extended Size", "#db2777", np.clip(size_01, 0, 1), all_m),
        ("brightness", "Faint → Bright Flux", "#65a30d", np.clip(mag_01, 0, 1), all_m),
    ]


def main() -> None:
    t0 = time.time()
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng_split = np.random.default_rng(SEED)
    tr_idx = np.sort(rng_split.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng_split.choice(len(ids) - 39997, size=N_TEST, replace=False))
    te_ids = ids[te_idx]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(te_ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_te = meta.loc[te_ids].copy()

    axes_specs = _build_axes_targets(df_te)

    # Pick a FIXED 520-galaxy subset of te_idx so switching models smoothly animates the EXACT same 520 galaxies!
    rng_vis = np.random.default_rng(20261219)
    cloud_sub = np.sort(rng_vis.choice(N_TEST, size=520, replace=False))

    # Shared per-galaxy attributes for the 520 cloud points (stored ONCE to save payload size!)
    shared_cloud_attrs = []
    ax_dict = {k: vals for k, _, _, vals, _ in axes_specs}
    for idx in cloud_sub:
        shared_cloud_attrs.append(
            {
                "f": round(float(ax_dict["featured"][idx]), 2),
                "i": round(float(ax_dict["inclination"][idx]), 2),
                "b": round(float(ax_dict["bar"][idx]), 2),
                "w": round(float(ax_dict["winding"][idx]), 2),
                "s": round(float(ax_dict["size"][idx]), 2),
                "m": round(float(ax_dict["brightness"][idx]), 2),
            }
        )

    # Reference 3D orientation (fit on True LeJEPA first, then align 3D display camera of other models
    # via 3x3 orthogonal rotation ONLY for visual orientation consistency so switching models doesn't flip upside-down,
    # while preserving 100% of each model's true native 3D shape, aspect ratios, eigenvalues, and curvature!)
    ref_coords_3d = None

    models_out = {}
    for mkey, mname, mfam, mdesc in MODELS:
        if mkey in {"c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"}:
            zp = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{mkey}/o1_embeddings.npz")
            X_te = zp["real"][te_idx].astype(np.float32)
        else:
            arr = np.load(CACHE_DIR / f"emb_{mkey}.npy")
            # arr has shape (10000, D) = [tr_idx (5000), te_idx (5000)]
            X_te = arr[N_TRAIN : N_TRAIN + N_TEST].astype(np.float32)

        D = int(X_te.shape[1])
        # Cone anisotropy: mean pairwise cosine of raw L2-normalised embeddings (before centring!)
        X_u = X_te[:800] / (np.linalg.norm(X_te[:800], axis=1, keepdims=True) + 1e-9)
        cone_cos = float((np.sum((X_u.T @ X_u)) - len(X_u)) / (len(X_u) * (len(X_u) - 1)))

        # Centre & scale by global RMS radius so geometry/aspect ratios across PC1:PC2:PC3 are 100% preserved!
        Xc = X_te - X_te.mean(axis=0, keepdims=True)
        er = _erank(Xc)
        twonn = _twonn_id(Xc)

        pca16 = PCA(n_components=min(16, D), random_state=0).fit(Xc)
        var3 = float(np.sum(pca16.explained_variance_ratio_[:3]) * 100.0)
        var16 = float(np.sum(pca16.explained_variance_ratio_[:16]) * 100.0)
        pc_ratios = [round(float(v * 100.0), 1) for v in pca16.explained_variance_ratio_[:3]]

        Z3 = pca16.transform(Xc)[:, :3]  # (5000, 3) preserving true PC1:PC2:PC3 eigenvalue ratios!
        # Align 3x3 sign/rotation to LeJEPA's 3D view purely via orthogonal rotation R (det=+1 or -1)
        # Note: orthogonal 3x3 R preserves ALL distances, angles, straightness, aspect ratios, and shapes!
        if ref_coords_3d is None:
            R3 = np.eye(3, dtype=np.float32)
            ref_coords_3d = Z3.copy()
        else:
            U, _, Vt = np.linalg.svd(Z3.T @ ref_coords_3d)
            R3 = (U @ Vt).astype(np.float32)
        Z3_aligned = Z3 @ R3

        # Scale uniformly by 96th-percentile 3D radius so all 9 models fit comfortably in [-1, +1] camera frustum
        rad96 = float(np.percentile(np.linalg.norm(Z3_aligned, axis=1), 96)) + 1e-6
        Z3_norm = Z3_aligned / rad96

        cloud_pts = np.round(Z3_norm[cloud_sub], 3).tolist()

        # Standardised 16D PCA features for fast, fair Linear vs Quadratic curvature R^2 test
        Z16_s = StandardScaler().fit_transform(pca16.transform(Xc))
        Z16_poly = PolynomialFeatures(degree=2, include_bias=False).fit_transform(Z16_s)

        # Trace all 8 physical/morphological trajectories in FULL native D-dim space + 3D projection
        unit_dirs = []
        axes_out = {}
        for akey, alabel, acol, vals, mask in axes_specs:
            idx_m = np.where(mask)[0]
            vm = vals[idx_m]
            Xm = Xc[idx_m]
            Z3m = Z3_norm[idx_m]

            # 7 quantile bins along vm
            qs = np.linspace(0, 100, 8)
            edges = np.percentile(vm, qs)
            c_full = []
            c_3d = []
            for bi in range(7):
                if bi < 6:
                    bm = (vm >= edges[bi]) & (vm <= edges[bi + 1])
                else:
                    bm = vm >= edges[bi]
                if bm.sum() < 8:
                    continue
                c_full.append(Xm[bm].mean(axis=0))
                c_3d.append(Z3m[bm].mean(axis=0))
            c_full_arr = np.stack(c_full, axis=0)
            c_3d_arr = np.stack(c_3d, axis=0)

            # Full-D straightness & 3D straightness
            seg_full = np.linalg.norm(np.diff(c_full_arr, axis=0), axis=1).sum() + 1e-9
            end_full = float(np.linalg.norm(c_full_arr[-1] - c_full_arr[0]))
            str_full = float(np.clip(end_full / seg_full, 0.0, 1.0))

            seg_3d = np.linalg.norm(np.diff(c_3d_arr, axis=0), axis=1).sum() + 1e-9
            end_3d = float(np.linalg.norm(c_3d_arr[-1] - c_3d_arr[0]))
            str_3d = float(np.clip(end_3d / seg_3d, 0.0, 1.0))

            # Unit end-to-end direction vector in full native space
            v_dir = c_full_arr[-1] - c_full_arr[0]
            v_dir = v_dir / (np.linalg.norm(v_dir) + 1e-9)
            unit_dirs.append(v_dir)

            # Linear vs Quadratic R^2 (splitidx_m 70/30)
            n_tr = int(0.7 * len(idx_m))
            tr_m, te_m = idx_m[:n_tr], idx_m[n_tr:]
            r2_lin = float(
                r2_score(
                    vals[te_m],
                    Ridge(alpha=20.0).fit(Z16_s[tr_m], vals[tr_m]).predict(Z16_s[te_m]),
                )
            )
            r2_quad = float(
                r2_score(
                    vals[te_m],
                    Ridge(alpha=120.0).fit(Z16_poly[tr_m], vals[tr_m]).predict(Z16_poly[te_m]),
                )
            )
            r2_lin = max(0.0, r2_lin)
            r2_quad = max(r2_lin, r2_quad)

            shape_tag = "Straight 1D Line" if str_full >= 0.80 else ("Gently Curved Arc" if str_full >= 0.60 else "Folded / Nonlinear")

            axes_out[akey] = {
                "label": alabel,
                "color": acol,
                "pts_3d": np.round(c_3d_arr, 3).tolist(),
                "straightness_full": round(str_full, 3),
                "straightness_3d": round(str_3d, 3),
                "r2_linear": round(r2_lin, 3),
                "r2_quad": round(r2_quad, 3),
                "nonlinear_gain": round(r2_quad - r2_lin, 3),
                "shape_tag": shape_tag,
            }

        # 8x8 Native Direction Cosine Matrix
        V = np.stack(unit_dirs, axis=0)  # (8, D)
        cos_mat = np.round((V @ V.T).astype(np.float64), 2).tolist()

        mean_str = float(np.mean([a["straightness_full"] for a in axes_out.values()]))
        print(
            f"  {mname:18s} | D={D:3d} | erank={er:5.1f} | TwoNN={twonn:4.1f} | "
            f"Top3={var3:4.1f}% | ConeCos={cone_cos:+.2f} | MeanStraightness={mean_str:.3f}"
        )

        models_out[mkey] = {
            "name": mname,
            "family": mfam,
            "desc": mdesc,
            "dim": D,
            "erank": round(er, 2),
            "twonn_id": round(twonn, 2),
            "top3_var_pct": round(var3, 1),
            "top16_var_pct": round(var16, 1),
            "pc_ratios": pc_ratios,
            "cone_cos": round(cone_cos, 3),
            "mean_straightness": round(mean_str, 3),
            "cloud_3d": cloud_pts,
            "axes": axes_out,
            "cos_matrix": cos_mat,
        }

    out = {
        "n_test_galaxies": N_TEST,
        "n_cloud_points": len(cloud_sub),
        "axes_order": [{"key": k, "label": lbl, "color": col} for k, lbl, col, _, _ in axes_specs],
        "cloud_attrs": shared_cloud_attrs,
        "models": models_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(out, separators=(",", ":")))
    print(f"[Phase 12C] Saved {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB) in {out['elapsed_sec']}s.")


if __name__ == "__main__":
    main()
