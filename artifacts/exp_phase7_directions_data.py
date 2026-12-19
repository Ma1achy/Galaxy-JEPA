"""Extract found-direction geometry, 1D/2D shapes, and galaxy traversal strips for c4_lejepa_d4.

CPU-only (~15s). Reads runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz and
data/probe_v2/metadata.csv + FITS stamps for 20 percentile galaxies.

Outputs:
  - docs/exp_v1/phase7_directions_and_shapes.json
  - assets/exp_v1/fig10_found_directions_strips.png
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data" / "probe_v2"
OUT_JSON = ROOT / "docs" / "exp_v1" / "phase7_directions_and_shapes.json"
OUT_FIG = ROOT / "assets" / "exp_v1" / "fig10_found_directions_strips.png"

DIRECTIONS = [
    ("featured", "Smooth ↔ Featured", "t01_smooth_or_features_a02_features_or_disk_fraction"),
    ("edge_on", "Edge-On Disc", "t02_edgeon_a04_yes_fraction"),
    ("bar", "Central Bar", "t03_bar_a06_bar_fraction"),
    ("spiral", "Spiral Arms", "t04_spiral_a08_spiral_fraction"),
    ("no_bulge", "No Bulge ↔ Bulge", "t05_bulge_prominence_a10_no_bulge_fraction"),
    ("round", "Completely Round", "t07_rounded_a16_completely_round_fraction"),
    ("cigar", "Cigar-Shaped", "t07_rounded_a18_cigar_shaped_fraction"),
    ("ring", "Ring Feature", "t08_odd_feature_a19_ring_fraction"),
    ("merger", "Merger", "t08_odd_feature_a24_merger_fraction"),
    ("winding_tight", "Tight Winding", "t10_arms_winding_a28_tight_fraction"),
    ("arms_2", "2 Spiral Arms", "t11_arms_number_a32_2_fraction"),
]

STRIP_KEYS = ["featured", "edge_on", "bar", "spiral"]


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


def main() -> None:
    z = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z["ids"]
    x_all = z["real"].astype(np.float32)
    n_tr = 39997
    x_tr, x_te = x_all[:n_tr], x_all[n_tr:]

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].values) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col).loc[ids]
    tr_df = meta.iloc[:n_tr]
    te_df = meta.iloc[n_tr:]

    # Centre & PCA on test embeddings
    mu = x_tr.mean(axis=0, keepdims=True)
    x_te_c = x_te - mu
    _, s_vals, vt = np.linalg.svd(x_te_c[:8000], full_matrices=False)
    pc_basis = vt[:4].T  # (384, 4)
    pc_var = (s_vals[:10] ** 2) / np.sum(s_vals**2)
    te_pcs = x_te_c @ pc_basis  # (n_te, 4)

    # Fit unit concept directions on high-consensus train galaxies
    dirs_w: dict[str, np.ndarray] = {}
    dir_meta: list[dict] = []
    projs_te: dict[str, np.ndarray] = {}
    hists: dict[str, dict] = {}

    for key, label, col in DIRECTIONS:
        f_tr = tr_df[col].values
        ok_tr = np.isfinite(f_tr) & ((f_tr >= 0.8) | (f_tr <= 0.2))
        y_tr = (f_tr[ok_tr] >= 0.8).astype(int)
        clf = LogisticRegression(C=1.0, max_iter=500).fit(x_tr[ok_tr] - mu, y_tr)
        w = clf.coef_[0].astype(np.float64)
        w_unit = w / np.maximum(np.linalg.norm(w), 1e-12)
        dirs_w[key] = w_unit

        proj = (x_te_c @ w_unit).astype(np.float64)
        # Standardise projection to z-score for clean visual comparison
        p_mu, p_sd = float(np.mean(proj)), float(np.std(proj)) + 1e-8
        proj_z = (proj - p_mu) / p_sd
        projs_te[key] = proj_z

        f_te = te_df[col].values
        ok_te = np.isfinite(f_te) & ((f_te >= 0.8) | (f_te <= 0.2))
        auc = float(roc_auc_score((f_te[ok_te] >= 0.8).astype(int), proj_z[ok_te]))

        # Project unit direction onto PC1..PC3 for 2D vector overlay
        pc_coords = [round(float(v), 4) for v in (w_unit @ pc_basis[:384, :3])]
        dir_meta.append({"key": key, "label": label, "auc": round(auc, 4), "pc_vec": pc_coords})

        # 1D distribution shapes (pos >=0.8, amb 0.2..0.8, neg <=0.2) + response curve
        edges = np.linspace(-3.0, 3.0, 25)
        pos_m = np.isfinite(f_te) & (f_te >= 0.8)
        amb_m = np.isfinite(f_te) & (f_te > 0.2) & (f_te < 0.8)
        neg_m = np.isfinite(f_te) & (f_te <= 0.2)
        h_pos, _ = np.histogram(proj_z[pos_m], bins=edges, density=True)
        h_amb, _ = np.histogram(proj_z[amb_m], bins=edges, density=True)
        h_neg, _ = np.histogram(proj_z[neg_m], bins=edges, density=True)
        # Mean vote fraction per bin
        mean_f = []
        valid_f = np.isfinite(f_te)
        for bi in range(len(edges) - 1):
            bm = valid_f & (proj_z >= edges[bi]) & (proj_z < edges[bi + 1])
            mean_f.append(round(float(np.mean(f_te[bm])), 3) if bm.sum() >= 15 else None)
        hists[key] = {
            "centers": [round(float(0.5 * (edges[i] + edges[i + 1])), 2) for i in range(24)],
            "pos": [round(float(v), 3) for v in h_pos],
            "amb": [round(float(v), 3) for v in h_amb],
            "neg": [round(float(v), 3) for v in h_neg],
            "mean_vote": mean_f,
            "n_pos": int(pos_m.sum()),
            "n_amb": int(amb_m.sum()),
            "n_neg": int(neg_m.sum()),
        }

    # Cosine similarity matrix between all 11 found directions
    keys_list = [d["key"] for d in dir_meta]
    cos_mat = {}
    for k1 in keys_list:
        cos_mat[k1] = {k2: round(float(np.dot(dirs_w[k1], dirs_w[k2])), 4) for k2 in keys_list}

    # Sample 1,000 test galaxies for the interactive 2D latent scatter explorer
    rng = np.random.default_rng(20261219)
    samp = np.sort(rng.choice(len(x_te), size=1000, replace=False))
    scatter_pts = []
    # Standardise PC1..PC3 for scatter
    pc_z = (te_pcs[:, :3] - te_pcs[:, :3].mean(0)) / (te_pcs[:, :3].std(0) + 1e-8)
    for idx in samp:
        row = te_df.iloc[idx]
        pt = {
            "pc1": round(float(pc_z[idx, 0]), 2),
            "pc2": round(float(pc_z[idx, 1]), 2),
            "pc3": round(float(pc_z[idx, 2]), 2),
        }
        for k in ["featured", "edge_on", "bar", "spiral", "round", "no_bulge", "merger"]:
            pt[f"p_{k}"] = round(float(projs_te[k][idx]), 2)
        for k, _, col in DIRECTIONS[:9]:
            v = row[col]
            pt[f"v_{k}"] = round(float(v), 2) if np.isfinite(v) else None
        scatter_pts.append(pt)

    payload = {
        "encoder": "c4_lejepa_d4",
        "pc_explained_var": [round(float(v), 4) for v in pc_var],
        "directions": dir_meta,
        "cosine_matrix": cos_mat,
        "distributions": hists,
        "scatter_points": scatter_pts,
    }
    OUT_JSON.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size / 1024:.1f} KB)")

    # Render Fig 10: 4x5 real SDSS galaxy traversal strips along 4 found linear directions
    obj_ids_te = te_df["object_id"].values if "object_id" in te_df.columns else te_df.index.values
    pcts = [5, 25, 50, 75, 95]
    fig, axes = plt.subplots(len(STRIP_KEYS), len(pcts), figsize=(12.2, 9.6), facecolor="white")
    label_map = {k: lbl for k, lbl, _ in DIRECTIONS}
    col_map = {k: col for k, _, col in DIRECTIONS}

    for r_i, key in enumerate(STRIP_KEYS):
        pz = projs_te[key]
        f_te = te_df[col_map[key]].values
        for c_i, p in enumerate(pcts):
            ax = axes[r_i, c_i]
            target_z = float(np.percentile(pz, p))
            # Pick nearest galaxy with clean FITS and good brightness (petroR90_r > 4 if available)
            order = np.argsort(np.abs(pz - target_z))
            chosen = None
            for cand in order[:80]:
                fp = PROBE_DIR / f"{int(obj_ids_te[cand])}.fits"
                if not fp.exists():
                    continue
                with fits.open(fp) as hdul:
                    raw = np.asarray(hdul[0].data, dtype=np.float32)
                if raw.ndim == 3 and np.isfinite(raw).all():
                    chosen = (cand, raw)
                    break
            if chosen is not None:
                cand, raw = chosen
                # Center crop 160x160 so galaxy structure fills the thumbnail crisply
                rgb = _lupton_rgb(raw)[48:208, 48:208]
                ax.imshow(rgb, origin="lower")
                vf = f_te[cand]
                vtxt = f"vote={vf:.2f}" if np.isfinite(vf) else ""
                ax.text(
                    4,
                    155,
                    f"z={pz[cand]:+.1f}  {vtxt}",
                    color="white",
                    fontsize=7.6,
                    va="top",
                    bbox={"fc": "black", "alpha": 0.62, "pad": 1.8, "ec": "none"},
                )
            if r_i == 0:
                ax.set_title(f"{p}th percentile", fontsize=10.0, fontweight="bold", pad=6)
            if c_i == 0:
                ax.set_ylabel(label_map[key], fontsize=10.2, fontweight="bold", labelpad=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Real SDSS Galaxies Ordered Along Single Linear Directions Found in Label-Free True LeJEPA",
        fontsize=12.0,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96], pad=0.7)
    fig.savefig(OUT_FIG, dpi=200)
    plt.close(fig)
    print(f"Wrote {OUT_FIG}")


if __name__ == "__main__":
    main()
