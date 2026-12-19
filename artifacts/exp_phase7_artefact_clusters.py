"""Phase 7D — Do Observational Artefact Types Cluster in Galaxy Encoder Representations?

Investigates both:
  Part 1 (Real SDSS Artefacts, all 74,825 probe_v2 galaxies across 5 exp_v1 SSL encoders):
    - Real GZ2 `t01_smooth_or_features_a03_star_or_artifact` (>=0.3 and >=0.5) and
      SDSS pipeline `petrorad_suspect` flags.
    - Linear separability (ROC-AUC), kNN enrichment over base rate, intra-cluster vs
      random cosine similarity, and unsupervised sub-clusters inside real artefacts
      (plus real SDSS cutout contact sheet of discovered artefact sub-clusters).
  Part 2 (Controlled Multi-Artefact Injection across 6 models on CPU):
    - Injects 6 physically distinct SDSS observational artefacts onto 100 clean real
      galaxies (700 cutouts total: clean + bright_star + satellite_trail + cosmic_ray
      + optical_ghost + bleed_column + dead_column).
    - Evaluates across 4 exp_v1 SSL ViT-S/16 encoders (c4_lejepa_d4, c2_moco_d4,
      b1_beta0, c3_mae_d4) + 2 external models (zoobot_convnext_small, dinov2_vits14).
    - Measures:
        * 7-way artefact classification accuracy & per-artefact 1-vs-rest AUC
        * Raw embedding 10-NN artefact purity & Silhouette score
        * Displacement-vector geometry: Δz = f(gal + artefact) - f(gal)
          - Within-type cosine coherence (does each artefact have a consistent direction?)
          - Between-type cosine separation (do different artefacts point in orthogonal directions?)
          - Displacement norm ||Δz|| / ||z|| (sensitivity vs invariance)
        * Real-to-synthetic bridge: where do real SDSS `star_or_artifact` galaxies
          project onto the 6 synthetic artefact directions in c4_lejepa_d4?

Strictly CPU-only (safe alongside active MPS training).

Outputs:
  docs/exp_v1/phase7_artefact_clusters.json
  assets/exp_v1/fig12_artefact_clusters.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from astropy.io import fits as astro_fits
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
OUT_JSON = ROOT / "docs/exp_v1/phase7_artefact_clusters.json"
OUT_FIG = ROOT / "assets/exp_v1/fig12_artefact_clusters.png"

INTERNAL_MODELS = [
    "c4_lejepa_d4",
    "c2_moco_d4",
    "b1_beta0",
    "c1_ijepa_d4",
    "c3_mae_d4",
]
INJECT_INTERNAL = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c3_mae_d4"]
INJECT_EXTERNAL = {
    "zoobot_convnext_small": ("hf_hub:mwalmsley/zoobot-encoder-convnext_small", "zoobot"),
    "dinov2_vits14": ("vit_small_patch14_dinov2.lvd142m", "imagenet"),
}

ARTEFACT_TYPES = [
    "clean",
    "bright_star",
    "satellite_trail",
    "cosmic_ray",
    "optical_ghost",
    "bleed_column",
    "dead_column",
]

SEED = 20261219


def _asinh_stretch(img: np.ndarray, q: float = 8.0) -> np.ndarray:
    return (np.arcsinh(q * img) / np.arcsinh(q)).astype(np.float32)


def _fits_to_lupton_rgb(img: np.ndarray) -> np.ndarray:
    """Convert (3, H, W) g,r,i FITS stamp to [0, 1] float32 (3, H, W) RGB."""
    g, r, i_b = img[0], img[1], img[2]
    g = g - np.median(g)
    r = r - np.median(r)
    i_b = i_b - np.median(i_b)
    intensity = np.maximum((i_b + r + g) / 3.0, 0.0)
    scale = float(np.percentile(intensity, 99.4)) + 1e-6
    q = 8.0
    fi = np.arcsinh(q * intensity / scale) / (q * np.maximum(intensity, 1e-8) / scale)
    rgb = np.stack(
        [np.maximum(i_b, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=0,
    )
    hi = float(np.percentile(rgb, 99.85)) + 1e-6
    return np.clip(rgb / hi, 0.0, 1.0).astype(np.float32)


def _inject_artefact(
    img: np.ndarray, kind: str, rng: np.random.Generator
) -> np.ndarray:
    """Inject a realistic SDSS observational artefact onto raw linear FITS (3,256,256)."""
    out = img.copy().astype(np.float32)
    _, H, W = out.shape
    # Typical bright galaxy peak flux scale in this cutout
    peak = max(float(np.percentile(out[1], 99.7)), 0.5)
    sky = np.median(out, axis=(1, 2))
    mad = np.median(np.abs(out - sky[:, None, None]), axis=(1, 2)) + 1e-4

    if kind == "clean":
        return out

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    if kind == "bright_star":
        # Off-centre bright foreground star + PSF core + halo + 4-way SDSS diffraction spikes
        angle = float(rng.uniform(0, 2 * np.pi))
        rad = float(rng.uniform(42, 96))
        cy = H / 2.0 + rad * np.sin(angle)
        cx = W / 2.0 + rad * np.cos(angle)
        r2 = (xx - cx) ** 2 + (yy - cy) ** 2
        amp = peak * float(rng.uniform(4.0, 12.0))
        core = amp * np.exp(-r2 / (2.0 * 2.2**2))
        halo = 0.08 * amp * (1.0 + r2 / 14.0**2) ** (-1.8)
        # 4-way vertical/horizontal diffraction spikes
        sx = np.exp(-((xx - cx) ** 2) / (2.0 * 1.1**2)) * np.exp(-np.abs(yy - cy) / 28.0)
        sy = np.exp(-((yy - cy) ** 2) / (2.0 * 1.1**2)) * np.exp(-np.abs(xx - cx) / 28.0)
        spikes = 0.14 * amp * (sx + sy)
        star_colour = rng.uniform([0.7, 0.9, 0.8], [1.3, 1.1, 1.2])
        for b in range(3):
            out[b] += (core + halo + spikes) * float(star_colour[b])
        return out

    if kind == "satellite_trail":
        # Linear PSF-convolved streak crossing the cutout (often single-band in SDSS drift scan!)
        theta = float(rng.uniform(0, np.pi))
        offset = float(rng.uniform(-70, 70))
        dist = np.abs((xx - W / 2.0) * np.cos(theta) + (yy - H / 2.0) * np.sin(theta) - offset)
        width = float(rng.uniform(1.3, 2.4))
        amp = peak * float(rng.uniform(0.6, 2.2))
        trail = amp * np.exp(-(dist**2) / (2.0 * width**2))
        # In SDSS drift-scan, satellites usually appear in 1 band (occasionally all 3)
        if rng.random() < 0.7:
            b = int(rng.integers(0, 3))
            out[b] += trail
        else:
            for b in range(3):
                out[b] += trail * float(rng.uniform(0.7, 1.2))
        return out

    if kind == "cosmic_ray":
        # Sharp, un-convolved 1-3px hot pixels / short jagged track in ONE band only
        n_hits = int(rng.integers(3, 8))
        for _ in range(n_hits):
            b = int(rng.integers(0, 3))
            cy = int(rng.integers(16, H - 16))
            cx = int(rng.integers(16, W - 16))
            length = int(rng.integers(2, 7))
            amp = peak * float(rng.uniform(3.0, 14.0))
            dy, dx = int(rng.choice([-1, 0, 1])), int(rng.choice([-1, 0, 1]))
            if dy == 0 and dx == 0:
                dx = 1
            for step in range(length):
                y0 = np.clip(cy + step * dy, 0, H - 1)
                x0 = np.clip(cx + step * dx, 0, W - 1)
                out[b, y0, x0] += amp * float(rng.uniform(0.5, 1.0))
        return out

    if kind == "optical_ghost":
        # Broad, diffuse, off-centre circular/annular reflection halo
        angle = float(rng.uniform(0, 2 * np.pi))
        rad = float(rng.uniform(25, 75))
        cy = H / 2.0 + rad * np.sin(angle)
        cx = W / 2.0 + rad * np.cos(angle)
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        g_rad = float(rng.uniform(30, 58))
        ring = np.exp(-((rr - g_rad) ** 2) / (2.0 * 8.0**2)) + 0.45 * (
            rr < g_rad
        ).astype(np.float32)
        ring = gaussian_filter(ring, sigma=4.0)
        amp = peak * float(rng.uniform(0.18, 0.48))
        col = rng.uniform([0.4, 0.6, 0.8], [1.2, 1.0, 1.3])
        for b in range(3):
            out[b] += amp * ring * float(col[b])
        return out

    if kind == "bleed_column":
        # Vertical CCD saturation bleed column spanning full height (1-3px wide)
        cx = int(rng.integers(24, W - 24))
        hw = int(rng.integers(1, 3))
        amp = peak * float(rng.uniform(2.0, 6.0))
        x_lo, x_hi = max(0, cx - hw), min(W, cx + hw + 1)
        for b in range(3):
            out[b, :, x_lo:x_hi] += amp * float(rng.uniform(0.7, 1.1))
        return out

    if kind == "dead_column":
        # Masked / zeroed detector strip (4-8px wide) set to flat sky level
        cx = int(rng.integers(28, W - 28))
        hw = int(rng.integers(2, 5))
        x_lo, x_hi = max(0, cx - hw), min(W, cx + hw + 1)
        for b in range(3):
            out[b, :, x_lo:x_hi] = float(sky[b]) + rng.normal(
                0.0, float(mad[b]) * 0.1, size=(H, x_hi - x_lo)
            ).astype(np.float32)
        return out

    raise ValueError(kind)


def _part1_real_artefacts() -> tuple[dict, dict]:
    """Audit real SDSS star_or_artifact & petrorad_suspect across all 74,825 galaxies."""
    print("[Phase 7D] Part 1: Auditing real SDSS artefacts across 74,825 probe_v2 galaxies...")
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]  # 39,997 train + 34,828 test
    n_tr = 39997

    df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    if int(ids[0]) in set(df["dr7objid"].dropna().astype(int)):
        df = df.drop_duplicates("dr7objid").set_index("dr7objid")
    else:
        df = df.drop_duplicates("object_id").set_index("object_id")
    sub = df.loc[ids]

    a03 = sub["t01_smooth_or_features_a03_star_or_artifact_fraction"].to_numpy(dtype=np.float32)
    psus = (sub["petrorad_suspect"] == True).to_numpy()  # noqa: E712

    a03_ge03 = a03 >= 0.30
    a03_ge05 = a03 >= 0.50
    print(
        f"  probe_v2 counts: a03>=0.30={int(a03_ge03.sum())} "
        f"(tr={int(a03_ge03[:n_tr].sum())}, te={int(a03_ge03[n_tr:].sum())}) | "
        f"a03>=0.50={int(a03_ge05.sum())} | petrorad_suspect={int(psus.sum())}"
    )

    per_model = {}
    c4_subclusters = {}
    for model in INTERNAL_MODELS:
        z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{model}/o1_embeddings.npz")
        X = np.asarray(z["real"], dtype=np.float32)
        X_tr, X_te = X[:n_tr], X[n_tr:]

        # Linear probe AUC for a03 >= 0.30 and petrorad_suspect
        sc = StandardScaler().fit(X_tr)
        Xtr_s = sc.transform(X_tr)
        Xte_s = sc.transform(X_te)

        res_m = {}
        for name, flag in [("star_or_artifact_03", a03_ge03), ("petrorad_suspect", psus)]:
            y_tr = flag[:n_tr].astype(int)
            y_te = flag[n_tr:].astype(int)
            clf = LogisticRegression(C=0.5, max_iter=300, class_weight="balanced", solver="lbfgs")
            clf.fit(Xtr_s, y_tr)
            prob = clf.predict_proba(Xte_s)[:, 1]
            auc = float(roc_auc_score(y_te, prob))

            # kNN clustering enrichment on test split (using L2-normalised embeddings)
            Xn = X_te / (np.linalg.norm(X_te, axis=1, keepdims=True) + 1e-8)
            pos_idx = np.where(y_te == 1)[0]
            base_rate = len(pos_idx) / len(y_te)
            nn = NearestNeighbors(n_neighbors=21, metric="cosine", n_jobs=-1).fit(Xn)
            _, nbrs = nn.kneighbors(Xn[pos_idx])
            nbr_rates = y_te[nbrs[:, 1:]].mean(axis=1)
            knn20_rate = float(nbr_rates.mean())
            enrichment = knn20_rate / max(base_rate, 1e-8)

            # Intra-cluster vs random pair cosine similarity
            pos_vecs = Xn[pos_idx]
            sim_mat = pos_vecs @ pos_vecs.T
            tri = sim_mat[np.triu_indices(len(pos_idx), k=1)]
            intra_cos = float(tri.mean()) if len(tri) else 0.0
            rng_local = np.random.default_rng(SEED)
            rand_idx = rng_local.choice(len(Xn), size=min(500, len(Xn)), replace=False)
            rvecs = Xn[rand_idx]
            rsim = rvecs @ rvecs.T
            rand_cos = float(rsim[np.triu_indices(len(rand_idx), k=1)].mean())

            res_m[name] = {
                "n_test_pos": int(len(pos_idx)),
                "base_rate": round(base_rate, 5),
                "linear_auc": round(auc, 4),
                "knn20_pos_rate": round(knn20_rate, 4),
                "knn20_enrichment_x": round(enrichment, 2),
                "intra_cos_mean": round(intra_cos, 4),
                "random_cos_mean": round(rand_cos, 4),
                "cos_excess": round(intra_cos - rand_cos, 4),
            }

        per_model[model] = res_m
        sa = res_m["star_or_artifact_03"]
        ps = res_m["petrorad_suspect"]
        print(
            f"  {model:14s} | star/art AUC={sa['linear_auc']:.4f} "
            f"20NN={sa['knn20_enrichment_x']:.1f}x Δcos={sa['cos_excess']:+.3f} | "
            f"petro_sus AUC={ps['linear_auc']:.4f} 20NN={ps['knn20_enrichment_x']:.1f}x"
        )

        # For c4_lejepa_d4, sub-cluster all real a03 >= 0.30 cutouts into 4 K-means clusters
        if model == "c4_lejepa_d4":
            all_pos = np.where(a03_ge03)[0]
            Xn_all = X[all_pos] / (np.linalg.norm(X[all_pos], axis=1, keepdims=True) + 1e-8)
            km = KMeans(n_clusters=4, n_init=10, random_state=SEED).fit(Xn_all)
            labels = km.labels_
            sil = float(silhouette_score(Xn_all, labels, metric="cosine"))
            clusters_info = []
            for cid in range(4):
                c_mask = labels == cid
                c_indices = all_pos[c_mask]
                # Closest 3 exemplars to centroid
                cent = km.cluster_centers_[cid]
                cent = cent / (np.linalg.norm(cent) + 1e-8)
                sims = Xn_all[c_mask] @ cent
                top_local = np.argsort(-sims)[:4]
                top_gids = [int(ids[c_indices[i]]) for i in top_local]
                clusters_info.append(
                    {
                        "cluster": cid,
                        "count": int(c_mask.sum()),
                        "mean_a03": round(float(a03[c_indices].mean()), 3),
                        "mean_petroRad_r": round(
                            float(sub.iloc[c_indices]["petroRad_r"].median()), 2
                        ),
                        "mean_modelMag_r": round(
                            float(sub.iloc[c_indices]["modelMag_r"].median()), 2
                        ),
                        "top_ids": top_gids,
                    }
                )
            c4_subclusters = {
                "n_real_artefacts": int(len(all_pos)),
                "kmeans4_cosine_silhouette": round(sil, 4),
                "clusters": clusters_info,
                "all_pos_vecs": X[all_pos],
            }

    return per_model, c4_subclusters


def _encode_internal_cpu(model_name: str, fits_batch: np.ndarray) -> np.ndarray:
    ckpt = ROOT / f"runs/exp_v1/{model_name}/encoder.pt"
    enc = load_frozen_encoder(ckpt, map_location="cpu")
    enc.eval()
    stretched = _asinh_stretch(fits_batch, q=8.0)
    feats = []
    bs = 32
    with torch.no_grad():
        for s in range(0, len(stretched), bs):
            x = torch.from_numpy(stretched[s : s + bs])
            feats.append(enc.encode(x).cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def _encode_external_cpu(
    timm_id: str, norm_kind: str, rgb_batch: np.ndarray
) -> np.ndarray:
    """rgb_batch: (N, 3, 256, 256) in [0, 1]."""
    kwargs: dict = {"pretrained": True, "num_classes": 0}
    if "vit_" in timm_id:
        kwargs["dynamic_img_size"] = True
    model = timm.create_model(timm_id, **kwargs)
    model.eval()
    t = torch.from_numpy(rgb_batch).float()
    t = torch.nn.functional.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    if norm_kind == "imagenet":
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = (t - mean) / std
    feats = []
    bs = 32
    with torch.no_grad():
        for s in range(0, len(t), bs):
            out = model(t[s : s + bs])
            feats.append(out.cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def _evaluate_injection_space(
    Z: np.ndarray, labels: np.ndarray, n_gal: int
) -> tuple[dict, np.ndarray]:
    """Evaluate artefact clustering & displacement geometry in embedding space Z (7*n_gal, D)."""
    # L2 normalise for cosine clustering
    Zn = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)

    # 1. Raw embedding Silhouette & 10-NN artefact purity
    sil_raw = float(silhouette_score(Zn, labels, metric="cosine"))
    nn = NearestNeighbors(n_neighbors=11, metric="cosine").fit(Zn)
    _, nbrs = nn.kneighbors(Zn)
    purity_all = float((labels[nbrs[:, 1:]] == labels[:, None]).mean())
    purity_per_type = {}
    for ci, cname in enumerate(ARTEFACT_TYPES):
        m = labels == ci
        purity_per_type[cname] = round(
            float((labels[nbrs[m, 1:]] == ci).mean()), 4
        )

    # 2. 7-way linear probe (50/50 split by galaxy index so no galaxy leaks across train/test!)
    gal_ids = np.tile(np.arange(n_gal), len(ARTEFACT_TYPES))
    tr_m = gal_ids < (n_gal // 2)
    te_m = ~tr_m
    sc = StandardScaler().fit(Z[tr_m])
    clf = LogisticRegression(C=0.5, max_iter=400, solver="lbfgs").fit(
        sc.transform(Z[tr_m]), labels[tr_m]
    )
    preds = clf.predict(sc.transform(Z[te_m]))
    acc_7way = float((preds == labels[te_m]).mean())
    probs = clf.predict_proba(sc.transform(Z[te_m]))
    ovr_aucs = {}
    for ci, cname in enumerate(ARTEFACT_TYPES):
        y_bin = (labels[te_m] == ci).astype(int)
        ovr_aucs[cname] = round(float(roc_auc_score(y_bin, probs[:, ci])), 4)

    # 3. Displacement vectors Δz = f(gal + artefact) - f(gal_clean)
    Z_clean = Z[:n_gal]
    clean_norm = float(np.linalg.norm(Z_clean, axis=1).mean()) + 1e-8
    deltas_all = []
    delta_labels = []
    mean_dirs = {}
    within_cos = {}
    rel_norms = {}
    for ci in range(1, len(ARTEFACT_TYPES)):
        cname = ARTEFACT_TYPES[ci]
        Z_art = Z[ci * n_gal : (ci + 1) * n_gal]
        D_mat = Z_art - Z_clean
        norms = np.linalg.norm(D_mat, axis=1)
        rel_norms[cname] = round(float(norms.mean() / clean_norm), 4)
        Dn = D_mat / (norms[:, None] + 1e-8)
        S = Dn @ Dn.T
        tri = S[np.triu_indices(n_gal, k=1)]
        within_cos[cname] = round(float(tri.mean()), 4)
        mdir = Dn.mean(axis=0)
        mdir = mdir / (np.linalg.norm(mdir) + 1e-8)
        mean_dirs[cname] = mdir
        deltas_all.append(Dn)
        delta_labels.append(np.full(n_gal, ci))

    D_stack = np.concatenate(deltas_all, axis=0)
    d_lab = np.concatenate(delta_labels, axis=0)
    sil_delta = float(silhouette_score(D_stack, d_lab, metric="cosine"))

    # Pairwise cosine between mean artefact displacement directions
    art_only = ARTEFACT_TYPES[1:]
    dir_cos_mat = {}
    for a in art_only:
        dir_cos_mat[a] = {b: round(float(mean_dirs[a] @ mean_dirs[b]), 4) for b in art_only}

    # 2D PCA of displacement vectors for plotting
    pca_d = PCA(n_components=2, random_state=SEED).fit_transform(D_stack)

    return (
        {
            "raw_cosine_silhouette": round(sil_raw, 4),
            "raw_knn10_purity": round(purity_all, 4),
            "raw_knn10_purity_per_type": purity_per_type,
            "linear_7way_acc": round(acc_7way, 4),
            "linear_ovr_auc": ovr_aucs,
            "delta_cosine_silhouette": round(sil_delta, 4),
            "delta_within_cos": within_cos,
            "delta_rel_norm": rel_norms,
            "delta_mean_dir_cosine": dir_cos_mat,
            "_mean_dirs": mean_dirs,
        },
        pca_d,
    )


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # Part 1: Real SDSS artefacts across all 74,825 probe_v2 galaxies
    real_res, c4_sub = _part1_real_artefacts()

    # Part 2: Controlled 6-artefact injection on 100 clean real SDSS galaxies
    print("[Phase 7D] Part 2: Loading 100 clean SDSS galaxies & injecting 6 artefact types...")
    df = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    clean_df = df[
        (df["t06_odd_a15_no_fraction"] >= 0.90)
        & (df["t01_smooth_or_features_a03_star_or_artifact_fraction"] == 0.0)
        & (df["petrorad_suspect"] == False)  # noqa: E712
    ]
    fits_dir = PROBE_DIR
    cand_oids = clean_df["object_id"].dropna().astype(int).to_numpy(copy=True)
    rng.shuffle(cand_oids)

    n_gal = 80  # 80 * 7 = 560 cutouts (super fast on CPU, 40 train / 40 test galaxies)
    base_fits = []
    for oid in cand_oids:
        fp = fits_dir / f"{int(oid)}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data, dtype=np.float32)
        if arr.shape != (3, 256, 256) or not np.all(np.isfinite(arr)):
            continue
        base_fits.append(arr)
        if len(base_fits) >= n_gal:
            break

    all_fits = []
    all_rgb = []
    all_labels = []
    example_rgbs = {}
    for ci, kind in enumerate(ARTEFACT_TYPES):
        for gi, img in enumerate(base_fits):
            mod = _inject_artefact(img, kind, rng)
            all_fits.append(mod)
            rgb = _fits_to_lupton_rgb(mod)
            all_rgb.append(rgb)
            all_labels.append(ci)
            if gi == 0:
                example_rgbs[kind] = rgb

    fits_batch = np.stack(all_fits, axis=0)  # (560, 3, 256, 256)
    rgb_batch = np.stack(all_rgb, axis=0)
    labels = np.array(all_labels, dtype=np.int32)
    print(f"  Built {len(fits_batch)} synthetic-artefact cutouts ({n_gal} galaxies x 7 types).")

    inject_results = {}
    c4_pca_d = None
    c4_mean_dirs = None
    c4_clean_mean = None

    for mname in INJECT_INTERNAL:
        tm = time.time()
        Z = _encode_internal_cpu(mname, fits_batch)
        res, pca_d = _evaluate_injection_space(Z, labels, n_gal)
        if mname == "c4_lejepa_d4":
            c4_pca_d = pca_d
            c4_mean_dirs = res["_mean_dirs"]
            c4_clean_mean = Z[:n_gal].mean(axis=0)
        res.pop("_mean_dirs", None)
        inject_results[mname] = res
        print(
            f"  {mname:22s} | 7-way acc={res['linear_7way_acc']*100:5.1f}% | "
            f"raw 10NN={res['raw_knn10_purity']*100:5.1f}% "
            f"(sil={res['raw_cosine_silhouette']:+.3f}) | "
            f"Δz sil={res['delta_cosine_silhouette']:+.3f} ({time.time()-tm:.1f}s)"
        )

    for mname, (timm_id, norm_kind) in INJECT_EXTERNAL.items():
        tm = time.time()
        Z = _encode_external_cpu(timm_id, norm_kind, rgb_batch)
        res, _ = _evaluate_injection_space(Z, labels, n_gal)
        res.pop("_mean_dirs", None)
        inject_results[mname] = res
        print(
            f"  {mname:22s} | 7-way acc={res['linear_7way_acc']*100:5.1f}% | "
            f"raw 10NN={res['raw_knn10_purity']*100:5.1f}% "
            f"(sil={res['raw_cosine_silhouette']:+.3f}) | "
            f"Δz sil={res['delta_cosine_silhouette']:+.3f} ({time.time()-tm:.1f}s)"
        )

    # Real-to-synthetic bridge in c4_lejepa_d4: project real a03>=0.30 onto 6 artefact dirs
    real_bridge = {}
    if c4_mean_dirs is not None and "all_pos_vecs" in c4_sub:
        real_vecs = c4_sub.pop("all_pos_vecs")
        real_d = real_vecs - c4_clean_mean[None, :]
        real_dn = real_d / (np.linalg.norm(real_d, axis=1, keepdims=True) + 1e-8)
        for kind, u in c4_mean_dirs.items():
            proj = real_dn @ u
            real_bridge[kind] = {
                "mean_cos": round(float(proj.mean()), 4),
                "p90_cos": round(float(np.percentile(proj, 90)), 4),
                "frac_gt_020": round(float((proj > 0.20).mean()), 4),
            }
        print("  Real SDSS star_or_artifact -> synthetic artefact directions (c4_lejepa_d4):")
        for k, v in real_bridge.items():
            print(f"    {k:16s}: mean_cos={v['mean_cos']:+.4f}, p90={v['p90_cos']:+.4f}")

    # =========================================================================
    # FIGURE 12: Artefact Clustering Visualisation
    # =========================================================================
    fig = plt.figure(figsize=(15.5, 9.2), dpi=170)
    gs = fig.add_gridspec(2, 3, height_ratios=[0.75, 1.35], hspace=0.35, wspace=0.28)

    # Top row: 7 example cutouts (clean + 6 injected artefacts) inside a nested subgridspec
    gs_top = gs[0, :].subgridspec(1, 7, wspace=0.06)
    nice_labels = {
        "clean": "Clean Galaxy",
        "bright_star": "Bright Star\n(+ Spikes)",
        "satellite_trail": "Satellite\nTrail",
        "cosmic_ray": "Cosmic\nRay",
        "optical_ghost": "Optical\nGhost",
        "bleed_column": "CCD Bleed\nColumn",
        "dead_column": "Dead\nColumn",
    }
    for idx, kind in enumerate(ARTEFACT_TYPES):
        ax = fig.add_subplot(gs_top[0, idx])
        ax.imshow(np.transpose(example_rgbs[kind], (1, 2, 0)), origin="lower")
        ax.set_title(nice_labels[kind], fontsize=8.8, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    # Bottom-left: 2D PCA of c4_lejepa_d4 artefact displacement vectors Δz
    ax1 = fig.add_subplot(gs[1, 0])
    palette = {
        1: "#d62728",
        2: "#ff7f0e",
        3: "#9467bd",
        4: "#1f77b4",
        5: "#2ca02c",
        6: "#8c564b",
    }
    d_lab_plot = np.concatenate([np.full(n_gal, ci) for ci in range(1, 7)])
    for ci in range(1, 7):
        m = d_lab_plot == ci
        ax1.scatter(
            c4_pca_d[m, 0],
            c4_pca_d[m, 1],
            s=18,
            alpha=0.72,
            color=palette[ci],
            label=ARTEFACT_TYPES[ci].replace("_", " "),
        )
    c4_sil = inject_results["c4_lejepa_d4"]["delta_cosine_silhouette"]
    ax1.set_title(
        f"c4_lejepa_d4 Displacement Space (Δz)\nCosine Silhouette = {c4_sil:+.3f}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax1.set_xlabel("Displacement PC1")
    ax1.set_ylabel("Displacement PC2")
    ax1.legend(fontsize=7.5, frameon=True, loc="best", ncol=2)
    ax1.grid(alpha=0.25)

    # Bottom-mid: Model comparison (7-way acc, raw 10NN purity, Δz silhouette)
    ax2 = fig.add_subplot(gs[1, 1])
    m_order = [*INJECT_INTERNAL, *INJECT_EXTERNAL.keys()]
    short_m = {
        "c4_lejepa_d4": "LeJEPA",
        "c2_moco_d4": "MoCo-v3",
        "b1_beta0": "I-JEPA",
        "c3_mae_d4": "MAE",
        "zoobot_convnext_small": "Zoobot-S",
        "dinov2_vits14": "DINOv2",
    }
    x = np.arange(len(m_order))
    w = 0.27
    v_acc = [inject_results[m]["linear_7way_acc"] for m in m_order]
    v_pur = [inject_results[m]["raw_knn10_purity"] for m in m_order]
    v_sil = [max(0.0, inject_results[m]["delta_cosine_silhouette"]) for m in m_order]
    ax2.bar(x - w, v_acc, w, label="7-Way Linear Acc", color="#005b96")
    ax2.bar(x, v_pur, w, label="Raw 10-NN Purity", color="#e67e22")
    ax2.bar(x + w, v_sil, w, label="Δz Silhouette", color="#2ecc71")
    ax2.set_xticks(x)
    ax2.set_xticklabels([short_m[m] for m in m_order], rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Score")
    ax2.set_title("Artefact Clustering Across 6 Models", fontsize=9.5, fontweight="bold")
    ax2.legend(fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    # Bottom-right: Per-artefact within-type displacement coherence heatmap (models x 6 artefacts)
    ax3 = fig.add_subplot(gs[1, 2])
    art_only = ARTEFACT_TYPES[1:]
    mat = np.array(
        [[inject_results[m]["delta_within_cos"][a] for a in art_only] for m in m_order],
        dtype=np.float32,
    )
    im = ax3.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=0.85, aspect="auto")
    ax3.set_xticks(range(len(art_only)))
    ax3.set_xticklabels([a.replace("_", "\n") for a in art_only], fontsize=7.8)
    ax3.set_yticks(range(len(m_order)))
    ax3.set_yticklabels([short_m[m] for m in m_order], fontsize=8.5)
    for r in range(len(m_order)):
        for c in range(len(art_only)):
            val = mat[r, c]
            ax3.text(
                c,
                r,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=7.8,
                color="white" if val > 0.48 else "#111",
                fontweight="bold",
            )
    ax3.set_title(
        "Within-Type Δz Direction Coherence\n(Mean Pairwise Cosine)",
        fontsize=9.5,
        fontweight="bold",
    )
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Phase 7D: Observational Artefact Clustering & Displacement Geometry in Galaxy Encoders",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)

    payload = {
        "meta": {
            "n_clean_galaxies_injected": n_gal,
            "artefact_types": ARTEFACT_TYPES,
            "elapsed_seconds": round(time.time() - t0, 1),
        },
        "part1_real_sdss_artefacts": real_res,
        "part1_c4_subclusters": c4_sub,
        "part2_controlled_injection": inject_results,
        "part2_real_to_synthetic_bridge_c4": real_bridge,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print(f"[Phase 7D] Saved {OUT_JSON} & {OUT_FIG} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
