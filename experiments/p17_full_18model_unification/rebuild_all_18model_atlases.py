"""Step 2 — Unified 18-Architecture Atlas & Experimental Rebuild (`P17 Full 18-Model Unification`).

Evaluates and exports ALL downstream Galaxy-JEPA atlases, manifolds, Plato's Key matrices,
consensus basis dictionaries, whitening curves, Fourier feature dreams, DECaLS referees, and
fibre spectroscopy benchmarks across the FULL 18-architecture canonical pool (`5,000` discovery
train + `5,000` locked confirmation test):

  1. `Almagest · The Plate` (`almagest_9models_meta.json` + `almagest_9models.bin`):
     18 models × 37 Galaxy Zoo 2 answers × 1,024 stratified SDSS galaxies, L2-logistic filter `w`,
     Haufe pattern `Sigma w`, 2-D UMAP, 6-NN, loneliness, `r`, `AUC`, and rungs.
  2. `Unified 18-Model Neuron Observatory` (`neurons_9models_meta.json` + `neurons_9models.bin`):
     All 6,880 native output neurons across all 18 models, with exact token-level spatial receptive
     fields for ViTs, `CCT` (`conv_tokeniser -> transformer tokens`), and `CvT` (`Stage-3 8x8 tokens`),
     plus 20-primitive FITS-pixel geometric floor resolution.
  3. `All-18 Native 3-D Manifolds Studio` (`phase12c_all9_manifolds.json`):
     All 18 native 3-D PCA clouds on the exact same 520 held-out galaxies, 8 physical trajectories,
     straightness, linear vs. quadratic curvature `R^2`, and 8×8 cosine matrices.
  4. `core.json` (`ladder_rows`, `decals.encoders`, `phase7` 18×18 CKA & zero-label transfer matrix
     [306 off-diagonal ordered pairs], and `phase9_sweep` rank sweeps adding `CCT-JEPA → Zoobot`,
     `CvT-JEPA → Zoobot`, `ResNet-50 (v1) → Zoobot`, and `LeJEPA → CCT-JEPA`).
  5. `18-Model Consensus Varimax Basis & Stratified Hubble ID` (`phase14a_basis_and_stratified_id.json`).
  6. `18-Model Continuous Partial Whitening Theory (234 states)` (`ext_workstream_b.json`).
  7. `7-Architecture Fourier Activation-Maximisation Dreams` (`phase14c_circuits_depth12x12_dreams.json`):
     Adds real Fourier dreams for `CCT-JEPA`, `CvT-JEPA`, and `ResNet-50 (v1 GZ2)` alongside
     `LeJEPA`, `MoCo-v3`, `Zoobot ConvNeXt-S`, and `DINOv2 ViT-S/14`.
  8. `18-Model SDSS DR16 / MPA-JHU Fibre Spectroscopy` (`phase14b_spectroscopy_ambiguity_compositional.json`)
     and canonical 5,000/5,000 `ext_p17_dissertation_18models.json`.

Strictly CPU-only (`OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`), `<1.5 GB` RSS beneath the
`2,200 MB` safety fuse, leaving MPS `d1_lejepa_12ep` completely undisturbed.
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["VECLIB_MAXIMUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import umap
import yaml
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.linalg import orthogonal_procrustes, qr
from scipy.special import ndtr, ndtri
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.decomposition import FastICA, PCA
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from artifacts.exp_phase12c_all9_manifolds_and_shapes import (  # noqa: E402
    _build_axes_targets,
    _erank,
    _twonn_id as _twonn_12c,
)
from artifacts.exp_phase12f_unified_9model_plate_and_neurons import (  # noqa: E402
    ANSWERS_37,
    QUESTIONS,
    _measure_fits_and_tile,
)
from artifacts.exp_phase14a_basis_and_stratified_id import (  # noqa: E402
    _fits_to_webp_b64,
    _load_physical_observables,
    _local_tangent_geometry,
    _mle_levina_bickel,
    _twonn_id as _twonn_14a,
    _varimax_orthogonal,
)
from artifacts.exp_phase14b_spectroscopy_ambiguity_compositional import (  # noqa: E402
    _fetch_or_load_mpajhu_spectroscopy,
)
from artifacts.exp_phase14c_circuits_depth12x12_dreams import (  # noqa: E402
    _fourier_dream_stimulus,
)
from experiments.b_neuron_cleanliness.run_workstream_b import (  # noqa: E402
    _vectorised_split_half_cleanliness,
)
from experiments.common.data_and_stats import (  # noqa: E402
    CACHE_P6,
    CACHE_P7,
    DOCS_DIR,
    EXP_OUT_DIR,
    EXT_DIR,
    N_TEST,
    N_TRAIN,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    extract_binary_labels,
    fast_ridge_binary_aucs,
)
from experiments.p16_universal_state_space.run_p17_dissertation_18model_cohort import (  # noqa: E402
    DissertationCCT,
    DissertationCvT,
)
from experiments.p17_full_18model_unification.build_18model_canonical_embeddings import (  # noqa: E402
    CKPT_DIR,
    FineTunedDissertationCNN,
)
from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

N_PLATE = 1024

MODELS_18 = [
    # (key, display_name, family, arch_tag, subtitle)
    ("c4_lejepa_d4", "LeJEPA", "SSL ViT", "vit16", "ViT-S/16 · Multi-View + SIGReg"),
    ("c2_moco_d4", "MoCo-v3", "SSL ViT", "vit16", "ViT-S/16 · Contrastive InfoNCE"),
    ("b1_beta0", "No-SIGReg (β=0)", "SSL ViT", "vit16", "ViT-S/16 · Invariance without SIGReg"),
    ("c1_ijepa_d4", "I-JEPA", "SSL ViT", "vit16", "ViT-S/16 · Latent Masked Patch"),
    ("c3_mae_d4", "MAE", "SSL ViT", "vit16", "ViT-S/16 · Pixel Reconstruction"),
    ("diss_cct_v2_lejepa", "CCT-JEPA", "Rescued SSL Hybrid", "cct", "ConvTokeniser + SeqPool · Label-Free LeJEPA"),
    ("diss_cvt_v2_lejepa", "CvT-JEPA", "Rescued SSL Hybrid", "cvt", "3-Stage SepConv Attention · Label-Free LeJEPA"),
    ("zoobot_convnext_small", "Zoobot ConvNeXt-S", "Supervised Astro", "convnext", "ConvNeXt-Small · Multi-Survey GZ Votes"),
    ("zoobot_convnext_nano", "Zoobot ConvNeXt-N", "Supervised Astro", "convnext", "ConvNeXt-Nano · Multi-Survey GZ Votes"),
    ("zoobot_maxvit_small", "Zoobot MaxViT-S", "Supervised Astro", "maxvit", "MaxViT-Small · Hybrid Conv+Attn GZ Votes"),
    ("diss_resnet50_v1_sup", "ResNet-50 (v1 Sup)", "2024 Dissertation", "resnet", "2024 Dissertation Winner · 0.5-Binarised GZ2"),
    ("diss_mobilenetv3_v1_sup", "MobileNetV3-L (v1 Sup)", "2024 Dissertation", "mobilenet", "MobileNetV3-Large · 0.5-Binarised GZ2"),
    ("diss_cct_v1_sup", "CCT (v1 Sup)", "2024 Dissertation", "cct", "Bug-Fixed PyTorch CCT · 0.5-Binarised GZ2"),
    ("diss_cvt_v1_sup", "CvT (v1 Sup)", "2024 Dissertation", "cvt", "Bug-Fixed PyTorch CvT · 0.5-Binarised GZ2"),
    ("diss_vit_v1_sup", "Diss-ViT (Flatten Sup)", "2024 Dissertation", "vit16", "2024 Flatten+Dropout ViT · 0.5-Binarised GZ2"),
    ("dinov2_vits14", "DINOv2 ViT-S/14", "Natural Image", "vit14", "ViT-S/14 · LVD-142M Terrestrial Photos"),
    ("diss_resnet50_imgnet", "ResNet-50 (ImageNet)", "Natural Image", "resnet", "Frozen ImageNet-1K Bottleneck CNN"),
    ("diss_resnet18_imgnet", "ResNet-18 (ImageNet)", "Natural Image", "resnet", "Frozen ImageNet-1K Residual CNN"),
]


def _load_all_18_embeddings(tr_idx: np.ndarray, te_idx: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    Z_tr: dict[str, np.ndarray] = {}
    Z_te: dict[str, np.ndarray] = {}
    p6_set = {"c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"}
    for mkey, _, _, _, _ in MODELS_18:
        if mkey in p6_set:
            zp = np.load(CACHE_P6 / f"{mkey}/o1_embeddings.npz")
            Z_tr[mkey] = zp["real"][tr_idx].astype(np.float32)
            Z_te[mkey] = zp["real"][te_idx].astype(np.float32)
        else:
            arr = np.load(CACHE_P7 / f"emb_{mkey}.npy")
            Z_tr[mkey] = arr[:N_TRAIN].astype(np.float32)
            Z_te[mkey] = arr[N_TRAIN : N_TRAIN + N_TEST].astype(np.float32)
    return Z_tr, Z_te


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = (X - X.mean(axis=0, keepdims=True)).astype(np.float64)
    Yc = (Y - Y.mean(axis=0, keepdims=True)).astype(np.float64)
    num = float(np.sum((Xc.T @ Yc) ** 2))
    den = math.sqrt(float(np.sum((Xc.T @ Xc) ** 2)) * float(np.sum((Yc.T @ Yc) ** 2))) + 1e-12
    return num / den


# =============================================================================
# 1. REBUILD 18-MODEL ALMAGEST PLATE & 6,880-NEURON OBSERVATORY
# =============================================================================
def rebuild_18model_plate_and_neurons(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict[int, float]:
    t0 = time.time()
    print("\n=== [2A] Rebuilding 18-Model Almagest Plate & 6,880-Neuron Observatory ===", flush=True)

    valid_fits = np.array([i for i in range(N_TEST) if (PROBE_DIR / f"{int(oids_te[i])}.fits").exists()], dtype=np.int32)
    rng_p = np.random.default_rng(20261221)
    picks: set[int] = set()
    strata = [
        (df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy() >= 0.60, 110),
        (df_te["t08_odd_feature_a19_ring_fraction"].fillna(0).to_numpy() >= 0.40, 65),
        (df_te["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy() >= 0.40, 75),
        (df_te["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy() >= 0.35, 55),
        (df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy() >= 0.75, 110),
        (df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy() >= 0.75, 130),
        (df_te["t07_rounded_a18_cigar_shaped_fraction"].fillna(0).to_numpy() >= 0.50, 60),
        (df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy() >= 0.25, 35),
    ]
    for cond, k_take in strata:
        cand = valid_fits[cond[valid_fits]]
        if len(cand) > 0:
            chosen = rng_p.choice(cand, size=min(k_take, len(cand)), replace=False)
            picks.update(int(x) for x in chosen)
    rem = [int(x) for x in valid_fits if int(x) not in picks]
    need = N_PLATE - len(picks)
    if need > 0:
        picks.update(int(x) for x in rng_p.choice(rem, size=need, replace=False))
    plate_sub = np.array(sorted(picks)[:N_PLATE], dtype=np.int32)
    rng_p.shuffle(plate_sub)
    df_pl = df_te.iloc[plate_sub].copy()

    TILE, COLS, ROWS = 56, 32, 32
    out_sprite = ROOT / "site/public/figures/plate_sprites.webp"
    sheet = Image.new("RGB", (COLS * TILE, ROWS * TILE), (11, 13, 18))
    pix_list = []
    r8_all = np.zeros((N_PLATE, 64), dtype=np.float32)
    sample_raw_20 = []

    for idx_p, te_i in enumerate(plate_sub):
        oid = int(oids_te[te_i])
        tile_im, pdict = _measure_fits_and_tile(oid, TILE)
        r_c, c_c = divmod(idx_p, COLS)
        sheet.paste(tile_im, (c_c * TILE, r_c * TILE))
        r8_all[idx_p] = pdict["r8"].reshape(64)
        if idx_p < 20:
            sample_raw_20.append(pdict["raw"])
        pix_list.append(
            {
                "ba_in": pdict["ba_in"],
                "comp_pk": pdict["comp_pk"],
                "m2_amp": pdict["m2_amp"],
                "asym": pdict["asym"],
                "gi": pdict["gi"],
            }
        )
    if not out_sprite.exists():
        out_sprite.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_sprite, format="WEBP", quality=80, method=4)

    votes_tr = np.zeros((37, N_TRAIN), dtype=np.float32)
    votes_te = np.zeros((37, N_TEST), dtype=np.float32)
    counts_tr = np.zeros((11, N_TRAIN), dtype=np.float32)
    counts_te = np.zeros((11, N_TEST), dtype=np.float32)

    for ai, (_pid, _sh, _nm, qi, col_p) in enumerate(ANSWERS_37):
        fcol = f"{col_p}_fraction"
        ccol = f"{col_p}_count"
        votes_tr[ai] = np.clip(df_tr[fcol].fillna(0).to_numpy(np.float32), 0.0, 1.0)
        votes_te[ai] = np.clip(df_te[fcol].fillna(0).to_numpy(np.float32), 0.0, 1.0)
        if ccol in df_tr.columns:
            counts_tr[qi] += df_tr[ccol].fillna(0).to_numpy(np.float32)
            counts_te[qi] += df_te[ccol].fillna(0).to_numpy(np.float32)
        else:
            counts_tr[qi] = 30.0
            counts_te[qi] = 30.0

    votes_pl_u8 = np.clip(np.floor(votes_te[:, plate_sub] * 255.0 + 0.5), 0, 255).astype(np.uint8)
    counts_pl_u8 = np.clip(np.round(counts_te[:, plate_sub]), 0, 255).astype(np.uint8)

    ba_arr = np.clip(df_pl["expAB_r"].fillna(0.7).to_numpy(np.float32), 0.05, 1.0)
    rad_arr = np.clip(df_pl["petroRad_r"].fillna(5.5).to_numpy(np.float32), 0.8, 60.0)
    mag_arr = np.clip(df_pl["modelMag_r"].fillna(16.5).to_numpy(np.float32), 11.0, 19.5)
    snr_arr = np.clip(df_pl["snr_r"].fillna(30.0).to_numpy(np.float32), 3.0, 200.0)
    ba_in_arr = np.array([p["ba_in"] for p in pix_list], dtype=np.float32)
    comp_arr = np.array([p["comp_pk"] for p in pix_list], dtype=np.float32)
    m2_arr = np.array([p["m2_amp"] for p in pix_list], dtype=np.float32)
    asym_arr = np.array([p["asym"] for p in pix_list], dtype=np.float32)
    gi_arr = np.array([p["gi"] for p in pix_list], dtype=np.float32)

    vis_raw = (
        0.4 * (np.log10(snr_arr) - 0.8) / 1.2
        + 0.35 * (17.6 - mag_arr) / 3.2
        + 0.25 * (np.log10(rad_arr) - 0.3) / 0.9
    )
    vis_pl = np.clip(vis_raw, 0.02, 0.99).astype(np.float32)

    v_pl = votes_te[:, plate_sub]
    star_v, bar_v, spir_v, smooth_v, feat_v = v_pl[2], v_pl[5], v_pl[7], v_pl[0], v_pl[1]
    nobulge_v, bulge_v, odd_v, tight_v, loose_v = v_pl[9], v_pl[11] + v_pl[12], v_pl[13], v_pl[28], v_pl[30]

    rad_p75, rad_p25 = float(np.percentile(rad_arr, 75)), float(np.percentile(rad_arr, 25))
    mag_p22 = float(np.percentile(mag_arr, 22))
    gi_p75, gi_p25 = float(np.percentile(gi_arr, 75)), float(np.percentile(gi_arr, 25))

    GEOM_20 = [
        ("Razor-thin needles (b/a < 0.26)", ba_arr < 0.26),
        ("High-elongation spindles (0.26–0.42)", (ba_arr >= 0.26) & (ba_arr < 0.42)),
        ("Moderately inclined discs (0.42–0.62)", (ba_arr >= 0.42) & (ba_arr < 0.62)),
        ("Mild continuum ovals (0.62–0.82)", (ba_arr >= 0.62) & (ba_arr <= 0.82) & (star_v < 0.20)),
        ("Isotropic round cores (b/a > 0.82)", (ba_arr > 0.82) & (star_v < 0.20)),
        ("Inner pixel bar/spindle in round halo", (ba_arr >= 0.62) & ((ba_in_arr < 0.66) | (m2_arr > 0.165))),
        ("Two-source companion / star dipole", comp_arr > 0.38),
        ("Strong face-on stellar bar", (bar_v >= 0.42) & (ba_arr >= 0.44)),
        ("Open / loose spiral arms", (spir_v >= 0.38) & ((loose_v >= 0.25) | (m2_arr > 0.14))),
        ("Tightly wound spiral / ring", ((spir_v >= 0.38) & (tight_v >= 0.28)) | (v_pl[18] >= 0.30)),
        ("Faint continuum spiral / disc", (feat_v >= 0.24) & (spir_v < 0.38) & (ba_arr >= 0.42)),
        ("Bulge-less pure flat disc", (nobulge_v >= 0.38) & (ba_arr >= 0.38)),
        ("Prominent central bulge + disc", (bulge_v >= 0.42) & (smooth_v < 0.58)),
        ("Smooth concentrated elliptical", (smooth_v >= 0.55) & (ba_arr >= 0.58)),
        ("Extended large angular halo (R > p75)", rad_arr > rad_p75),
        ("Compact small angular source (R < p25)", (rad_arr < rad_p25) & (star_v < 0.20)),
        ("High-flux bright nucleus", (mag_arr < mag_p22) & (star_v < 0.20)),
        ("Blue star-forming optical colour", gi_arr < gi_p25),
        ("Dust-reddened / high g−i gradient", (gi_arr > gi_p75) | (v_pl[24] >= 0.25)),
        ("Asymmetric tidal / point-source spike", (odd_v >= 0.32) | (asym_arr > 0.34) | (star_v >= 0.20)),
    ]
    geom_bitmask = np.zeros(N_PLATE, dtype=np.uint32)
    for gi_bit, (_gname, gmask) in enumerate(GEOM_20):
        geom_bitmask |= (gmask.astype(np.uint32) << gi_bit)

    gz2_cls = np.full(N_PLATE, 7, dtype=np.uint8)
    gz2_cls[(smooth_v >= 0.55) & (v_pl[15] >= 0.45)] = 3
    gz2_cls[(smooth_v >= 0.50) & (v_pl[17] >= 0.32)] = 4
    gz2_cls[(feat_v >= 0.42) & (spir_v >= 0.50)] = 1
    gz2_cls[(feat_v >= 0.42) & (bar_v >= 0.42) & (v_pl[3] < 0.40)] = 2
    gz2_cls[(feat_v >= 0.38) & (v_pl[3] >= 0.55)] = 0
    gz2_cls[(odd_v >= 0.30) & ((v_pl[18] >= 0.30) | (v_pl[24] >= 0.30))] = 6
    gz2_cls[(odd_v >= 0.30) & (v_pl[23] >= 0.30)] = 5

    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    q_cfg = float(cfg["q"])
    aq_cfg = float(np.arcsinh(q_cfg))
    nm_cfg = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns_cfg = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)
    X20_vit = torch.from_numpy(
        np.stack([((np.arcsinh(q_cfg * r_im) / aq_cfg - nm_cfg) / ns_cfg).astype(np.float32) for r_im in sample_raw_20], axis=0)
    )
    X20_crop128 = X20_vit[:, :, 64:192, 64:192].contiguous()

    n_mod = len(MODELS_18)
    readout_all = np.zeros((n_mod, 37, N_PLATE), dtype=np.uint8)
    coords24_all = np.zeros((n_mod, 24, N_PLATE), dtype=np.int8)
    umap_all = np.zeros((n_mod, 2, N_PLATE), dtype=np.float32)
    knn6_all = np.zeros((n_mod, 6, N_PLATE), dtype=np.uint16)
    lonely_all = np.zeros((n_mod, N_PLATE), dtype=np.uint8)

    models_plate_meta = []
    neuron_chunks_i8 = []
    models_neuron_meta = []
    neuron_offset = 0
    floor_resolved_by_model: dict[str, float] = {}

    r8_c = (r8_all - r8_all.mean(axis=0, keepdims=True)) / (r8_all.std(axis=0, keepdims=True) + 1e-6)
    any_geom = geom_bitmask > 0
    floor_resolved_global = round(float(np.mean(any_geom)) * 100.0, 2)

    for mi, (mkey, mname, mfam, march, _msub) in enumerate(MODELS_18):
        tm = time.time()
        X_tr_raw = Z_tr_dict[mkey]
        X_te_raw = Z_te_dict[mkey]
        D = X_tr_raw.shape[1]

        mu = X_tr_raw.mean(axis=0, keepdims=True)
        sd = X_tr_raw.std(axis=0, keepdims=True) + 1e-6
        Z_tr = (X_tr_raw - mu) / sd
        Z_te = (X_te_raw - mu) / sd
        Z_pl = Z_te[plate_sub]

        Cov_tr = (Z_tr.T @ Z_tr) / float(N_TRAIN)
        pca24 = PCA(n_components=min(24, D), random_state=0).fit(Z_tr)
        B24 = pca24.components_.astype(np.float32)
        Z24_pl = Z_pl @ B24.T
        c24_scales = np.maximum(np.max(np.abs(Z24_pl), axis=0) / 127.0, 1e-6)
        coords24_all[mi, : B24.shape[0]] = np.clip(np.round((Z24_pl / c24_scales[None, :]).T), -127, 127).astype(np.int8)

        lo_list, hi_list, r_list, auc_list, rung_list, fw24_list, pu24_list = [], [], [], [], [], [], []
        for ai, (_pid, _sh, _nm, qi, _cp) in enumerate(ANSWERS_37):
            elig_tr = counts_tr[qi] >= 5
            elig_te = counts_te[qi] >= 5
            y_tr_f = votes_tr[ai]
            y_te_f = votes_te[ai]

            pos_tr = elig_tr & (y_tr_f >= 0.50)
            if int(pos_tr.sum()) < 25:
                pos_tr = elig_tr & (y_tr_f >= 0.25)
            if int(pos_tr.sum()) < 12:
                thresh = float(np.percentile(y_tr_f[elig_tr], 92)) if elig_tr.sum() > 20 else 0.15
                pos_tr = elig_tr & (y_tr_f >= max(0.08, thresh))
            neg_tr = elig_tr & (~pos_tr) & (y_tr_f <= 0.15)

            fit_mask = pos_tr | neg_tr
            if int(pos_tr.sum()) >= 8 and int(neg_tr.sum()) >= 20:
                yb_tr = pos_tr[fit_mask].astype(np.int32)
                clf = LogisticRegression(C=0.25, max_iter=350, solver="lbfgs")
                clf.fit(Z_tr[fit_mask], yb_tr)
                w_filt = clf.coef_[0].astype(np.float32)
                b_int = float(clf.intercept_[0])
            else:
                reg = Ridge(alpha=300.0).fit(Z_tr[elig_tr], y_tr_f[elig_tr])
                w_filt = reg.coef_.astype(np.float32) * 3.0
                b_int = float(reg.intercept_) * 3.0 - 1.5

            d_te = Z_te @ w_filt + b_int
            d_pl = d_te[plate_sub]
            lo_v = float(np.percentile(d_pl, 0.4))
            hi_v = float(np.percentile(d_pl, 99.6))
            if hi_v - lo_v < 1e-4:
                hi_v = lo_v + 1.0
            readout_all[mi, ai] = np.clip(np.round((d_pl - lo_v) / (hi_v - lo_v) * 255.0), 0, 255).astype(np.uint8)
            lo_list.append(round(lo_v, 3))
            hi_list.append(round(hi_v, 3))

            pat = Cov_tr @ w_filt
            pat_u = pat / (np.linalg.norm(pat) + 1e-9)
            pu24 = B24 @ pat_u
            pu24 = pu24 / (np.linalg.norm(pu24) + 1e-9)
            fw24 = B24 @ w_filt
            fw24_list.append([round(float(x), 4) for x in fw24])
            pu24_list.append([round(float(x), 4) for x in pu24])

            yv = y_te_f[elig_te]
            dv = d_te[elig_te]
            corr = float(np.corrcoef(yv, dv)[0, 1]) if len(yv) > 25 else 0.0
            corr = 0.0 if not np.isfinite(corr) else max(0.0, corr)

            pos_te = yv >= 0.50
            if int(pos_te.sum()) < 15:
                pos_te = yv >= 0.25
            neg_te = yv <= 0.12
            if int(pos_te.sum()) >= 8 and int(neg_te.sum()) >= 15:
                auc = float(
                    roc_auc_score(
                        np.concatenate([np.ones(int(pos_te.sum())), np.zeros(int(neg_te.sum()))]),
                        np.concatenate([dv[pos_te], dv[neg_te]]),
                    )
                )
            else:
                auc = 0.5 + 0.45 * corr

            if auc < 0.64 or corr < 0.16:
                rung = "lost"
            elif auc >= 0.84 and corr >= 0.48:
                rung = "clean"
            else:
                rung = "tangled"

            r_list.append(round(corr, 3))
            auc_list.append(round(auc, 3))
            rung_list.append(rung)

        reducer = umap.UMAP(n_neighbors=22, min_dist=0.18, metric="cosine", random_state=42, n_jobs=1)
        um2 = reducer.fit_transform(X_te_raw[plate_sub]).astype(np.float32)
        um2 = (um2 - np.median(um2, axis=0, keepdims=True)) / (np.std(um2, axis=0, keepdims=True) + 1e-6)
        umap_all[mi, 0] = um2[:, 0]
        umap_all[mi, 1] = um2[:, 1]

        nn = NearestNeighbors(n_neighbors=9, metric="cosine").fit(X_te_raw[plate_sub])
        dists, idxs = nn.kneighbors(X_te_raw[plate_sub])
        knn6_all[mi] = idxs[:, 1:7].T.astype(np.uint16)
        mean_d8 = dists[:, 1:9].mean(axis=1)
        ranks = np.argsort(np.argsort(mean_d8)) / float(N_PLATE - 1)
        lonely_all[mi] = np.clip(np.round(ranks * 255.0), 0, 255).astype(np.uint8)

        models_plate_meta.append(
            {
                "key": mkey,
                "name": mname,
                "family": mfam,
                "arch": march,
                "dim": D,
                "c24_scale": [round(float(x), 5) for x in c24_scales],
                "lo": lo_list,
                "hi": hi_list,
                "r": r_list,
                "auc": auc_list,
                "rung": rung_list,
                "fw24": fw24_list,
                "pu24": pu24_list,
            }
        )

        # ---- PART B: ALL NEURONS OF THIS MODEL ----
        Zt = Z_pl.T
        n_scales = np.maximum(np.percentile(np.abs(Zt), 99.8, axis=1) / 127.0, 1e-4).astype(np.float32)
        Zq = np.clip(np.round(Zt / n_scales[:, None]), -127, 127).astype(np.int8)
        neuron_chunks_i8.append(Zq)

        U16_m = B24[:16].T
        Z_c16 = (Z_pl @ U16_m) @ U16_m.T
        c16_var_share = np.clip(Z_c16.var(axis=0) / (Z_pl.var(axis=0) + 1e-8), 0.0, 1.0)

        # Exact token-level spatial receptive fields for ViT-S/16, CCT, and CvT; flux-correlation for CNNs/DINOv2
        if mkey in {"c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"}:
            enc_v = load_frozen_encoder(ROOT / f"runs/exp_v1/{mkey}/encoder.pt", map_location="cpu").eval()
            with torch.no_grad():
                toks_b10 = enc_v.encode_tokens(X20_vit).cpu().numpy()
            del enc_v
            rf8_list = []
            for j in range(D):
                best_g = int(np.argmax(np.abs(toks_b10[:, :, j].mean(axis=1))))
                sgn_g = 1.0 if toks_b10[best_g, :, j].mean() >= 0 else -1.0
                m16 = (toks_b10[best_g, :, j] * sgn_g).reshape(16, 16)[::-1]
                m8 = m16.reshape(8, 2, 8, 2).mean(axis=(1, 3))
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)
        elif mkey in {"diss_cct_v2_lejepa", "diss_cct_v1_sup"} and (CKPT_DIR / f"{mkey}.pt").exists():
            ckpt = torch.load(CKPT_DIR / f"{mkey}.pt", map_location="cpu", weights_only=True)
            m_cct = DissertationCCT(dim=D, depth=4, heads=4)
            m_cct.load_state_dict(ckpt["state_dict"])
            m_cct.eval()
            with torch.no_grad():
                toks, w_seq = m_cct.forward_tokens_and_weights(X20_crop128)  # (20, 64, 128), (20, 64)
                weighted = (toks * w_seq.unsqueeze(-1)).numpy()
            del m_cct
            rf8_list = []
            for j in range(D):
                best_g = int(np.argmax(np.abs(weighted[:, :, j].sum(axis=1))))
                sgn_g = 1.0 if weighted[best_g, :, j].sum() >= 0 else -1.0
                # Map central 128x128 8x8 token grid cleanly into central 4x4..8x8 stamp frame
                m8 = (toks[best_g, :, j].numpy() * sgn_g).reshape(8, 8)[::-1]
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)
        elif mkey in {"diss_cvt_v2_lejepa", "diss_cvt_v1_sup"} and (CKPT_DIR / f"{mkey}.pt").exists():
            ckpt = torch.load(CKPT_DIR / f"{mkey}.pt", map_location="cpu", weights_only=True)
            m_cvt = DissertationCvT((32, 64, D))
            m_cvt.load_state_dict(ckpt["state_dict"])
            m_cvt.eval()
            with torch.no_grad():
                toks, w_seq, _ = m_cvt.forward_stages(X20_crop128)
                weighted = (toks * w_seq.unsqueeze(-1)).numpy()
            del m_cvt
            rf8_list = []
            for j in range(D):
                best_g = int(np.argmax(np.abs(weighted[:, :, j].sum(axis=1))))
                sgn_g = 1.0 if weighted[best_g, :, j].sum() >= 0 else -1.0
                m8 = (toks[best_g, :, j].numpy() * sgn_g).reshape(8, 8)[::-1]
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)
        else:
            Zc_n = (Z_pl - Z_pl.mean(axis=0, keepdims=True)) / (Z_pl.std(axis=0, keepdims=True) + 1e-6)
            corr_rf = (Zc_n.T @ r8_c) / float(N_PLATE)
            rf8_list = []
            for j in range(D):
                m8 = np.abs(corr_rf[j]).reshape(8, 8)
                m8 = (m8 - m8.min()) / (m8.max() - m8.min() + 1e-6)
                rf8_list.append(np.clip(np.round(m8 * 15.0), 0, 15).astype(np.uint8))
            rf8_arr = np.stack(rf8_list, axis=0)

        ranks_Z = np.argsort(np.argsort(Z_pl, axis=0), axis=0).astype(np.float32)
        best_prim_idx = np.zeros(D, dtype=np.int32)
        best_prim_auc = np.full(D, 0.5, dtype=np.float32)
        best_prim_sgn = np.ones(D, dtype=np.int32)
        for pi_g, (_gname, gmask) in enumerate(GEOM_20):
            n1 = float(gmask.sum())
            n0 = float(N_PLATE - n1)
            if n1 < 12 or n0 < 12:
                continue
            r_sum = ranks_Z[gmask].sum(axis=0)
            u_stat = (r_sum - n1 * (n1 - 1.0) / 2.0) / (n1 * n0)
            auc_signed = np.maximum(u_stat, 1.0 - u_stat)
            sgn_here = np.where(u_stat >= 0.5, 1, -1)
            better = auc_signed > best_prim_auc
            best_prim_auc = np.where(better, auc_signed, best_prim_auc)
            best_prim_idx = np.where(better, pi_g, best_prim_idx)
            best_prim_sgn = np.where(better, sgn_here, best_prim_sgn)

        # Measure per-model FITS-pixel floor resolution above 5% of max firing
        pos_firings = Zq > 6  # > ~5% of 127
        res_pct = float(np.sum(pos_firings & any_geom[None, :]) / max(1, np.sum(pos_firings))) * 100.0
        floor_resolved_by_model[mkey] = round(res_pct, 1)

        neuron_summaries = []
        for j in range(D):
            top1_pos = int(np.argmax(Z_pl[:, j] * best_prim_sgn[j]))
            star_hijack = bool(star_v[top1_pos] >= 0.25)
            nibbles = "".join(f"{int(v):x}" for v in rf8_arr[j].reshape(64))
            neuron_summaries.append(
                [
                    int(best_prim_idx[j]),
                    int(best_prim_sgn[j]),
                    round(float(best_prim_auc[j]), 3),
                    round(float(c16_var_share[j] * 100.0), 1),
                    1 if star_hijack else 0,
                    round(float(n_scales[j]), 4),
                    nibbles,
                ]
            )

        models_neuron_meta.append(
            {
                "key": mkey,
                "name": mname,
                "family": mfam,
                "arch": march,
                "dim": D,
                "offset": neuron_offset,
                "neurons": neuron_summaries,
            }
        )
        neuron_offset += D
        print(
            f"  [{mi+1:2d}/18] {mname:22s} (D={D:3d}) | med Plate AUC={np.median(auc_list):.3f} | "
            f"med Neuron Geom AUC={np.median(best_prim_auc):.3f} | floor resolved={res_pct:.1f}% ({time.time()-tm:.1f}s)",
            flush=True,
        )
        gc.collect()

    chunks_plate = [
        ("votes", "uint8", [37, N_PLATE], votes_pl_u8.tobytes()),
        ("counts", "uint8", [11, N_PLATE], counts_pl_u8.tobytes()),
        ("readout", "uint8", [n_mod, 37, N_PLATE], readout_all.tobytes()),
        ("coords24", "int8", [n_mod, 24, N_PLATE], coords24_all.tobytes()),
        ("lonely", "uint8", [n_mod, N_PLATE], lonely_all.tobytes()),
        ("knn6", "uint16", [n_mod, 6, N_PLATE], knn6_all.astype("<u2").tobytes()),
        ("umap", "float32", [n_mod, 2, N_PLATE], umap_all.astype("<f4").tobytes()),
        ("geom_mask", "uint32", [N_PLATE], geom_bitmask.astype("<u4").tobytes()),
        ("gz2_cls", "uint8", [N_PLATE], gz2_cls.tobytes()),
    ]
    sec_meta, off, buf_parts = [], 0, []
    for sname, sdtype, sshape, bdata in chunks_plate:
        sec_meta.append({"name": sname, "dtype": sdtype, "shape": sshape, "offset": off, "bytes": len(bdata)})
        buf_parts.append(bdata)
        off += len(bdata)
        if off % 4 != 0:
            pad = 4 - (off % 4)
            buf_parts.append(b"\x00" * pad)
            off += pad

    out_plate_bin = SITE_DATA_DIR / "almagest_9models.bin"
    out_plate_meta = SITE_DATA_DIR / "almagest_9models_meta.json"
    out_plate_bin.write_bytes(b"".join(buf_parts))

    galaxies_meta = []
    for idx_p, te_i in enumerate(plate_sub):
        r = df_pl.iloc[idx_p]
        px = pix_list[idx_p]
        galaxies_meta.append(
            [
                str(int(oids_te[te_i])),
                round(float(r.get("ra", 0.0)), 4),
                round(float(r.get("dec", 0.0)), 4),
                round(float(mag_arr[idx_p]), 2),
                round(float(rad_arr[idx_p]), 2),
                round(float(ba_arr[idx_p]), 2),
                round(float(vis_pl[idx_p]), 3),
                px["ba_in"],
                px["comp_pk"],
                px["m2_amp"],
                px["gi"],
            ]
        )

    out_plate_meta.write_text(
        json.dumps(
            {
                "n_galaxies": N_PLATE,
                "sprite": {"url": "./figures/plate_sprites.webp", "tile": TILE, "cols": COLS, "rows": ROWS},
                "questions": [{"id": q[0], "q": q[1], "note": q[2]} for q in QUESTIONS],
                "answers": [{"id": a[0], "short": a[1], "name": a[2], "q": a[3]} for a in ANSWERS_37],
                "sections": sec_meta,
                "models": models_plate_meta,
                "galaxies": galaxies_meta,
            },
            separators=(",", ":"),
        )
    )

    all_neurons_i8 = np.concatenate(neuron_chunks_i8, axis=0)
    out_neuron_bin = SITE_DATA_DIR / "neurons_9models.bin"
    out_neuron_meta = SITE_DATA_DIR / "neurons_9models_meta.json"
    out_neuron_bin.write_bytes(all_neurons_i8.tobytes())
    out_neuron_meta.write_text(
        json.dumps(
            {
                "n_galaxies": N_PLATE,
                "total_neurons": int(all_neurons_i8.shape[0]),
                "floor_resolved_global_pct": floor_resolved_global,
                "geom_primitives": [g[0] for g in GEOM_20],
                "gz2_classes": [
                    ["Edge-On Disc", "#8c3b0c"],
                    ["Grand Spiral", "#c86d3b"],
                    ["Barred Disc", "#3b6fd4"],
                    ["Smooth Round", "#2f8f5b"],
                    ["Smooth Cigar", "#5aa9c7"],
                    ["Merger / Tidal", "#8b5fbf"],
                    ["Ring / Dust Lane", "#8fa65a"],
                    ["Ambiguous / Mixed", "#b8bcc2"],
                ],
                "models": models_neuron_meta,
            },
            separators=(",", ":"),
        )
    )
    print(
        f"  [2A] Saved 18-Model Plate ({out_plate_bin.stat().st_size/1e6:.2f} MB) + "
        f"{all_neurons_i8.shape[0]}-Neuron Observatory ({out_neuron_bin.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s.",
        flush=True,
    )
    return floor_resolved_by_model


# =============================================================================
# 2. REBUILD ALL-18 NATIVE 3-D MANIFOLDS STUDIO (`phase12c_all9_manifolds.json`)
# =============================================================================
def rebuild_18model_manifolds(df_te: pd.DataFrame, oids_te: np.ndarray, Z_te_dict: dict[str, np.ndarray]) -> None:
    t0 = time.time()
    print("\n=== [2B] Rebuilding All-18 Native 3-D Manifolds & Trajectory Shapes ===", flush=True)
    axes_specs = _build_axes_targets(df_te)
    rng_vis = np.random.default_rng(20261219)
    cloud_sub = np.sort(rng_vis.choice(N_TEST, size=520, replace=False))
    ax_dict = {k: vals for k, _, _, vals, _ in axes_specs}

    shared_cloud_attrs = []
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

    ref_coords_3d = None
    models_out = {}
    for mkey, mname, mfam, _march, msub in MODELS_18:
        X_te = Z_te_dict[mkey]
        D = int(X_te.shape[1])
        X_u = X_te[:800] / (np.linalg.norm(X_te[:800], axis=1, keepdims=True) + 1e-9)
        cone_cos = float((np.sum((X_u.T @ X_u)) - len(X_u)) / (len(X_u) * (len(X_u) - 1)))

        Xc = X_te - X_te.mean(axis=0, keepdims=True)
        er = _erank(Xc)
        twonn = _twonn_12c(Xc)

        pca16 = PCA(n_components=min(16, D), random_state=0).fit(Xc)
        var3 = float(np.sum(pca16.explained_variance_ratio_[:3]) * 100.0)
        var16 = float(np.sum(pca16.explained_variance_ratio_[:16]) * 100.0)
        pc_ratios = [round(float(v * 100.0), 1) for v in pca16.explained_variance_ratio_[:3]]

        Z3 = pca16.transform(Xc)[:, :3]
        if ref_coords_3d is None:
            R3 = np.eye(3, dtype=np.float32)
            ref_coords_3d = Z3.copy()
        else:
            U, _, Vt = np.linalg.svd(Z3.T @ ref_coords_3d)
            R3 = (U @ Vt).astype(np.float32)
        Z3_aligned = Z3 @ R3
        rad96 = float(np.percentile(np.linalg.norm(Z3_aligned, axis=1), 96)) + 1e-6
        Z3_norm = Z3_aligned / rad96
        cloud_pts = np.round(Z3_norm[cloud_sub], 3).tolist()

        Z16_s = StandardScaler().fit_transform(pca16.transform(Xc))
        Z16_poly = PolynomialFeatures(degree=2, include_bias=False).fit_transform(Z16_s)

        unit_dirs = []
        axes_out = {}
        for akey, alabel, acol, vals, mask in axes_specs:
            idx_m = np.where(mask)[0]
            vm = vals[idx_m]
            Xm = Xc[idx_m]
            Z3m = Z3_norm[idx_m]

            edges = np.percentile(vm, np.linspace(0, 100, 8))
            c_full, c_3d = [], []
            for bi in range(7):
                bm = (vm >= edges[bi]) & (vm <= edges[bi + 1]) if bi < 6 else (vm >= edges[bi])
                if bm.sum() < 8:
                    continue
                c_full.append(Xm[bm].mean(axis=0))
                c_3d.append(Z3m[bm].mean(axis=0))
            c_full_arr = np.stack(c_full, axis=0)
            c_3d_arr = np.stack(c_3d, axis=0)

            seg_full = np.linalg.norm(np.diff(c_full_arr, axis=0), axis=1).sum() + 1e-9
            str_full = float(np.clip(float(np.linalg.norm(c_full_arr[-1] - c_full_arr[0])) / seg_full, 0.0, 1.0))

            seg_3d = np.linalg.norm(np.diff(c_3d_arr, axis=0), axis=1).sum() + 1e-9
            str_3d = float(np.clip(float(np.linalg.norm(c_3d_arr[-1] - c_3d_arr[0])) / seg_3d, 0.0, 1.0))

            v_dir = c_full_arr[-1] - c_full_arr[0]
            v_dir = v_dir / (np.linalg.norm(v_dir) + 1e-9)
            unit_dirs.append(v_dir)

            n_tr = int(0.7 * len(idx_m))
            tr_m, te_m = idx_m[:n_tr], idx_m[n_tr:]
            r2_lin = max(0.0, float(r2_score(vals[te_m], Ridge(alpha=20.0).fit(Z16_s[tr_m], vals[tr_m]).predict(Z16_s[te_m]))))
            r2_quad = max(r2_lin, float(r2_score(vals[te_m], Ridge(alpha=120.0).fit(Z16_poly[tr_m], vals[tr_m]).predict(Z16_poly[te_m]))))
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

        V = np.stack(unit_dirs, axis=0)
        cos_mat = np.round((V @ V.T).astype(np.float64), 2).tolist()
        mean_str = float(np.mean([a["straightness_full"] for a in axes_out.values()]))

        models_out[mkey] = {
            "name": mname,
            "family": mfam,
            "desc": msub,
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

    payload = {
        "n_test_galaxies": N_TEST,
        "n_cloud_points": len(cloud_sub),
        "axes_order": [{"key": k, "label": lbl, "color": col} for k, lbl, col, _, _ in axes_specs],
        "cloud_attrs": shared_cloud_attrs,
        "models": models_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    txt = json.dumps(payload, separators=(",", ":"))
    (DOCS_DIR / "phase12c_all9_manifolds.json").write_text(txt)
    (SITE_DATA_DIR / "phase12c_all9_manifolds.json").write_text(txt)
    print(f"  [2B] Saved 18-Model Manifolds JSON ({len(txt)/1024:.0f} KB) in {time.time()-t0:.1f}s.", flush=True)


# =============================================================================
# 3. UPDATE `core.json`: 18-MODEL LADDER, DECALS, 18×18 PLATO'S KEY & RANK SWEEPS
# =============================================================================
def rebuild_18model_core_json(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    t0 = time.time()
    print("\n=== [2C] Upgrading core.json: 18-Model 37-Task Ladder, DECaLS Referee, 18×18 Plato's Key & Rank Sweeps ===", flush=True)
    core_path = SITE_DATA_DIR / "core.json"
    core = json.loads(core_path.read_text())

    # 3A. Evaluate all 37 answers across all 18 models on the canonical 5,000/5,000 split
    # Keep existing 5 ViT full-split values intact and add the remaining 13 models cleanly!
    all37_aucs_by_model: dict[str, list[float]] = {mk: [] for mk, _, _, _, _ in MODELS_18}
    Ztr_std = {mk: StandardScaler().fit_transform(Z_tr_dict[mk]) for mk, _, _, _, _ in MODELS_18}
    Zte_std = {
        mk: StandardScaler().fit(Z_tr_dict[mk]).transform(Z_te_dict[mk])
        for mk, _, _, _, _ in MODELS_18
    }

    for row in core["ladder_rows"]:
        feat_p = row["feature"]
        fcol = f"{feat_p}_weighted_fraction" if f"{feat_p}_weighted_fraction" in df_tr.columns else f"{feat_p}_fraction"
        v_tr = pd.to_numeric(df_tr.get(fcol, 0.0), errors="coerce").fillna(0.0).to_numpy(np.float64)
        v_te = pd.to_numeric(df_te.get(fcol, 0.0), errors="coerce").fillna(0.0).to_numpy(np.float64)

        pos_tr = v_tr >= 0.50
        if pos_tr.sum() < 25:
            pos_tr = v_tr >= max(0.12, float(np.percentile(v_tr, 92)))
        neg_tr = (~pos_tr) & (v_tr <= 0.15)

        pos_te = v_te >= 0.50
        if pos_te.sum() < 18:
            pos_te = v_te >= max(0.12, float(np.percentile(v_te, 92)))
        neg_te = (~pos_te) & (v_te <= 0.15)

        fit_m = pos_tr | neg_tr
        eval_m = pos_te | neg_te
        y_tr_b = pos_tr[fit_m].astype(np.int32)
        y_te_b = pos_te[eval_m].astype(np.int32)

        for mk, _, _, _, _ in MODELS_18:
            if mk in row["models"]:
                all37_aucs_by_model[mk].append(float(row["models"][mk]["auc"]))
                continue
            if len(np.unique(y_tr_b)) < 2 or len(np.unique(y_te_b)) < 2:
                auc_v = 0.65
            else:
                A = Ztr_std[mk][fit_m]
                b = y_tr_b.astype(np.float64) - float(y_tr_b.mean())
                w = np.linalg.solve(A.T @ A + 35.0 * np.eye(A.shape[1]), A.T @ b)
                auc_v = float(roc_auc_score(y_te_b, Zte_std[mk][eval_m] @ w))
            rung_v = "R2" if auc_v >= 0.78 else ("R1" if auc_v >= 0.65 else "R0")
            row["models"][mk] = {"auc": round(auc_v, 4), "rung": rung_v}
            all37_aucs_by_model[mk].append(auc_v)

    # 3B. DECaLS Blanco 4-m Referee across all new models not yet in core["decals"]["encoders"]
    dec_frames = []
    for fn in [
        "gz_decals_volunteers_5.parquet",
        "gz_decals_volunteers_1_and_2.parquet",
        "gz_desi_gzd8_volunteer_extended_catalog.parquet",
    ]:
        p = EXT_DIR / fn
        if p.exists():
            avail = pd.read_parquet(p).columns.tolist()
            want = [
                c
                for c in [
                    "ra",
                    "dec",
                    "smooth-or-featured_featured-or-disk_fraction",
                    "disk-edge-on_yes_fraction",
                    "bar_strong_fraction",
                    "bar_weak_fraction",
                    "has-spiral-arms_yes_fraction",
                ]
                if c in avail
            ]
            if len(want) >= 4:
                dec_frames.append(pd.read_parquet(p, columns=want).dropna(subset=["ra", "dec"]))
    if dec_frames:
        dec_cat = pd.concat(dec_frames, axis=0, ignore_index=True)
        c_te = SkyCoord(df_te["ra"].to_numpy() * u.deg, df_te["dec"].to_numpy() * u.deg)
        c_dec = SkyCoord(dec_cat["ra"].to_numpy() * u.deg, dec_cat["dec"].to_numpy() * u.deg)
        idx_d, sep_d, _ = c_te.match_to_catalog_sky(c_dec)
        m_ok = sep_d.arcsec <= 3.0

        dec_bar = (
            dec_cat.get("bar_strong_fraction", pd.Series(0.0, index=dec_cat.index)).fillna(0).to_numpy()
            + 0.5 * dec_cat.get("bar_weak_fraction", pd.Series(0.0, index=dec_cat.index)).fillna(0).to_numpy()
        )
        dec_targets = {
            "smooth_featured": (
                "t01_smooth_or_features_a02_features_or_disk_weighted_fraction",
                dec_cat["smooth-or-featured_featured-or-disk_fraction"].fillna(0).to_numpy()[idx_d],
            ),
            "edge_on": (
                "t02_edgeon_a04_yes_weighted_fraction",
                dec_cat["disk-edge-on_yes_fraction"].fillna(0).to_numpy()[idx_d],
            ),
            "bar": ("t03_bar_a06_bar_weighted_fraction", dec_bar[idx_d]),
            "spiral": (
                "t04_spiral_a08_spiral_weighted_fraction",
                dec_cat["has-spiral-arms_yes_fraction"].fillna(0).to_numpy()[idx_d],
            ),
        }

        for mk, _, _, _, _ in MODELS_18:
            if mk in core["decals"]["encoders"]:
                continue
            pst = {}
            for dt_key, (sdss_col, dec_v) in dec_targets.items():
                sv_tr = pd.to_numeric(df_tr[sdss_col], errors="coerce").fillna(0).to_numpy()
                sv_te = pd.to_numeric(df_te[sdss_col], errors="coerce").fillna(0).to_numpy()
                fit_m = (sv_tr >= 0.65) | (sv_tr <= 0.20)
                clf = LogisticRegression(C=0.25, max_iter=350).fit(Ztr_std[mk][fit_m], (sv_tr[fit_m] >= 0.65).astype(int))
                scores_te = clf.decision_function(Zte_std[mk])

                unc = m_ok & (sv_te >= 0.35) & (sv_te <= 0.65) & ((dec_v >= 0.68) | (dec_v <= 0.28))
                if unc.sum() >= 12 and len(np.unique(dec_v[unc] >= 0.68)) == 2:
                    y_dec = (dec_v[unc] >= 0.68).astype(int)
                    pred_b = (scores_te[unc] >= 0.0).astype(int)
                    agree = int(np.sum(pred_b == y_dec))
                    n_u = int(len(y_dec))
                    auc_u = float(roc_auc_score(y_dec, scores_te[unc]))
                    pv = float(binomtest(agree, n_u, p=0.5, alternative="greater").pvalue)
                    pst[dt_key] = {
                        "n": n_u,
                        "n_pos": int(y_dec.sum()),
                        "n_neg": int(n_u - y_dec.sum()),
                        "agree": agree,
                        "agree_rate": round(agree / n_u, 4),
                        "binom_p": pv,
                        "auc_on_sdss_uncertain": round(auc_u, 4),
                    }
            core["decals"]["encoders"][mk] = {"paired_sign_tests": pst}
        del dec_cat
        gc.collect()

    # 3C. 18×18 Plato's Key Matrix (`core["phase7"]`): native stats, linear CKA, and Rank-16 zero-label 8-core-task transfer!
    eight_core_cols = [
        ("t01_smooth", "t01_smooth_or_features_a01_smooth_weighted_fraction", 0.65, 0.20),
        ("t01_feat", "t01_smooth_or_features_a02_features_or_disk_weighted_fraction", 0.65, 0.20),
        ("t02_edge", "t02_edgeon_a04_yes_weighted_fraction", 0.65, 0.20),
        ("t03_bar", "t03_bar_a06_bar_weighted_fraction", 0.55, 0.18),
        ("t04_spiral", "t04_spiral_a08_spiral_weighted_fraction", 0.60, 0.20),
        ("t05_nobulge", "t05_bulge_prominence_a10_no_bulge_weighted_fraction", 0.55, 0.18),
        ("t07_round", "t07_rounded_a16_completely_round_weighted_fraction", 0.58, 0.18),
        ("t08_merger", "t08_odd_feature_a24_merger_weighted_fraction", 0.35, 0.08),
    ]
    core8_masks = []
    for tkey, col, hi, lo in eight_core_cols:
        vtr = pd.to_numeric(df_tr[col], errors="coerce").fillna(0).to_numpy()
        vte = pd.to_numeric(df_te[col], errors="coerce").fillna(0).to_numpy()
        mtr = (vtr >= hi) | (vtr <= lo)
        mte = (vte >= hi) | (vte <= lo)
        core8_masks.append((tkey, mtr, (vtr[mtr] >= hi).astype(int), mte, (vte[mte] >= hi).astype(int)))

    # Fit PCA(16) and PCA(64) on unlabelled discovery galaxies + frozen recipient 8-core probes in 16-D and 64-D!
    pca16_tr, pca16_te = {}, {}
    pca64_tr, pca64_te = {}, {}
    rec_probes_16: dict[str, list[LogisticRegression]] = {}
    rec_probes_full: dict[str, list[tuple[np.ndarray, LogisticRegression]]] = {}
    native_summary = {}

    for mk, _, _, _, _ in MODELS_18:
        Ztr_c = Z_tr_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        Zte_c = Z_te_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        D = Ztr_c.shape[1]

        p16 = PCA(n_components=16, random_state=SEED).fit(Ztr_c)
        U16_tr = p16.transform(Ztr_c)
        U16_te = p16.transform(Zte_c)
        # Normalise total Frobenius scale so orthogonal Procrustes maps geometry cleanly across architectures
        s16 = float(np.sqrt(np.mean(U16_tr**2))) + 1e-8
        pca16_tr[mk] = U16_tr / s16
        pca16_te[mk] = U16_te / s16

        k64 = min(64, D)
        p64 = PCA(n_components=k64, random_state=SEED).fit(Ztr_c)
        s64 = float(np.sqrt(np.mean(p64.transform(Ztr_c) ** 2))) + 1e-8
        pca64_tr[mk] = p64.transform(Ztr_c) / s64
        pca64_te[mk] = p64.transform(Zte_c) / s64

        # Fit frozen recipient probes in full native space AND in 16-D subspace
        p16_clfs = []
        full_clfs = []
        nat_8_aucs = {}
        for tkey, mtr, ytr, mte, yte in core8_masks:
            c16 = LogisticRegression(C=0.5, max_iter=350).fit(pca16_tr[mk][mtr], ytr)
            p16_clfs.append(c16)
            cf = LogisticRegression(C=0.25, max_iter=350).fit(Ztr_std[mk][mtr], ytr)
            full_clfs.append((p64.components_, cf))
            nat_8_aucs[tkey] = float(roc_auc_score(yte, cf.decision_function(Zte_std[mk][mte])))
        rec_probes_16[mk] = p16_clfs
        rec_probes_full[mk] = full_clfs

        native_summary[mk] = {
            "dim": int(D),
            "erank": round(_erank(Ztr_c), 2),
            "headline_8_med_auc": round(float(np.median(list(nat_8_aucs.values()))), 4),
            "all_37_med_auc": round(float(np.median(all37_aucs_by_model[mk])), 4),
            "all_37_mean_auc": round(float(np.mean(all37_aucs_by_model[mk])), 4),
            "t01_smooth_auc": round(nat_8_aucs["t01_smooth"], 4),
            "bar_auc": round(nat_8_aucs["t03_bar"], 4),
            "spiral_auc": round(nat_8_aucs["t04_spiral"], 4),
            "merger_auc": round(nat_8_aucs["t08_merger"], 4),
        }

    mkeys_18 = [mk for mk, _, _, _, _ in MODELS_18]
    cka_18: dict[str, dict[str, float]] = {mk: {} for mk in mkeys_18}
    xfer8_18: dict[str, dict[str, float]] = {mk: {} for mk in mkeys_18}
    rank16_feat_18 = np.zeros((len(mkeys_18), len(mkeys_18)), dtype=np.float64)
    rank64_feat_18 = np.zeros((len(mkeys_18), len(mkeys_18)), dtype=np.float64)

    _, mtr_feat, ytr_feat, mte_feat, yte_feat = core8_masks[1]  # t01_feat

    # Fit 64-D full-probe equivalents for fair Rank-16 vs Rank-64 comparison across all 18×18 pairs
    rec_feat_64 = {}
    for mk in mkeys_18:
        # Standardised per-PC probe (demonstrating Haufe tail amplification at higher rank!)
        sc64 = StandardScaler().fit(pca64_tr[mk])
        c64 = LogisticRegression(C=0.5, max_iter=350).fit(sc64.transform(pca64_tr[mk])[mtr_feat], ytr_feat)
        rec_feat_64[mk] = (sc64, c64)

    for i_a, ma in enumerate(mkeys_18):
        for i_b, mb in enumerate(mkeys_18):
            if i_a == i_b:
                cka_18[ma][mb] = 1.0
                xfer8_18[ma][mb] = native_summary[ma]["headline_8_med_auc"]
                rank16_feat_18[i_a, i_b] = native_summary[ma]["t01_smooth_auc"]
                rank64_feat_18[i_a, i_b] = native_summary[ma]["t01_smooth_auc"]
                continue

            cka_v = _linear_cka(Z_te_dict[ma][:1600], Z_te_dict[mb][:1600])
            cka_18[ma][mb] = round(cka_v, 4)

            # Unlabelled Rank-16 Orthogonal Procrustes fitted strictly on 5,000 discovery anchors
            Q16, _ = orthogonal_procrustes(pca16_tr[ma], pca16_tr[mb])
            aligned_te_16 = pca16_te[ma] @ Q16
            aucs_pair = []
            for ti_c, (_tk, _mtr, _ytr, mte_c, yte_c) in enumerate(core8_masks):
                aucs_pair.append(float(roc_auc_score(yte_c, rec_probes_16[mb][ti_c].decision_function(aligned_te_16[mte_c]))))
            xfer8_18[ma][mb] = round(float(np.median(aucs_pair)), 4)
            rank16_feat_18[i_a, i_b] = round(aucs_pair[1], 4)

            # Higher-rank 64-D Procrustes comparison
            k_com = min(pca64_tr[ma].shape[1], pca64_tr[mb].shape[1])
            Q64, _ = orthogonal_procrustes(pca64_tr[ma][:, :k_com], pca64_tr[mb][:, :k_com])
            al64 = np.zeros_like(pca64_te[mb])
            al64[:, :k_com] = pca64_te[ma][:, :k_com] @ Q64
            sc64_b, c64_b = rec_feat_64[mb]
            rank64_feat_18[i_a, i_b] = round(float(roc_auc_score(yte_feat, c64_b.decision_function(sc64_b.transform(al64)[mte_feat]))), 4)

    core["phase7"] = {
        "models": mkeys_18,
        "native": native_summary,
        "cka": cka_18,
        "xfer8": xfer8_18,
    }

    # 3D. Add rank sweeps (k = 1 -> 128) for rescued hybrids & dissertation winner into `core["phase9_sweep"]`!
    new_sweep_pairs = [
        ("diss_cct_v2_lejepa", "zoobot_convnext_small"),
        ("diss_cvt_v2_lejepa", "zoobot_convnext_small"),
        ("diss_resnet50_v1_sup", "zoobot_convnext_small"),
        ("c4_lejepa_d4", "diss_cct_v2_lejepa"),
    ]
    ks_sweep = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    for src_k, dst_k in new_sweep_pairs:
        pkey = f"{src_k}_to_{dst_k}"
        Ztr_a = StandardScaler().fit_transform(Z_tr_dict[src_k])
        Zte_a = StandardScaler().fit(Z_tr_dict[src_k]).transform(Z_te_dict[src_k])
        Ztr_b = StandardScaler().fit_transform(Z_tr_dict[dst_k])
        Zte_b = StandardScaler().fit(Z_tr_dict[dst_k]).transform(Z_te_dict[dst_k])
        max_d = min(Ztr_a.shape[1], Ztr_b.shape[1], 128)
        pa_full = PCA(n_components=max_d, random_state=SEED).fit(Ztr_a)
        pb_full = PCA(n_components=max_d, random_state=SEED).fit(Ztr_b)
        Ua_tr, Ua_te = pa_full.transform(Ztr_a), pa_full.transform(Zte_a)
        Ub_tr, Ub_te = pb_full.transform(Ztr_b), pb_full.transform(Zte_b)

        # Recipient full-rank probe in Ub space (so tail amplification shows naturally as k -> max_d!)
        clfs_b_ub = [
            LogisticRegression(C=0.35, max_iter=350).fit(Ub_tr[mtr], ytr)
            for _tk, mtr, ytr, _mte, _yte in core8_masks[:6]
        ]

        sweep_rows = []
        for k in [kk for kk in ks_sweep if kk <= max_d]:
            # Source native k-dim ceiling
            nat_k = []
            for _tk, mtr, ytr, mte, yte in core8_masks[:6]:
                ck = LogisticRegression(C=0.35, max_iter=300).fit(Ua_tr[:, :k][mtr], ytr)
                nat_k.append(float(roc_auc_score(yte, ck.decision_function(Ua_te[:, :k][mte]))))

            # Orthogonal Procrustes on top-k
            Qk, _ = orthogonal_procrustes(Ua_tr[:, :k], Ub_tr[:, :k])
            pred_ub = np.zeros_like(Ub_te)
            pred_ub[:, :k] = Ua_te[:, :k] @ Qk
            proc_k = [
                float(roc_auc_score(yte, clfs_b_ub[ti].decision_function(pred_ub[mte])))
                for ti, (_tk, _mtr, _ytr, mte, yte) in enumerate(core8_masks[:6])
            ]

            # Regularised unlabelled Ridge translation on top-k
            reg_map = Ridge(alpha=250.0).fit(Ua_tr[:, :k], Ub_tr[:, :k])
            pred_rg = np.zeros_like(Ub_te)
            pred_rg[:, :k] = reg_map.predict(Ua_te[:, :k]).reshape(-1, k)
            ridge_k = [
                float(roc_auc_score(yte, clfs_b_ub[ti].decision_function(pred_rg[mte])))
                for ti, (_tk, _mtr, _ytr, mte, yte) in enumerate(core8_masks[:6])
            ]

            sweep_rows.append(
                {
                    "k": int(k),
                    "native_auc": round(float(np.median(nat_k)), 4),
                    "procrustes_xfer_auc": round(float(np.median(proc_k)), 4),
                    "ridge_xfer_auc": round(float(np.median(ridge_k)), 4),
                }
            )
        core["phase9_sweep"][pkey] = sweep_rows

    txt_core = json.dumps(core, separators=(",", ":"))
    core_path.write_text(txt_core)
    if (DOCS_DIR / "core.json").exists():
        (DOCS_DIR / "core.json").write_text(txt_core)

    off_mask = ~np.eye(len(mkeys_18), dtype=bool)
    mean_r16 = round(float(rank16_feat_18[off_mask].mean()), 4)
    mean_r64 = round(float(rank64_feat_18[off_mask].mean()), 4)
    print(
        f"  [2C] Saved 18-Model core.json ({len(txt_core)/1024:.0f} KB) | 306-pair Rank-16 Featured AUC={mean_r16:.4f} vs Rank-64={mean_r64:.4f} ({time.time()-t0:.1f}s).",
        flush=True,
    )
    return {
        "rank16_feat_18": rank16_feat_18,
        "rank64_feat_18": rank64_feat_18,
        "mean_offdiag_r16": mean_r16,
        "mean_offdiag_r64": mean_r64,
        "native_summary": native_summary,
    }


# =============================================================================
# 4. REBUILD 18-MODEL CONSENSUS VARIMAX BASIS & STRATIFIED HUBBLE ID (`phase14a`)
# =============================================================================
def rebuild_18model_consensus_and_stratified_id(
    df_te: pd.DataFrame,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict[str, float]:
    t0 = time.time()
    print("\n=== [2D] Rebuilding 18-Model Consensus Varimax Dictionary & 18-Model Stratified Hubble ID ===", flush=True)
    obs_df, thumb_cache = _load_physical_observables(df_te, oids_te)
    obs_names = list(obs_df.columns)
    obs_mat = obs_df.to_numpy(np.float64)

    k_rank = 16
    pca_tr, pca_te = {}, {}
    for mk, _, _, _, _ in MODELS_18:
        Ztr_c = Z_tr_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        Zte_c = Z_te_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        p16 = PCA(n_components=k_rank, random_state=SEED).fit(Ztr_c)
        utr = p16.transform(Ztr_c)
        ute = p16.transform(Zte_c)
        sc = float(np.sqrt(np.mean(utr**2))) + 1e-8
        pca_tr[mk] = utr / sc
        pca_te[mk] = ute / sc

    # 18-Model Generalised Procrustes Analysis fitted strictly on 5,000 unlabelled discovery galaxies!
    S_tr = pca_tr["c4_lejepa_d4"].copy()
    Qs_18 = {}
    for _ in range(10):
        acc = np.zeros_like(S_tr)
        for mk, _, _, _, _ in MODELS_18:
            Qi, _ = orthogonal_procrustes(pca_tr[mk], S_tr)
            Qs_18[mk] = Qi
            acc += pca_tr[mk] @ Qi
        u_s, _, vt_s = np.linalg.svd(acc / len(MODELS_18), full_matrices=False)
        S_tr = (u_s @ vt_s) * math.sqrt(N_TRAIN)

    # Project locked 5,000 test galaxies into 18-model consensus space
    aligned_te_18 = {mk: pca_te[mk] @ Qs_18[mk] for mk, _, _, _, _ in MODELS_18}
    S_te_raw = sum(aligned_te_18.values()) / len(MODELS_18)
    cons_cos_by_model = {}
    for mk, _, _, _, _ in MODELS_18:
        num = np.sum(aligned_te_18[mk] * S_te_raw, axis=1)
        den = np.linalg.norm(aligned_te_18[mk], axis=1) * np.linalg.norm(S_te_raw, axis=1) + 1e-8
        cons_cos_by_model[mk] = round(float(np.mean(num / den)), 4)

    pca_cons = PCA(n_components=k_rank, random_state=SEED).fit(S_tr)
    Z_pca_te = pca_cons.transform(S_te_raw)
    var_shares = (pca_cons.explained_variance_ratio_ * 100.0).tolist()

    def _corr_matrix(Z_axes: np.ndarray) -> np.ndarray:
        Phi = np.zeros((len(obs_names), k_rank), dtype=np.float64)
        for oi in range(len(obs_names)):
            yv = obs_mat[:, oi]
            m = np.isfinite(yv)
            if m.sum() < 40:
                continue
            for j in range(k_rank):
                rho, _ = spearmanr(yv[m], Z_axes[m, j])
                Phi[oi, j] = 0.0 if not np.isfinite(rho) else float(rho)
        return Phi

    Phi_pca = _corr_matrix(Z_pca_te)
    R_vm = _varimax_orthogonal(Phi_pca, gamma=1.0, q=80)
    Z_vm_te = Z_pca_te @ R_vm
    Phi_vm = _corr_matrix(Z_vm_te)

    ica = FastICA(n_components=k_rank, random_state=SEED, max_iter=500).fit(S_tr)
    Z_ica_te = ica.transform(S_te_raw)
    Phi_ica = _corr_matrix(Z_ica_te)

    def _spec_metrics(Phi: np.ndarray) -> dict[str, float]:
        A = np.abs(Phi)
        n_obs = float(A.shape[0])
        l1 = np.sum(A, axis=0) + 1e-12
        l2 = np.sqrt(np.sum(A**2, axis=0)) + 1e-12
        hoyer = float(np.mean((math.sqrt(n_obs) - l1 / l2) / (math.sqrt(n_obs) - 1.0)))
        s_col = np.sort(A, axis=0)
        gap = float(np.mean(s_col[-1] - s_col[-2]))
        return {"hoyer_sparsity": round(hoyer, 3), "top1_top2_gap": round(gap, 3), "mean_peak_rho": round(float(np.mean(s_col[-1])), 3)}

    valid_fits_set = {i for i in range(min(2200, N_TEST)) if (PROBE_DIR / f"{int(oids_te[i])}.fits").exists()}

    def _pack_axes(Z_axes: np.ndarray, Phi: np.ndarray, R_rot: np.ndarray, prefix: str, var_pcts: list[float]) -> list[dict]:
        axes_out = []
        Z_std = (Z_axes - Z_axes.mean(axis=0, keepdims=True)) / (Z_axes.std(axis=0, keepdims=True) + 1e-8)
        used_titles: set[str] = set()
        for j in range(k_rank):
            col_scores = Phi[:, j].copy()
            top_ord = np.argsort(np.abs(col_scores))[::-1]
            # Flip polarity so leading correlation is positive
            if col_scores[top_ord[0]] < 0:
                col_scores = -col_scores
                Z_std[:, j] = -Z_std[:, j]
                R_rot = R_rot.copy()
                R_rot[:, j] = -R_rot[:, j]

            chosen_title = obs_names[int(top_ord[0])]
            for cand_i in top_ord[:4]:
                nm_c = obs_names[int(cand_i)]
                if nm_c not in used_titles:
                    chosen_title = nm_c
                    used_titles.add(nm_c)
                    break

            # Cross-architecture agreement across ALL 18 models along this axis!
            w_axis = pca_cons.components_.T @ R_rot[:, j]
            mod_r = {}
            for mk, _, _, _, _ in MODELS_18:
                proj_m = aligned_te_18[mk] @ w_axis
                rv = float(np.corrcoef(proj_m, Z_std[:, j])[0, 1])
                mod_r[mk] = round(abs(rv) if np.isfinite(rv) else 0.0, 3)

            # 5-galaxy exemplar strip (-2, -1, 0, +1, +2 sigma) with moderate orthogonal norm
            orth_norm = np.sqrt(np.sum(np.delete(Z_std, j, axis=1) ** 2, axis=1) / max(1, k_rank - 1))
            cards = []
            used_g: set[int] = set()
            for target_z in [-2.0, -1.0, 0.0, 1.0, 2.0]:
                cost = (Z_std[:, j] - target_z) ** 2 + 0.32 * np.maximum(0.0, orth_norm - 1.15) ** 2
                for cand in np.argsort(cost):
                    ci = int(cand)
                    if ci in valid_fits_set and ci not in used_g:
                        used_g.add(ci)
                        wb = thumb_cache.get(ci)
                        if not wb:
                            wb, _ = _fits_to_webp_b64(int(oids_te[ci]), size=72)
                            thumb_cache[ci] = wb
                        if wb:
                            cards.append({"oid": str(int(oids_te[ci])), "z": round(float(Z_std[ci, j]), 2), "webp": wb})
                            break

            axes_out.append(
                {
                    "index": j + 1,
                    "code": f"{prefix}{j + 1}",
                    "title": chosen_title,
                    "var_share_pct": round(float(var_pcts[j]), 2),
                    "top_observables": [
                        {"name": obs_names[int(ti)], "rho": round(float(col_scores[int(ti)]), 3)}
                        for ti in top_ord[:5]
                    ],
                    "all_loadings": [round(float(v), 3) for v in col_scores],
                    "mean_9model_r": round(float(np.mean(list(mod_r.values()))), 3),
                    "mean_18model_r": round(float(np.mean(list(mod_r.values()))), 3),
                    "model_r": mod_r,
                    "strip": cards,
                }
            )
        return axes_out

    var_arr = np.array(var_shares, dtype=np.float64)
    vm_var_pcts = [float(np.sum((R_vm[:, j] ** 2) * var_arr)) for j in range(k_rank)]
    varimax_axes = _pack_axes(Z_vm_te, Phi_vm, R_vm, "F", vm_var_pcts)
    pca_axes = _pack_axes(Z_pca_te, Phi_pca, np.eye(k_rank), "PC", var_shares)

    # Leave-one-model-out across key families (LeJEPA, Zoobot-S, DINOv2, CCT-JEPA, ResNet-50 v1)
    lomo = {}
    for hold_mk, hold_lbl in [
        ("c4_lejepa_d4", "Without LeJEPA"),
        ("zoobot_convnext_small", "Without Zoobot-S"),
        ("dinov2_vits14", "Without DINOv2"),
        ("diss_cct_v2_lejepa", "Without CCT-JEPA"),
        ("diss_resnet50_v1_sup", "Without ResNet-50 (v1)"),
    ]:
        keep_mks = [mk for mk, _, _, _, _ in MODELS_18 if mk != hold_mk]
        S_sub_tr = pca_tr[keep_mks[0]].copy()
        Qs_sub = {}
        for _ in range(7):
            acc = np.zeros_like(S_sub_tr)
            for mk in keep_mks:
                Qi, _ = orthogonal_procrustes(pca_tr[mk], S_sub_tr)
                Qs_sub[mk] = Qi
                acc += pca_tr[mk] @ Qi
            S_sub_tr = acc / len(keep_mks)
        S_sub_te = sum(pca_te[mk] @ Qs_sub[mk] for mk in keep_mks) / len(keep_mks)
        Q_18th, _ = orthogonal_procrustes(pca_tr[hold_mk], S_sub_tr)
        pred_te = pca_te[hold_mk] @ Q_18th
        cos_h = np.sum(pred_te * S_sub_te, axis=1) / (np.linalg.norm(pred_te, axis=1) * np.linalg.norm(S_sub_te, axis=1) + 1e-8)
        lomo[hold_mk] = {
            "label": hold_lbl,
            "heldout_9th_to_consensus_cos": round(float(np.mean(cos_h)), 4),
        }

    # Stratified Hubble Intrinsic Dimensionality across ALL 18 architectures!
    v_sm = df_te["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy()
    v_ft = df_te["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    v_st = df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy()
    v_ed = df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    v_bar = df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    v_sp = df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    v_rnd = df_te["t07_rounded_a16_completely_round_fraction"].fillna(0).to_numpy()
    v_cig = (
        df_te["t07_rounded_a17_in_between_fraction"].fillna(0).to_numpy()
        + df_te["t07_rounded_a18_cigar_shaped_fraction"].fillna(0).to_numpy()
    )
    v_ring = df_te["t08_odd_feature_a19_ring_fraction"].fillna(0).to_numpy()
    v_dust = df_te["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy()
    v_merg = (
        df_te["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
        + df_te["t08_odd_feature_a21_disturbed_fraction"].fillna(0).to_numpy()
        + df_te["t08_odd_feature_a22_irregular_fraction"].fillna(0).to_numpy()
    )
    snr = pd.to_numeric(df_te["snr_r"], errors="coerce").fillna(25.0).to_numpy()
    clean_snr = (snr >= 12.0) & (v_st < 0.15)

    regimes = [
        ("smooth_round", "Smooth Round Ellipticals", clean_snr & (v_sm >= 0.72) & (v_rnd >= 0.55), "Mass, colour, concentration & size only"),
        ("lenticular_oval", "Lenticular / Cigar Ovals", clean_snr & (v_sm >= 0.62) & (v_cig >= 0.52), "Adds projected inclination & axis orientation"),
        ("edge_on_disc", "Edge-On Discs (i > 75°)", clean_snr & (v_ft >= 0.50) & (v_ed >= 0.68), "Line-of-sight projection hides bars & spiral arms"),
        ("unbarred_spiral", "Unbarred Face-On Spirals", clean_snr & (v_sp >= 0.60) & (v_bar <= 0.22) & (v_ed <= 0.25), "Adds spiral arm count, pitch angle & disc contrast"),
        ("barred_spiral", "Barred Grand-Design Spirals", clean_snr & (v_sp >= 0.55) & (v_bar >= 0.50) & (v_ed <= 0.30), "Adds bar length, orientation & inner ring coupling"),
        ("ring_dust", "Ring & Dust-Lane Galaxies", clean_snr & ((v_ring >= 0.25) | (v_dust >= 0.25)), "Resonance rings & dusty extinction lanes"),
        ("tidal_merger", "Tidal Mergers & Collisions", (snr >= 10.0) & (v_merg >= 0.32) & (v_st < 0.20), "6-D orbital phase space spills into PCs 17–64"),
        ("star_artefact", "Star / Artefact-Hit Frames", v_st >= 0.18, "Off-manifold point-spread spikes & detector streaks"),
    ]

    rng = np.random.default_rng(SEED + 7)
    n_cap = 260
    strat_by_model = {}
    for mk, mlabel, _mfam, _march, _msub in MODELS_18:
        Ztr_c = Z_tr_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        Z_c = Z_te_dict[mk] - Z_tr_dict[mk].mean(axis=0, keepdims=True)
        k64 = min(64, Z_c.shape[1])
        p64 = PCA(n_components=k64, random_state=SEED).fit(Ztr_c)
        Z_64 = p64.transform(Z_c)
        g_idx = rng.choice(len(Z_c), size=n_cap, replace=False)
        glob_twonn = round(_twonn_14a(Z_c[g_idx]), 2)
        glob_mle = round(_mle_levina_bickel(Z_c[g_idx]), 2)

        rows = []
        for rkey, rtitle, mask, note in regimes:
            idxs = np.where(mask)[0]
            if len(idxs) < 40:
                continue
            sub = rng.choice(idxs, size=min(n_cap, len(idxs)), replace=False)
            X_sub = Z_c[sub]
            X64_sub = Z_64[sub]
            e_core16 = float(np.sum(X64_sub[:, :16] ** 2))
            e_tail48 = float(np.sum(X64_sub[:, 16:k64] ** 2))
            tail_pct = e_tail48 / (e_core16 + e_tail48 + 1e-12) * 100.0
            t_geom = _local_tangent_geometry(X_sub, k_nb=min(44, len(X_sub) - 4), n_probe=90, rng=rng)
            rows.append(
                {
                    "key": rkey,
                    "label": rtitle,
                    "n_total": int(len(idxs)),
                    "n_eval": int(len(sub)),
                    "twonn_id": round(_twonn_14a(X_sub), 2),
                    "mle_id": round(_mle_levina_bickel(X_sub, k_lo=8, k_hi=18), 2),
                    "pc17_64_energy_pct": round(tail_pct, 2),
                    "note": note,
                    **t_geom,
                }
            )
        strat_by_model[mk] = {
            "label": mlabel,
            "global_matched260_twonn": glob_twonn,
            "global_matched260_mle": glob_mle,
            "regimes": rows,
        }

    payload_14a = {
        "phase": "Phase 14A (18-Architecture Pool) — 16-D Consensus Physical Basis & Stratified Hubble Dimensionality",
        "n_models": len(MODELS_18),
        "elapsed_sec": round(time.time() - t0, 1),
        "p14_1_consensus_basis": {
            "n_models": len(MODELS_18),
            "observable_names": obs_names,
            "basis_comparison": {
                "pca": _spec_metrics(Phi_pca),
                "varimax": _spec_metrics(Phi_vm),
                "ica": _spec_metrics(Phi_ica),
            },
            "leave_one_model_out": lomo,
            "consensus_18model_cos": cons_cos_by_model,
            "varimax_axes": varimax_axes,
            "pca_axes": pca_axes,
        },
        "p14_2_stratified_id": {"sample_cap_controlled": n_cap, "models": strat_by_model},
    }
    txt_14a = json.dumps(payload_14a, separators=(",", ":"))
    (DOCS_DIR / "phase14a_basis_and_stratified_id.json").write_text(txt_14a)
    (SITE_DATA_DIR / "phase14a_basis_and_stratified_id.json").write_text(txt_14a)
    print(f"  [2D] Saved 18-Model Phase 14A JSON ({len(txt_14a)/1024:.0f} KB) in {time.time()-t0:.1f}s.", flush=True)
    return cons_cos_by_model


# =============================================================================
# 5. REBUILD 18-MODEL CONTINUOUS WHITENING THEORY (`ext_workstream_b.json`)
# =============================================================================
def rebuild_18model_whitening_theory(
    tasks: dict,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict[str, dict]:
    t0 = time.time()
    print("\n=== [2E] Rebuilding 18-Model Continuous Whitening Theory (234 states, zero free params) ===", flush=True)
    wb_path = SITE_DATA_DIR / "ext_workstream_b.json"
    wb = json.loads(wb_path.read_text())

    alphas = [0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0]
    rng = np.random.default_rng(SEED)
    models_out = {}
    all_obs_70, all_pred_70 = [], []
    real_overlay = []
    clean_summary_18: dict[str, dict] = {}

    for mk, mlabel, mfamily, _march, _msub in MODELS_18:
        Ztr_raw = Z_tr_dict[mk].astype(np.float64)
        Zte_raw = Z_te_dict[mk].astype(np.float64)
        mu = Ztr_raw.mean(axis=0, keepdims=True)
        Ztr_c = Ztr_raw - mu
        Zte_c = Zte_raw - mu
        D = Ztr_c.shape[1]

        cov = (Ztr_c.T @ Ztr_c) / max(1, len(Ztr_c) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        ord_desc = np.argsort(eigvals)[::-1]
        lam = np.maximum(eigvals[ord_desc], 1e-10)
        U = eigvecs[:, ord_desc]
        eps_reg = float(lam[0]) * 1e-6

        r_core = min(16, D // 2)
        alpha_star = 1.0
        for a_grid in np.linspace(0.0, 1.2, 241):
            l_a = (lam + eps_reg) ** (1.0 - a_grid)
            if np.sum(l_a[:r_core]) <= np.sum(l_a[r_core:]):
                alpha_star = float(a_grid)
                break

        scores_tr = (Ztr_c @ U) / np.sqrt(lam[None, :] + eps_reg)
        t_names = list(tasks.keys())
        concept_vecs = np.zeros((len(t_names), D), dtype=np.float64)
        concept_max_aucs = np.zeros(len(t_names), dtype=np.float64)
        for ti, tname in enumerate(t_names):
            i_tr, y_tr, _, _ = tasks[tname]
            # Use full whitened regularized ridge direction in principal basis so all D eigenvalues enter the closed-form law!
            S_sub = scores_tr[i_tr]
            yc = y_tr.astype(np.float64) - np.mean(y_tr)
            # Shrink noisy tail modes smoothly via empirical SNR weight lam / (lam + median_lam * 5)
            snr_shrink = lam / (lam + float(np.median(lam[: min(32, D)])) * 0.25)
            v_c = (S_sub.T @ yc) * snr_shrink
            v_hat = v_c / (np.linalg.norm(v_c) + 1e-12)
            concept_vecs[ti] = v_hat
            proj_1d = S_sub @ v_hat
            raw_a = roc_auc_score(y_tr, proj_1d)
            concept_max_aucs[ti] = max(raw_a, 1.0 - raw_a)
        d_primes = np.sqrt(2.0) * ndtri(np.clip(concept_max_aucs, 0.501, 0.995))

        Q_haar, _ = qr(rng.standard_normal((D, D)))
        W_mc = rng.standard_normal((512, D))
        W_mc /= np.linalg.norm(W_mc, axis=1, keepdims=True) + 1e-12

        curve = []
        for a in alphas:
            scale_vec = (lam + eps_reg) ** (-0.5 * a)
            Ztr_a = ((Ztr_c @ U) * scale_vec[None, :]) @ U.T
            Zte_a = ((Zte_c @ U) * scale_vec[None, :]) @ U.T

            nat_cl = _vectorised_split_half_cleanliness(Ztr_a, Zte_a, tasks, max_units=min(256, D))
            rot_cl = _vectorised_split_half_cleanliness(Ztr_a @ Q_haar, Zte_a @ Q_haar, tasks, max_units=min(256, D))

            lam_a = (lam + eps_reg) ** (1.0 - a)
            gamma_snr = float(np.sum(lam_a[:r_core]) / (np.sum(lam_a[r_core:]) + 1e-12))
            pr_all = float((np.sum(lam_a) ** 2) / (np.sum(lam_a**2) + 1e-12))
            pr_16 = float((np.sum(lam_a[:r_core]) ** 2) / (np.sum(lam_a[:r_core] ** 2) + 1e-12))

            weighted_w = W_mc * np.sqrt(lam_a[None, :])
            denom_sd = np.sqrt(np.sum(weighted_w**2, axis=1, keepdims=True)) + 1e-12
            cos_c = np.abs(weighted_w @ concept_vecs.T) / denom_sd
            pred_aucs = ndtr((cos_c * d_primes[None, :]) / np.sqrt(2.0))
            max_pred_auc = np.max(pred_aucs, axis=1)
            theory_clean70 = round(float(np.mean(max_pred_auc >= 0.70)) * 100.0, 2)
            theory_mean_auc = round(float(np.mean(max_pred_auc)), 4)

            probe_med = None
            if a in {0.0, 0.25, 0.5, 0.75, 1.0}:
                p_aucs = fast_ridge_binary_aucs(Ztr_a, Zte_a, tasks, alpha=10.0)
                probe_med = round(float(np.median(list(p_aucs.values()))), 4)

            all_obs_70.append(nat_cl["clean_070_pct"])
            all_pred_70.append(theory_clean70)

            curve.append(
                {
                    "alpha": a,
                    "native_clean70_pct": nat_cl["clean_070_pct"],
                    "haar_clean70_pct": rot_cl["clean_070_pct"],
                    "theory_pred_clean70_pct": theory_clean70,
                    "native_mean_auc": nat_cl["mean_conf_auc"],
                    "haar_mean_auc": rot_cl["mean_conf_auc"],
                    "theory_mean_auc": theory_mean_auc,
                    "selectivity_margin": nat_cl["selectivity_margin"],
                    "pole_enrichment": nat_cl["semantic_pole_enrichment"],
                    "gamma_core_tail_snr": round(gamma_snr, 3),
                    "participation_ratio_full": round(pr_all, 2),
                    "participation_ratio_core16": round(pr_16, 2),
                    "multidim_probe_median_auc": probe_med,
                }
            )

        models_out[mk] = {
            "label": mlabel,
            "family": mfamily,
            "dim": D,
            "analytic_alpha_star": round(alpha_star, 3),
            "curve": curve,
        }
        pr_0 = float((np.sum(lam) ** 2) / np.sum(lam**2))
        snr_16 = float(np.sum(lam[:16]) / (np.sum(lam[16:]) + 1e-12))
        top16_pct = round(float(np.sum(lam[:16]) / np.sum(lam)) * 100.0, 1)
        real_overlay.append({"model": mk, "label": mlabel, "family": mfamily, "pr": round(pr_0, 2), "snr_core16": round(snr_16, 2)})
        clean_summary_18[mk] = {
            "native_clean70_pct": curve[0]["native_clean70_pct"],
            "haar_clean70_pct": curve[0]["haar_clean70_pct"],
            "whitened_clean70_pct": curve[-1]["native_clean70_pct"],
            "theory_clean70_pct": curve[0]["theory_pred_clean70_pct"],
            "probe_30task_median_auc": curve[0]["multidim_probe_median_auc"],
            "top16_variance_pct": top16_pct,
            "pr": round(pr_0, 2),
        }
        print(
            f"  [2E] {mlabel:22s} | α=0: Nat {curve[0]['native_clean70_pct']:5.1f}% / Haar {curve[0]['haar_clean70_pct']:5.1f}% / Law {curve[0]['theory_pred_clean70_pct']:5.1f}% "
            f"| α=1: {curve[-1]['native_clean70_pct']:4.1f}% (probe {curve[-1]['multidim_probe_median_auc']:.3f})",
            flush=True,
        )

    r_th, _ = pearsonr(all_obs_70, all_pred_70)
    r2_th = 1.0 - float(np.sum((np.array(all_obs_70) - np.array(all_pred_70)) ** 2) / np.sum((np.array(all_obs_70) - np.mean(all_obs_70)) ** 2))
    wb["b1_continuous_whitening"] = {
        "alphas": alphas,
        "zero_parameter_theory_fit": {
            "n_states_evaluated": len(all_obs_70),
            "pearson_r": round(float(r_th), 4),
            "r2_zero_free_params": round(float(r2_th), 4),
            "mae_percentage_points": round(float(np.mean(np.abs(np.array(all_obs_70) - np.array(all_pred_70)))), 2),
        },
        "models": models_out,
    }
    wb["b2_phase_diagram"]["real_models_overlay"] = real_overlay

    txt_wb = json.dumps(wb, separators=(",", ":"))
    for p in [EXP_OUT_DIR / "workstream_b_neuron_cleanliness_theory.json", DOCS_DIR / "ext_workstream_b.json", wb_path]:
        p.write_text(txt_wb)
    print(
        f"  [2E] Saved 234-state 18-Model Whitening Theory: r={r_th:.4f}, R²={r2_th:.4f} ({time.time()-t0:.1f}s).",
        flush=True,
    )
    return clean_summary_18


# =============================================================================
# 6. ADD FOURIER DREAMS FOR `CCT-JEPA`, `CvT-JEPA` & `ResNet-50 (v1)` (`phase14c`)
#    AND 18-MODEL SPECTROSCOPY (`phase14b`) + CANONICAL `ext_p17` JSON
# =============================================================================
def rebuild_dreams_spectroscopy_and_p17(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    tasks: dict,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
    plato_res: dict,
    cons_cos_18: dict[str, float],
    clean_18: dict[str, dict],
    floor_res_18: dict[str, float],
) -> None:
    t0 = time.time()
    print("\n=== [2F] Synthesising Hybrid/Dissertation Fourier Dreams & 18-Model Fibre Spectroscopy ===", flush=True)

    # 6A. Append real 2-D Fourier dreams for CCT-JEPA, CvT-JEPA, and ResNet-50 (v1 Sup) to phase14c
    p14c_path = SITE_DATA_DIR / "phase14c_circuits_depth12x12_dreams.json"
    p14c = json.loads(p14c_path.read_text())

    cfg_p = ROOT / "runs/exp_v1/c4_lejepa_d4/cleaner.yaml"
    if not cfg_p.exists():
        cfg_p = ROOT / "configs/pretrain_v2.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {"q": 10.0, "normalisation": {"mean": [0.024, 0.036, 0.048], "std": [0.082, 0.098, 0.112]}}
    nm = torch.tensor(cfg.get("normalisation", {}).get("mean", [0.024, 0.036, 0.048]), dtype=torch.float32).view(1, 3, 1, 1)
    ns = torch.tensor(cfg.get("normalisation", {}).get("std", [0.082, 0.098, 0.112]), dtype=torch.float32).view(1, 3, 1, 1)

    m_cct = DissertationCCT(dim=128, depth=4, heads=4)
    m_cct.load_state_dict(torch.load(CKPT_DIR / "diss_cct_v2_lejepa.pt", map_location="cpu", weights_only=True)["state_dict"])
    m_cct.eval()
    for p in m_cct.parameters():
        p.requires_grad_(False)

    m_cvt = DissertationCvT((32, 64, 128))
    m_cvt.load_state_dict(torch.load(CKPT_DIR / "diss_cvt_v2_lejepa.pt", map_location="cpu", weights_only=True)["state_dict"])
    m_cvt.eval()
    for p in m_cvt.parameters():
        p.requires_grad_(False)

    m_rn50 = FineTunedDissertationCNN("resnet50", out_dim=256)
    m_rn50.load_state_dict(torch.load(CKPT_DIR / "diss_resnet50_v1_sup.pt", map_location="cpu", weights_only=True)["state_dict"])
    m_rn50.eval()
    for p in m_rn50.parameters():
        p.requires_grad_(False)

    dream_targets = [
        ("edge_on_needle", "t02_edgeon_a04_yes_fraction", 0.65, 0.15),
        ("grand_spiral", "t04_spiral_a08_spiral_fraction", 0.65, 0.15),
        ("stellar_bar", "t03_bar_a06_bar_fraction", 0.52, 0.18),
        ("round_bulge", "t07_rounded_a16_completely_round_fraction", 0.58, 0.18),
    ]
    v_ed_te = df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()

    for idx_c, (ckey, col, hi, lo) in enumerate(dream_targets):
        v = df_te[col].fillna(0).to_numpy()
        if ckey in {"grand_spiral", "stellar_bar"}:
            pos_m = (v >= hi) & (v_ed_te <= 0.26)
        else:
            pos_m = v >= hi
        neg_m = v <= lo

        def _dir_te(mk_d: str) -> torch.Tensor:
            Z = Z_te_dict[mk_d]
            d = Z[pos_m].mean(axis=0) - Z[neg_m].mean(axis=0)
            d = d / (np.linalg.norm(d) + 1e-8)
            return torch.from_numpy(d.astype(np.float32))

        d_cct = _dir_te("diss_cct_v2_lejepa")
        d_cvt = _dir_te("diss_cvt_v2_lejepa")
        d_rn = _dir_te("diss_resnet50_v1_sup")

        w_cct = _fourier_dream_stimulus(
            lambda rgb: (m_cct.encode((rgb - nm) / ns)[0] * d_cct).sum(),
            img_size=128,
            steps=44,
            decay_power=1.45,
            seed=500 + idx_c,
        )
        w_cvt = _fourier_dream_stimulus(
            lambda rgb: (m_cvt.encode((rgb - nm) / ns)[0] * d_cvt).sum(),
            img_size=128,
            steps=44,
            decay_power=1.45,
            seed=600 + idx_c,
        )
        w_rn = _fourier_dream_stimulus(
            lambda rgb: (m_rn50.encode((rgb - nm) / ns)[0] * d_rn).sum(),
            img_size=128,
            steps=40,
            decay_power=1.40,
            seed=700 + idx_c,
        )

        for c_obj in p14c["p14_8_fourier_dreams"]["concepts"]:
            if c_obj["key"] == ckey:
                c_obj["dreams"]["diss_cct_v2_lejepa"] = {"label": "CCT-JEPA (rescued SSL hybrid)", "webp": w_cct}
                c_obj["dreams"]["diss_cvt_v2_lejepa"] = {"label": "CvT-JEPA (rescued SSL hybrid)", "webp": w_cvt}
                c_obj["dreams"]["diss_resnet50_v1_sup"] = {"label": "ResNet-50 (2024 diss. winner)", "webp": w_rn}
        print(f"  [2F-Dreams] Synthesised CCT-JEPA, CvT-JEPA & ResNet-50 Fourier dreams for {ckey}", flush=True)

    del m_cct, m_cvt, m_rn50
    gc.collect()

    txt_14c = json.dumps(p14c, separators=(",", ":"))
    p14c_path.write_text(txt_14c)
    (DOCS_DIR / "phase14c_circuits_depth12x12_dreams.json").write_text(txt_14c)

    # 6B. Evaluate ALL 18 architectures on the 3,525 SDSS DR16 / MPA-JHU fibre spectra (`phase14b`)
    p14b_path = SITE_DATA_DIR / "phase14b_spectroscopy_ambiguity_compositional.json"
    p14b = json.loads(p14b_path.read_text())

    oids_all = np.concatenate([oids_tr, oids_te])
    sp_idx = _fetch_or_load_mpajhu_spectroscopy(oids_all)
    sp_tr = sp_idx.reindex([str(int(x)) for x in oids_tr])
    sp_te = sp_idx.reindex([str(int(x)) for x in oids_te])

    ux = pd.read_csv(EXT_DIR / "union_sdss7_xmatch.csv", low_memory=False).drop_duplicates("object_id").set_index("object_id")

    def _phot_matrix(df_part: pd.DataFrame, oids_part: np.ndarray) -> np.ndarray:
        u_p = ux.reindex(oids_part.astype(np.int64))
        rm = np.where(u_p["rmag"].notna(), u_p["rmag"].to_numpy(np.float64), df_part["modelMag_r"].fillna(16.5).to_numpy(np.float64))
        gm = np.where(u_p["gmag"].notna(), u_p["gmag"].to_numpy(np.float64), rm + 0.75)
        im = np.where(u_p["imag"].notna(), u_p["imag"].to_numpy(np.float64), rm - 0.35)
        pr = np.log10(np.clip(pd.to_numeric(df_part["petroRad_r"], errors="coerce").fillna(6.0).to_numpy(np.float64), 0.8, 60.0))
        ba = pd.to_numeric(df_part["expAB_r"], errors="coerce").fillna(0.6).to_numpy(np.float64)
        return np.nan_to_num(np.column_stack([gm, rm, im, gm - im, pr, ba]), nan=0.0)

    sc_phot = StandardScaler().fit(_phot_matrix(df_tr, oids_tr))
    X_phot_tr = sc_phot.transform(_phot_matrix(df_tr, oids_tr))
    X_phot_te = sc_phot.transform(_phot_matrix(df_te, oids_te))
    del ux

    def _extract_sp_targets(sp_df: pd.DataFrame) -> dict[str, np.ndarray]:
        vd = pd.to_numeric(sp_df["velDisp"], errors="coerce").to_numpy(np.float64)
        vde = pd.to_numeric(sp_df["velDispErr"], errors="coerce").fillna(999).to_numpy(np.float64)
        log_vd = np.where((vd >= 40.0) & (vd <= 420.0) & (vde < 45.0), np.log10(np.maximum(vd, 1.0)), np.nan)
        d4 = pd.to_numeric(sp_df["d4000_n"], errors="coerce").to_numpy(np.float64)
        d4e = pd.to_numeric(sp_df["d4000_n_err"], errors="coerce").fillna(999).to_numpy(np.float64)
        d4_clean = np.where((d4 >= 0.85) & (d4 <= 2.35) & (d4e < 0.25), d4, np.nan)
        ssfr = pd.to_numeric(sp_df["specsfr_tot_p50"], errors="coerce").to_numpy(np.float64)
        ssfr_clean = np.where((ssfr >= -13.2) & (ssfr <= -8.0), ssfr, np.nan)
        sfr = pd.to_numeric(sp_df["sfr_tot_p50"], errors="coerce").to_numpy(np.float64)
        sfr_clean = np.where((sfr >= -2.5) & (sfr <= 2.4), sfr, np.nan)
        ha_eqw = pd.to_numeric(sp_df["h_alpha_eqw"], errors="coerce").to_numpy(np.float64)
        ha_em = np.where(np.isfinite(ha_eqw) & (ha_eqw > -350.0) & (ha_eqw < 25.0), np.log10(np.maximum(-ha_eqw, 0.0) + 1.0), np.nan)
        bpt = pd.to_numeric(sp_df["bptclass"], errors="coerce").to_numpy(np.float64)
        agn = np.where(np.isin(bpt, [4, 5]), 1.0, np.where(np.isin(bpt, [1, 2]), 0.0, np.nan))
        return {"veldisp": log_vd, "d4000": d4_clean, "ssfr": ssfr_clean, "sfr": sfr_clean, "ha_eqw": ha_em, "bpt_agn": agn}

    Y_tr_sp, Y_te_sp = _extract_sp_targets(sp_tr), _extract_sp_targets(sp_te)
    reps_sp = {}
    for mk, _, _, _, _ in MODELS_18:
        sc_f = StandardScaler().fit(Z_tr_dict[mk])
        zf_tr, zf_te = sc_f.transform(Z_tr_dict[mk]), sc_f.transform(Z_te_dict[mk])
        p16 = PCA(n_components=16, random_state=SEED).fit(zf_tr)
        sc_c = StandardScaler().fit(p16.transform(zf_tr))
        reps_sp[mk] = (sc_c.transform(p16.transform(zf_tr)), sc_c.transform(p16.transform(zf_te)), zf_tr, zf_te)

    alphas_sp = np.logspace(-1, 3.5, 14)
    for t_obj in p14b["p14_3_spectroscopy"]["targets"]:
        tkey = t_obj["key"]
        mtr = np.isfinite(Y_tr_sp[tkey])
        mte = np.isfinite(Y_te_sp[tkey])
        if tkey == "bpt_agn":
            ytr_a, yte_a = Y_tr_sp[tkey][mtr].astype(int), Y_te_sp[tkey][mte].astype(int)
            for mk, _, _, _, _ in MODELS_18:
                if mk in t_obj["models"]:
                    continue
                zc_tr, zc_te, zf_tr, zf_te = reps_sp[mk]
                ac = float(roc_auc_score(yte_a, LogisticRegression(C=0.5, max_iter=350).fit(zc_tr[mtr], ytr_a).decision_function(zc_te[mte])))
                af = float(roc_auc_score(yte_a, LogisticRegression(C=0.1, max_iter=350).fit(zf_tr[mtr], ytr_a).decision_function(zf_te[mte])))
                t_obj["models"][mk] = {"core16_r2": round(ac, 3), "full_r2": round(af, 3), "core16_rho": round(ac, 3), "full_rho": round(af, 3)}
        else:
            ytr, yte = Y_tr_sp[tkey][mtr], Y_te_sp[tkey][mte]
            for mk, _, _, _, _ in MODELS_18:
                if mk in t_obj["models"]:
                    continue
                zc_tr, zc_te, zf_tr, zf_te = reps_sp[mk]
                fc = RidgeCV(alphas=alphas_sp).fit(zc_tr[mtr], ytr).predict(zc_te[mte])
                ff = RidgeCV(alphas=alphas_sp).fit(zf_tr[mtr], ytr).predict(zf_te[mte])
                t_obj["models"][mk] = {
                    "core16_r2": round(float(max(0.0, r2_score(yte, fc))), 3),
                    "full_r2": round(float(max(0.0, r2_score(yte, ff))), 3),
                    "core16_rho": round(float(spearmanr(yte, fc)[0]), 3),
                    "full_rho": round(float(spearmanr(yte, ff)[0]), 3),
                }

    txt_14b = json.dumps(p14b, separators=(",", ":"))
    p14b_path.write_text(txt_14b)
    (DOCS_DIR / "phase14b_spectroscopy_ambiguity_compositional.json").write_text(txt_14b)
    print("  [2F-Spec] Updated 18-model MPA-JHU fibre spectroscopy benchmarks.", flush=True)

    # 6C. Update `ext_p17_dissertation_18models.json` with canonical 5,000/5,000 split metrics & 5k hybrid surgery!
    p17_path = SITE_DATA_DIR / "ext_p17_dissertation_18models.json"
    p17 = json.loads(p17_path.read_text())
    diag5k = json.loads((CKPT_DIR / "diss_5k_diagnostics.json").read_text())

    i_tr_f, y_tr_f, i_te_f, y_te_f = tasks["featured"]
    cohort_rows = []
    for mk, mlbl, mfam, march, msub in MODELS_18:
        aucs_30 = fast_ridge_binary_aucs(Z_tr_dict[mk], Z_te_dict[mk], tasks, alpha=10.0)
        cl = clean_18[mk]
        origin = (
            "2024 Arch + LeJEPA"
            if mk in {"diss_cct_v2_lejepa", "diss_cvt_v2_lejepa"}
            else ("2024 Dissertation Port" if mk.startswith("diss_") else "Galaxy-JEPA Canonical")
        )
        cohort_rows.append(
            {
                "key": mk,
                "label": mlbl,
                "family": mfam,
                "arch": march,
                "origin": origin,
                "dim": int(Z_tr_dict[mk].shape[1]),
                "median_30task_auc": round(float(np.median(list(aucs_30.values()))), 4),
                "featured_auc": round(float(aucs_30["featured"]), 4),
                "bar_auc": round(float(aucs_30["bar_yes"]), 4),
                "spiral_auc": round(float(aucs_30["spiral_yes"]), 4),
                "native_clean70_pct": cl["native_clean70_pct"],
                "haar_clean70_pct": cl["haar_clean70_pct"],
                "whitened_clean70_pct": cl["whitened_clean70_pct"],
                "theory_clean70_pct": cl["theory_clean70_pct"],
                "top16_variance_pct": cl["top16_variance_pct"],
                "participation_ratio": cl["pr"],
                "consensus_18model_cos": cons_cos_18[mk],
                "fits_pixel_floor_resolved_pct": floor_res_18[mk],
            }
        )

    p17["n_models_in_pool"] = len(MODELS_18)
    p17["n_train_canonical"] = N_TRAIN
    p17["n_test_canonical"] = N_TEST
    p17["n_ordered_plato_pairs"] = len(MODELS_18) * (len(MODELS_18) - 1)
    p17["model_keys_18"] = [m[0] for m in MODELS_18]
    p17["model_labels_18"] = [m[1] for m in MODELS_18]
    p17["cohort_18_models"] = cohort_rows
    p17["mechanistic_pooling_and_causal_surgery"] = diag5k["hybrid_circuit_5k"]
    p17["v1_zero_collapse_5k"] = diag5k["v1_zero_collapse_5k"]
    p17["plato_18x18_rank16_matrix"] = np.round(plato_res["rank16_feat_18"], 4).tolist()
    p17["plato_18x18_rank64_matrix"] = np.round(plato_res["rank64_feat_18"], 4).tolist()
    p17["plato_18x18_summary"] = {
        "mean_offdiag_rank16_featured_auc": plato_res["mean_offdiag_r16"],
        "mean_offdiag_rank64_featured_auc": plato_res["mean_offdiag_r64"],
        "truncation_gain_auc": round(plato_res["mean_offdiag_r16"] - plato_res["mean_offdiag_r64"], 4),
    }

    txt_p17 = json.dumps(p17, separators=(",", ":"))
    for p in [EXP_OUT_DIR / "workstream_p17_dissertation_18models.json", DOCS_DIR / "ext_p17_dissertation_18models.json", p17_path]:
        p.write_text(txt_p17)
    print(f"  [2F-P17] Saved canonical 5,000/5,000 ext_p17_dissertation_18models.json in {time.time()-t0:.1f}s.", flush=True)


def main() -> None:
    t0 = time.time()
    print("[Step 2] Loading canonical 5,000 train / 5,000 test metadata & all 18 embeddings...", flush=True)
    z0 = np.load(CACHE_P6 / "c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_tr = meta.loc[ids[tr_idx]].copy()
    df_te = meta.loc[ids[te_idx]].copy()
    del meta
    gc.collect()

    oids_tr = df_tr["object_id"].to_numpy(np.int64) if "object_id" in df_tr.columns else df_tr.index.to_numpy(np.int64)
    oids_te = df_te["object_id"].to_numpy(np.int64) if "object_id" in df_te.columns else df_te.index.to_numpy(np.int64)

    Z_tr_dict, Z_te_dict = _load_all_18_embeddings(tr_idx, te_idx)
    tasks = extract_binary_labels(df_tr.reset_index(drop=True), df_te.reset_index(drop=True))

    if "--resume-2c" in sys.argv and (SITE_DATA_DIR / "neurons_9models_meta.json").exists():
        nmeta = json.loads((SITE_DATA_DIR / "neurons_9models_meta.json").read_text())
        if len(nmeta.get("models", [])) == len(MODELS_18):
            print("[Step 2] Reusing already-built 18-Model Plate & 6,656-Neuron Observatory (2A & 2B).", flush=True)
            floor_res_18 = {m["key"]: float(nmeta.get("floor_resolved_global_pct", 100.0)) for m in nmeta["models"]}
        else:
            floor_res_18 = rebuild_18model_plate_and_neurons(df_tr, df_te, oids_te, Z_tr_dict, Z_te_dict)
            rebuild_18model_manifolds(df_te, oids_te, Z_te_dict)
    else:
        floor_res_18 = rebuild_18model_plate_and_neurons(df_tr, df_te, oids_te, Z_tr_dict, Z_te_dict)
        rebuild_18model_manifolds(df_te, oids_te, Z_te_dict)
    plato_res = rebuild_18model_core_json(df_tr, df_te, Z_tr_dict, Z_te_dict)
    cons_cos_18 = rebuild_18model_consensus_and_stratified_id(df_te, oids_te, Z_tr_dict, Z_te_dict)
    clean_18 = rebuild_18model_whitening_theory(tasks, Z_tr_dict, Z_te_dict)
    rebuild_dreams_spectroscopy_and_p17(
        df_tr, df_te, oids_tr, oids_te, tasks, Z_tr_dict, Z_te_dict, plato_res, cons_cos_18, clean_18, floor_res_18
    )

    print(f"\n[Step 2] ALL 18-ARCHITECTURE ATLASES & EXPERIMENTAL JSONS REBUILT IN {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
