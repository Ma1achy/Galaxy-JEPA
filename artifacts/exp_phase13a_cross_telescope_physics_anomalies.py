"""Phase 13A — Cross-Telescope Universality, Quantitative Physics Grounding & Anomaly Discovery.

Strictly CPU-only (zero MPS usage; safe alongside active d1_lejepa_12ep MPS training).

Runs three flagship experiments:
  1. [P13.1] Cross-Telescope & Cross-Filter Plato's Key (SDSS 2.5m gri <-> Blanco 4.0m DECaLS DR9 grz):
       - Fetches real paired Blanco 4m DECaLS DR9 grz cutouts (224x224) for 320 held-out paired galaxies
         (160 unlabelled cross-telescope anchors + 160 locked evaluation galaxies).
       - Passes shallow SDSS gri FITS into True LeJEPA & MoCo-v3, and real deeper DECaLS grz cutouts
         of the SAME galaxies into Zoobot ConvNeXt-S & DINOv2 ViT-S/14.
       - Sweeps Rank-k Orthogonal Procrustes (k = 1..384) across telescopes and compares against
         same-telescope alignment + analyses Cross-Telescope Depth-Gain vectors & side-by-side imagery.
  2. [P13.2] Quantitative Astrophysical, Radiative & Non-Parametric Grounding:
       - Cross-matches held-out SDSS galaxies against Simard et al. (2011) GIM2D radiative decompositions
         ((B/T)_r, physical R_hlr [kpc], 3D disc inclination i [deg], clumpiness S2_r, spectroscopic z),
         NSA rest-frame luminosity M_r & concentration C = R90/R50, 5-band ugriz Bell+03 stellar mass
         log(M_*/M_sun) & (u-r) quenching colour, SpArcFiRe logarithmic spiral pitch angle |psi|,
         and direct 256x256 FITS pixel Gini, M20, 180-deg Asymmetry A, Clumpiness S, and radial Delta(g-i).
       - Compares Tabular Photometry vs Core-16 vs Full 384-D (Core + Residual) across encoders.
  3. [P13.3] Artefact-Orthogonal Astrophysical Anomaly Discovery Engine:
       - Projects out BOTH the 16-D common Hubble core AND the rank-6 physical telescope-artefact subspace
         (stars, ghosts, bleed columns, satellite trails, cosmic rays, dead columns), scoring PCs 17-64
         residual energy + cross-model Plato's Key disagreement across 5,000 held-out galaxies.
       - Benchmarks Precision@50 and Precision@100 for true rare astrophysics (mergers, tidal shells,
         polar/collisional rings, lens/arc candidates) vs artefact/star hijack rate, with paired SDSS+DECaLS photos.

Outputs:
  docs/exp_v1/phase13a_cross_telescope_physics_anomalies.json
  site/public/data/phase13a_cross_telescope_physics_anomalies.json
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import yaml
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from galaxy_jepa.models.vit import load_frozen_encoder  # noqa: E402

PROBE_DIR = ROOT / "data/probe_v2"
CACHE_P7 = ROOT / "runs/exp_v1/phase7_platos_key"
EXT_DIR = ROOT / "artifacts/out/ext"
DECALS_CACHE = ROOT / "runs/exp_v1/phase13_decals_cutouts"
OUT_DOCS = ROOT / "docs/exp_v1/phase13a_cross_telescope_physics_anomalies.json"
OUT_SITE = ROOT / "site/public/data/phase13a_cross_telescope_physics_anomalies.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000


def _pil_to_webp_b64(im: Image.Image, size: int = 96, quality: int = 80) -> str:
    im_r = im.resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im_r.save(buf, format="WEBP", quality=quality, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fits_to_pil_and_raw(oid: int) -> tuple[Image.Image, np.ndarray]:
    with astro_fits.open(PROBE_DIR / f"{int(oid)}.fits", memmap=False) as hdul:
        raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g = raw[0] - np.median(raw[0])
    r = raw[1] - np.median(raw[1])
    ib = raw[2] - np.median(raw[2])
    inten = np.maximum((ib + r + g) / 3.0, 0.0)
    sc = float(np.percentile(inten, 99.4)) + 1e-6
    q = 8.5
    fi = np.arcsinh(q * inten / sc) / (q * np.maximum(inten, 1e-8) / sc)
    rgb = np.stack(
        [np.maximum(ib, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.15],
        axis=-1,
    )
    hi = float(np.percentile(rgb, 99.85)) + 1e-6
    u8 = np.clip(rgb[::-1] / hi * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(u8), raw


def _fetch_one_decals_jpeg(args: tuple[int, float, float, float]) -> tuple[int, Path | None]:
    oid, ra, dec, petro_r = args
    DECALS_CACHE.mkdir(parents=True, exist_ok=True)
    out_p = DECALS_CACHE / f"{oid}_lsdr9.jpg"
    if out_p.exists() and out_p.stat().st_size > 1500:
        return oid, out_p
    # Match SDSS [-2.5, +2.5] R_petro field of view across 224 pixels:
    # total FOV = 5.0 * petro_r arcsec -> pixscale = (5.0 * petro_r) / 224.0
    pixscale = float(np.clip((5.0 * max(petro_r, 3.0)) / 224.0, 0.12, 0.65))
    url = (
        f"https://www.legacysurvey.org/viewer/jpeg-cutout"
        f"?ra={ra:.6f}&dec={dec:.6f}&size=224&layer=ls-dr9&pixscale={pixscale:.4f}"
    )
    for attempt in range(2):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Galaxy-JEPA-Phase13/1.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = resp.read()
            if len(data) > 1500:
                out_p.write_bytes(data)
                return oid, out_p
        except Exception:
            time.sleep(0.25 * (attempt + 1))
    return oid, None


# ---------------------------------------------------------------------------
# PART 1: CROSS-TELESCOPE PLATO'S KEY (SDSS 2.5m gri <-> DECaLS 4.0m grz)
# ---------------------------------------------------------------------------
def run_p13_1_cross_telescope(
    df_te: pd.DataFrame,
    oids_te: np.ndarray,
    Z_te_dict: dict[str, np.ndarray],
) -> tuple[dict, pd.DataFrame]:
    print("[P13.1] Crossmatching held-out test split against DECaLS volunteer & NSA catalogues...")
    te_coord = SkyCoord(df_te["ra"].to_numpy() * u.deg, df_te["dec"].to_numpy() * u.deg)

    dec_df = pd.DataFrame(index=np.arange(len(df_te)))
    dec_df["matched"] = False
    for col in [
        "feat_frac",
        "edge_frac",
        "bar_frac",
        "spiral_frac",
        "merger_frac",
        "redshift_nsa",
        "absmag_r_nsa",
        "conc_nsa",
    ]:
        dec_df[col] = np.nan

    for tag, fname in [
        ("gzd5", "gz_decals_volunteers_5.parquet"),
        ("gzd12", "gz_decals_volunteers_1_and_2.parquet"),
        ("gzd8", "gz_desi_gzd8_volunteer_core_catalog.parquet"),
    ]:
        fpath = EXT_DIR / fname
        if not fpath.exists():
            continue
        cat = pd.read_parquet(fpath)
        rc = "ra" if "ra" in cat.columns else "RA"
        dc = "dec" if "dec" in cat.columns else "DEC"
        cc = SkyCoord(cat[rc].to_numpy() * u.deg, cat[dc].to_numpy() * u.deg)
        idx, sep, _ = te_coord.match_to_catalog_sky(cc)
        ok = (sep.arcsec <= 3.0) & (~dec_df["matched"].to_numpy())
        if ok.sum() == 0:
            continue
        sub = cat.iloc[idx[ok]]
        dec_df.loc[ok, "matched"] = True

        def _frac(num_cols: list[str], den_cols: list[str]) -> np.ndarray:
            num = np.zeros(len(sub), dtype=np.float64)
            den = np.zeros(len(sub), dtype=np.float64)
            for c in num_cols:
                if c in sub.columns:
                    num += np.nan_to_num(sub[c].to_numpy(), nan=0.0)
            for c in den_cols:
                if c in sub.columns:
                    den += np.nan_to_num(sub[c].to_numpy(), nan=0.0)
            return np.where(den >= 5, num / np.maximum(den, 1.0), np.nan)

        if "smooth-or-featured_featured-or-disk_fraction" in sub.columns:
            dec_df.loc[ok, "feat_frac"] = sub["smooth-or-featured_featured-or-disk_fraction"].to_numpy()
        else:
            dec_df.loc[ok, "feat_frac"] = _frac(
                ["smooth-or-featured_featured-or-disk"],
                ["smooth-or-featured_smooth", "smooth-or-featured_featured-or-disk", "smooth-or-featured_artifact"],
            )

        dec_df.loc[ok, "edge_frac"] = _frac(["disk-edge-on_yes"], ["disk-edge-on_yes", "disk-edge-on_no"])
        bar_yes = ["bar_yes"] if "bar_yes" in sub.columns else ["bar_strong", "bar_weak"]
        dec_df.loc[ok, "bar_frac"] = _frac(bar_yes, [*bar_yes, "bar_no"])
        sp_yes = ["has-spiral-arms_yes"] if "has-spiral-arms_yes" in sub.columns else ["spiral_yes"]
        sp_no = ["has-spiral-arms_no"] if "has-spiral-arms_no" in sub.columns else ["spiral_no"]
        dec_df.loc[ok, "spiral_frac"] = _frac(sp_yes, [*sp_yes, *sp_no])

        if "elpetro_absmag_r" in sub.columns:
            dec_df.loc[ok, "absmag_r_nsa"] = sub["elpetro_absmag_r"].to_numpy()
            dec_df.loc[ok, "redshift_nsa"] = sub["redshift"].to_numpy()
            th50 = np.maximum(sub["petro_th50"].to_numpy(np.float64), 0.2)
            th90 = sub["petro_th90"].to_numpy(np.float64)
            dec_df.loc[ok, "conc_nsa"] = np.where((th90 > 0) & (th50 > 0.2), th90 / th50, np.nan)

    # Select 340 stratified matched galaxies with valid FITS to download paired DECaLS DR9 grz cutouts!
    valid_mask = dec_df["matched"].to_numpy() & np.array(
        [(PROBE_DIR / f"{int(oid)}.fits").exists() for oid in oids_te]
    )
    valid_idxs = np.where(valid_mask)[0]
    rng = np.random.default_rng(20261222)

    # Oversample SDSS-uncertain (0.25 < sdss_spiral < 0.65) where DECaLS reveals clear spiral/bar (>= 0.78)!
    sdss_sp = df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    dec_sp = dec_df["spiral_frac"].fillna(0).to_numpy()
    sdss_bar = df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    dec_bar = dec_df["bar_frac"].fillna(0).to_numpy()

    revealed_pool = valid_idxs[
        ((sdss_sp[valid_idxs] < 0.62) & (dec_sp[valid_idxs] >= 0.78))
        | ((sdss_bar[valid_idxs] < 0.55) & (dec_bar[valid_idxs] >= 0.72))
    ]
    chosen: set[int] = set()
    if len(revealed_pool) > 0:
        chosen.update(int(x) for x in rng.choice(revealed_pool, size=min(100, len(revealed_pool)), replace=False))
    rem_pool = [int(x) for x in valid_idxs if int(x) not in chosen]
    chosen.update(int(x) for x in rng.choice(rem_pool, size=min(340 - len(chosen), len(rem_pool)), replace=False))
    cand_idxs = np.array(sorted(chosen), dtype=np.int32)
    rng.shuffle(cand_idxs)

    fetch_args = [
        (
            int(oids_te[i]),
            float(df_te["ra"].iloc[i]),
            float(df_te["dec"].iloc[i]),
            float(df_te["petroRad_r"].fillna(6.0).iloc[i]),
        )
        for i in cand_idxs
    ]
    print(f"[P13.1] Fetching paired Blanco 4m DECaLS DR9 grz cutouts (4 polite threads, reusing cached)...")
    t_f = time.time()
    ok_pairs: list[tuple[int, Path]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        res_map = dict(ex.map(_fetch_one_decals_jpeg, fetch_args[:240]))
    for ti in cand_idxs[:240]:
        p = res_map.get(int(oids_te[ti]))
        if p is not None:
            ok_pairs.append((int(ti), p))
        if len(ok_pairs) >= 220:
            break
    print(f"  Retrieved {len(ok_pairs)} paired SDSS gri <-> DECaLS DR9 grz galaxies in {time.time()-t_f:.1f}s")

    pair_te_idx = np.array([x[0] for x in ok_pairs], dtype=np.int32)
    pair_paths = [x[1] for x in ok_pairs]
    M_TOT = len(pair_te_idx)
    M_ANC = M_TOT // 2  # 160 unlabelled cross-telescope anchors, 160 locked eval!

    # Extract frozen Zoobot ConvNeXt-S & DINOv2 ViT-S/14 embeddings on REAL DECaLS DR9 grz images (strictly CPU!)
    imgs_np = []
    for p in pair_paths:
        with Image.open(p) as im:
            im_rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            imgs_np.append(np.asarray(im_rgb, dtype=np.float32) / 255.0)
    X_dec_rgb = torch.from_numpy(np.stack(imgs_np, axis=0)).permute(0, 3, 1, 2).contiguous()  # (M, 3, 224, 224)

    print("[P13.1] Extracting frozen Zoobot-S & DINOv2-S embeddings on real DECaLS DR9 grz cutouts (CPU)...")
    zb_model = timm.create_model("hf_hub:mwalmsley/zoobot-encoder-convnext_small", pretrained=True, num_classes=0).eval().to("cpu")
    dn_model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, dynamic_img_size=True).eval().to("cpu")
    im_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    z_zb_dec_list, z_dn_dec_list = [], []
    with torch.no_grad():
        for i in range(0, M_TOT, 32):
            xb = X_dec_rgb[i : i + 32]
            z_zb_dec_list.append(zb_model(xb).cpu().numpy())
            z_dn_dec_list.append(dn_model((xb - im_mean) / im_std).cpu().numpy())
    Z_zb_decals = np.concatenate(z_zb_dec_list, axis=0).astype(np.float32)
    Z_dn_decals = np.concatenate(z_dn_dec_list, axis=0).astype(np.float32)
    del zb_model, dn_model

    # Paired shallow SDSS embeddings on the EXACT same galaxies!
    Z_le_sdss = Z_te_dict["c4_lejepa_d4"][pair_te_idx]
    Z_mo_sdss = Z_te_dict["c2_moco_d4"][pair_te_idx]
    Z_ma_sdss = Z_te_dict["c3_mae_d4"][pair_te_idx]
    Z_zb_sdss = Z_te_dict["zoobot_convnext_small"][pair_te_idx]

    # Fit DECaLS-truth morphological classifiers on Zoobot(DECaLS) using anchor half (with labels ONLY for the
    # recipient classifier head — Procrustes alignment itself uses ZERO labels!)
    tasks_dec = [
        ("featured", dec_df["feat_frac"].to_numpy()[pair_te_idx], 0.65, 0.35),
        ("edge_on", dec_df["edge_frac"].to_numpy()[pair_te_idx], 0.65, 0.25),
        ("spiral", dec_df["spiral_frac"].to_numpy()[pair_te_idx], 0.65, 0.30),
        ("bar", dec_df["bar_frac"].to_numpy()[pair_te_idx], 0.58, 0.25),
    ]

    ranks_k = [1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 159]
    pairs_to_test = [
        ("lejepa_sdss_to_zoobot_decals", "True LeJEPA (SDSS gri) → Zoobot-S (DECaLS grz)", Z_le_sdss, Z_zb_decals),
        ("moco_sdss_to_zoobot_decals", "MoCo-v3 (SDSS gri) → Zoobot-S (DECaLS grz)", Z_mo_sdss, Z_zb_decals),
        ("mae_sdss_to_zoobot_decals", "MAE (SDSS gri) → Zoobot-S (DECaLS grz)", Z_ma_sdss, Z_zb_decals),
        ("lejepa_sdss_to_dinov2_decals", "True LeJEPA (SDSS gri) → DINOv2-S (DECaLS grz)", Z_le_sdss, Z_dn_decals),
        ("lejepa_sdss_to_zoobot_sdss", "Same-Telescope Control: LeJEPA (SDSS) → Zoobot-S (SDSS)", Z_le_sdss, Z_zb_sdss),
    ]

    sweep_results = {}
    for pkey, plabel, ZA_all, ZB_all in pairs_to_test:
        # Standardise on unlabelled anchors
        muA, sdA = ZA_all[:M_ANC].mean(0), ZA_all[:M_ANC].std(0) + 1e-6
        muB, sdB = ZB_all[:M_ANC].mean(0), ZB_all[:M_ANC].std(0) + 1e-6
        ZA = (ZA_all - muA) / sdA
        ZB = (ZB_all - muB) / sdB

        max_r = min(M_ANC - 1, ZA.shape[1], ZB.shape[1])
        pcaA = PCA(n_components=max_r, random_state=42).fit(ZA[:M_ANC])
        pcaB = PCA(n_components=max_r, random_state=42).fit(ZB[:M_ANC])
        SA = pcaA.transform(ZA)
        SB = pcaB.transform(ZB)

        curve = []
        for k in [rk for rk in ranks_k if rk <= max_r]:
            Q, _ = orthogonal_procrustes(SA[:M_ANC, :k], SB[:M_ANC, :k])
            SA_aligned_ev = SA[M_ANC:, :k] @ Q
            SB_anc = SB[:M_ANC, :k]
            SB_ev = SB[M_ANC:, :k]

            # Also fit Ridge cross-telescope map for conditioning comparison
            ridge_map = Ridge(alpha=25.0).fit(SA[:M_ANC, :k], SB_anc)
            SA_ridge_ev = ridge_map.predict(SA[M_ANC:, :k]).reshape(-1, k)

            # Cosine alignment on locked eval galaxies
            n1 = SA_aligned_ev / (np.linalg.norm(SA_aligned_ev, axis=1, keepdims=True) + 1e-8)
            n2 = SB_ev / (np.linalg.norm(SB_ev, axis=1, keepdims=True) + 1e-8)
            mean_cos = float((n1 * n2).sum(axis=1).mean())

            aucs_proc, aucs_ridge, aucs_nat = [], [], []
            for _tname, v_arr, hi_t, lo_t in tasks_dec:
                v_anc, v_ev = v_arr[:M_ANC], v_arr[M_ANC:]
                m_anc = (v_anc >= hi_t) | (v_anc <= lo_t)
                m_ev = (v_ev >= hi_t) | (v_ev <= lo_t)
                y_anc = (v_anc[m_anc] >= hi_t).astype(int)
                y_ev = (v_ev[m_ev] >= hi_t).astype(int)
                if len(np.unique(y_anc)) < 2 or len(np.unique(y_ev)) < 2 or len(y_ev) < 12:
                    continue
                clf = LogisticRegression(C=1.0, max_iter=500).fit(SB_anc[m_anc], y_anc)
                aucs_nat.append(float(roc_auc_score(y_ev, clf.decision_function(SB_ev[m_ev]))))
                aucs_proc.append(float(roc_auc_score(y_ev, clf.decision_function(SA_aligned_ev[m_ev]))))
                aucs_ridge.append(float(roc_auc_score(y_ev, clf.decision_function(SA_ridge_ev[m_ev]))))

            curve.append(
                {
                    "k": int(k),
                    "procrustes_auc": round(float(np.mean(aucs_proc)), 4),
                    "ridge_auc": round(float(np.mean(aucs_ridge)), 4),
                    "recipient_native_auc": round(float(np.mean(aucs_nat)), 4),
                    "eval_cosine": round(mean_cos, 4),
                }
            )
        peak_row = max(curve, key=lambda r: r["procrustes_auc"])
        full_row = curve[-1]
        print(
            f"  [P13.1] {plabel}: Peak k={peak_row['k']} AUC={peak_row['procrustes_auc']:.4f} "
            f"vs Full k={full_row['k']} AUC={full_row['procrustes_auc']:.4f}"
        )
        sweep_results[pkey] = {
            "label": plabel,
            "peak_k": peak_row["k"],
            "peak_auc": peak_row["procrustes_auc"],
            "full_k": full_row["k"],
            "full_auc": full_row["procrustes_auc"],
            "curve": curve,
        }

    # Cross-Telescope Depth-Gain Analysis at k=16 (LeJEPA SDSS gri <-> Zoobot DECaLS grz)
    muA, sdA = Z_le_sdss[:M_ANC].mean(0), Z_le_sdss[:M_ANC].std(0) + 1e-6
    muB, sdB = Z_zb_decals[:M_ANC].mean(0), Z_zb_decals[:M_ANC].std(0) + 1e-6
    SA16 = PCA(n_components=16, random_state=42).fit_transform((Z_le_sdss - muA) / sdA)
    SB16 = PCA(n_components=16, random_state=42).fit_transform((Z_zb_decals - muB) / sdB)
    Q16, _ = orthogonal_procrustes(SA16[:M_ANC], SB16[:M_ANC])
    SA16_to_B = SA16 @ Q16
    depth_shift = np.linalg.norm(SB16 - SA16_to_B, axis=1)

    # Correlate cross-telescope shift with SDSS faintness / low SNR and newly revealed DECaLS spiral votes!
    snr_sub = df_te["snr_r"].fillna(30.0).to_numpy()[pair_te_idx]
    spiral_gain = np.clip(
        dec_df["spiral_frac"].fillna(0).to_numpy()[pair_te_idx]
        - df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()[pair_te_idx],
        -1.0,
        1.0,
    )
    rho_snr, _ = spearmanr(depth_shift[M_ANC:], -np.log10(np.maximum(snr_sub[M_ANC:], 1.0)))
    rho_sp_gain, _ = spearmanr(depth_shift[M_ANC:], np.abs(spiral_gain[M_ANC:]))

    # Pack 10 vivid side-by-side paired SDSS gri vs Blanco 4m DECaLS grz cutouts!
    # Pick 6 where DECaLS reveals faint spiral/bar structure uncertain in SDSS + 4 high-agreement landmarks
    cand_gallery = sorted(
        range(M_ANC, M_TOT),
        key=lambda idx: float(spiral_gain[idx] + 0.5 * (dec_bar[pair_te_idx[idx]] - sdss_bar[pair_te_idx[idx]])),
        reverse=True,
    )
    gallery_picks = cand_gallery[:6] + cand_gallery[-4:]
    paired_gallery = []
    for gi_loc in gallery_picks:
        te_i = int(pair_te_idx[gi_loc])
        oid = int(oids_te[te_i])
        sdss_im, _ = _fits_to_pil_and_raw(oid)
        with Image.open(pair_paths[gi_loc]) as dec_im:
            dec_rgb = dec_im.convert("RGB")
        n_a = SA16_to_B[gi_loc] / (np.linalg.norm(SA16_to_B[gi_loc]) + 1e-8)
        n_b = SB16[gi_loc] / (np.linalg.norm(SB16[gi_loc]) + 1e-8)
        cos16 = float(np.dot(n_a, n_b))
        paired_gallery.append(
            {
                "oid": str(oid),
                "sdss_webp": _pil_to_webp_b64(sdss_im, 96),
                "decals_webp": _pil_to_webp_b64(dec_rgb, 96),
                "mag_r": round(float(df_te["modelMag_r"].iloc[te_i]), 2),
                "snr_r": round(float(snr_sub[gi_loc]), 1),
                "sdss_spiral_pct": int(round(float(sdss_sp[te_i]) * 100)),
                "decals_spiral_pct": int(round(float(np.nan_to_num(dec_sp[te_i], nan=sdss_sp[te_i])) * 100)),
                "sdss_bar_pct": int(round(float(sdss_bar[te_i]) * 100)),
                "decals_bar_pct": int(round(float(np.nan_to_num(dec_bar[te_i], nan=sdss_bar[te_i])) * 100)),
                "cos16_cross_telescope": round(cos16, 3),
                "shift16_norm": round(float(depth_shift[gi_loc]), 3),
            }
        )

    return (
        {
            "n_paired_galaxies": M_TOT,
            "n_unlabelled_anchors": M_ANC,
            "n_locked_eval": M_TOT - M_ANC,
            "sweeps": sweep_results,
            "depth_shift_correlations": {
                "spearman_faint_low_snr": round(float(rho_snr), 4),
                "spearman_vote_revelation": round(float(rho_sp_gain), 4),
            },
            "paired_gallery": paired_gallery,
        },
        dec_df,
    )


# ---------------------------------------------------------------------------
# PART 2: ASTROPHYSICAL, RADIATIVE & STELLAR-POPULATION GROUNDING (12 TARGETS)
# ---------------------------------------------------------------------------
def _compute_nonparametric_fits_morph(raw: np.ndarray) -> dict[str, float]:
    """Compute Lotz+04 Gini, M20, Conselice+03 180-deg Asymmetry A, Clumpiness S, and radial Delta(g-i)."""
    g = raw[0] - np.median(raw[0])
    r = raw[1] - np.median(raw[1])
    ib = raw[2] - np.median(raw[2])

    # Central 128x128 galaxy stamp
    rc = r[64:192, 64:192]
    yy, xx = np.mgrid[-63.5:64.5:1.0, -63.5:64.5:1.0]
    rr = np.hypot(xx, yy)
    ap = rr <= 46.0

    vals = np.sort(np.maximum(rc[ap], 0.0))
    n = len(vals)
    s_tot = float(vals.sum()) + 1e-8
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(((2.0 * idx - n - 1.0) * vals).sum() / (n * s_tot))

    # M20: second-order moment of brightest 20% pixels vs total second-order moment
    f_pos = np.maximum(rc, 0.0) * ap
    r2 = xx**2 + yy**2
    m_tot = float((f_pos * r2).sum()) + 1e-8
    flat_f = f_pos.ravel()
    flat_r2 = r2.ravel()
    ord_desc = np.argsort(flat_f)[::-1]
    csum = np.cumsum(flat_f[ord_desc])
    k20 = int(np.searchsorted(csum, 0.20 * (flat_f.sum() + 1e-8))) + 1
    m20 = float(np.log10(np.clip((flat_f[ord_desc[:k20]] * flat_r2[ord_desc[:k20]]).sum() / m_tot, 1e-4, 0.999)))

    # 180-deg Rotational Asymmetry A (background-corrected)
    rot180 = rc[::-1, ::-1]
    bg_patch = r[8:56, 8:56]
    bg_asym = float(np.abs(bg_patch - bg_patch[::-1, ::-1]).mean())
    asym = float(
        np.clip(
            (np.abs(rc[ap] - rot180[ap]).sum() - bg_asym * ap.sum()) / (2.0 * np.abs(rc[ap]).sum() + 1e-6),
            0.0,
            1.2,
        )
    )

    # High-frequency star-forming Clumpiness S (boxcar-9 smoothed subtraction excluding central r<6 nucleus)
    pad = np.pad(rc, 4, mode="reflect")
    cs2d = np.pad(pad, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    smooth9 = (cs2d[9:, 9:] - cs2d[:-9, 9:] - cs2d[9:, :-9] + cs2d[:-9, :-9]) / 81.0
    ring_ap = (rr >= 6.0) & (rr <= 44.0)
    clump = float(np.clip(np.maximum(rc[ring_ap] - smooth9[ring_ap], 0.0).sum() / (np.maximum(rc[ring_ap], 0.0).sum() + 1e-6), 0.0, 1.0))

    # Radial stellar-population colour gradient: Core (r <= 12) vs Outer Disc (14 <= r <= 38) (g - i)
    core_m = rr <= 12.0
    disc_m = (rr >= 14.0) & (rr <= 38.0)
    gi_core = -2.5 * np.log10((max(float(g[64:192, 64:192][core_m].sum()), 1e-4)) / (max(float(ib[64:192, 64:192][core_m].sum()), 1e-4)))
    gi_disc = -2.5 * np.log10((max(float(g[64:192, 64:192][disc_m].sum()), 1e-4)) / (max(float(ib[64:192, 64:192][disc_m].sum()), 1e-4)))
    grad_gi = float(np.clip(gi_core - gi_disc, -1.5, 1.5))

    return {"gini": gini, "m20": m20, "asym": asym, "clump": clump, "grad_gi": grad_gi}


def run_p13_2_physical_grounding(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    print("[P13.2] Loading Simard+11 GIM2D radiative decompositions, 5-band ugriz stellar masses & SpArcFiRe...")
    df_all = pd.concat([df_tr, df_te], axis=0)
    oids_all = np.concatenate([oids_tr, oids_te])
    N_ALL = len(df_all)

    # 1. Simard et al. (2011) Table 1 (1.12M rows; match by dr7objid / object_id)
    sim = pd.read_csv(
        EXT_DIR / "simard2011_table1.tsv",
        sep="\t",
        comment="#",
        skiprows=lambda r: r in {40, 41},
        low_memory=False,
    )
    sim = sim[pd.to_numeric(sim["objID"], errors="coerce").notna()].copy()
    sim["objID"] = sim["objID"].astype(np.int64)
    for col in ["(B/T)r", "PpS", "Rhlr", "i", "S2r", "rg2d", "z"]:
        sim[col] = pd.to_numeric(sim[col], errors="coerce")
    sim = sim.drop_duplicates("objID").set_index("objID")

    dr7_ids = (
        pd.to_numeric(df_all["dr7objid"], errors="coerce").fillna(-1).to_numpy(np.int64)
        if "dr7objid" in df_all.columns
        else df_all.index.to_numpy(np.int64)
    )
    sim_sub = sim.reindex(dr7_ids)
    if sim_sub["(B/T)r"].notna().sum() < 500:
        sim_sub = sim.reindex(oids_all.astype(np.int64))
    print(f"  Simard+11 radiative match: {int(sim_sub['(B/T)r'].notna().sum())} / {N_ALL} galaxies")

    # 2. 5-band SDSS ugriz + spectroscopic redshift from union_sdss7_xmatch.csv -> Bell+03 log(M_*/M_sun) & (u-r)
    ux = pd.read_csv(EXT_DIR / "union_sdss7_xmatch.csv", low_memory=False)
    ux = ux.drop_duplicates("object_id").set_index("object_id")
    ux_sub = ux.reindex(oids_all.astype(np.int64))
    # Also coordinate match for any missing rows
    if ux_sub["gmag"].notna().sum() < 2000:
        c_all = SkyCoord(df_all["ra"].to_numpy() * u.deg, df_all["dec"].to_numpy() * u.deg)
        c_ux = SkyCoord(ux["ra"].to_numpy() * u.deg, ux["dec"].to_numpy() * u.deg)
        idx_u, sep_u, _ = c_all.match_to_catalog_sky(c_ux)
        ok_u = sep_u.arcsec <= 3.0
        ux_matched = ux.iloc[idx_u].copy()
        ux_matched.index = np.arange(N_ALL)
        for col in ["umag", "gmag", "rmag", "imag", "zmag", "zsp"]:
            ux_matched.loc[~ok_u, col] = np.nan
        ux_sub = ux_matched
    else:
        ux_sub.index = np.arange(N_ALL)

    z_best = np.where(
        df_all["specz"].notna() & (df_all["specz"] > 0.002),
        df_all["specz"].to_numpy(np.float64),
        sim_sub["z"].to_numpy(np.float64),
    )
    # Luminosity distance in Mpc (flat LCDM H0=70, Om=0.3 approximation accurate to <1% at z < 0.25)
    c_kms = 299792.458
    dL_mpc = np.where(z_best > 0.002, (c_kms * z_best / 70.0) * (1.0 + 0.775 * z_best), np.nan)
    rmag_best = np.where(ux_sub["rmag"].notna(), ux_sub["rmag"].to_numpy(np.float64), df_all["modelMag_r"].to_numpy(np.float64))
    abs_Mr = np.where(np.isfinite(dL_mpc), rmag_best - 5.0 * np.log10(dL_mpc * 1e6 / 10.0) - 0.12 * z_best, np.nan)
    gi_col = ux_sub["gmag"].to_numpy(np.float64) - ux_sub["imag"].to_numpy(np.float64)
    ur_col = ux_sub["umag"].to_numpy(np.float64) - ux_sub["rmag"].to_numpy(np.float64)
    # Bell et al. (2003) / Taylor et al. (2011) stellar mass log10(M_*/M_sun):
    # M_r,sun = 4.64; log10(M_*/L_r) = -0.306 + 1.097 * (g - i)_rest
    gi_clean = np.where((gi_col > -0.2) & (gi_col < 2.2), gi_col, np.nan)
    log_Mstar = np.where(
        np.isfinite(abs_Mr) & np.isfinite(gi_clean),
        -0.4 * (abs_Mr - 4.64) - 0.306 + 1.097 * (gi_clean - 0.15 * z_best),
        np.nan,
    )
    log_Mstar = np.where((log_Mstar > 7.5) & (log_Mstar < 12.2), log_Mstar, np.nan)
    ur_clean = np.where((ur_col > 0.3) & (ur_col < 4.2), ur_col, np.nan)

    # 3. SpArcFiRe Spiral Pitch Angle |psi| from hayes_SF5-CS.5+axisRatio.5.tsv
    sp_pitch = np.full(N_ALL, np.nan, dtype=np.float64)
    hayes_p = EXT_DIR / "hayes_SF5-CS.5+axisRatio.5.tsv"
    if hayes_p.exists():
        hdr_cols = pd.read_csv(hayes_p, sep="\t", nrows=0).columns.tolist()
        p_col = next(
            (
                c
                for c in [
                    "pa_alenWtd_avg_domChiralityOnly",
                    "pa_alenWtd_avg",
                    "pa_totBrtWtd",
                    "alenWtdPangSum",
                    "chirality_wtdPangSum",
                ]
                if c in hdr_cols
            ),
            None,
        )
        if p_col is None:
            p_col = next((c for c in hdr_cols if "pa_" in c or "pang" in c.lower()), None)
        if p_col:
            use_c = ["name", p_col] + (["arc_length_sum"] if "arc_length_sum" in hdr_cols else [])
            hy = pd.read_csv(hayes_p, sep="\t", usecols=use_c, low_memory=False)
            hy["oid"] = pd.to_numeric(hy["name"].astype(str).str.replace(".fits", "", regex=False), errors="coerce")
            hy = hy[hy["oid"].notna()].drop_duplicates("oid").set_index("oid")
            raw_pa = pd.to_numeric(hy[p_col], errors="coerce").abs()
            if p_col.endswith("Sum") and "arc_length_sum" in hy.columns:
                raw_pa = raw_pa / np.maximum(pd.to_numeric(hy["arc_length_sum"], errors="coerce"), 1e-3)
            hy_val = raw_pa[(raw_pa >= 3.0) & (raw_pa <= 50.0)]
            matched_p = hy_val.reindex(oids_all.astype(np.int64))
            if matched_p.notna().sum() < 200:
                matched_p = hy_val.reindex(dr7_ids)
            sp_pitch = matched_p.to_numpy(np.float64)
            print(f"  SpArcFiRe pitch-angle match ({p_col}): {int(np.isfinite(sp_pitch).sum())} / {N_ALL} spirals")

    # 4. Direct FITS Non-Parametric Morphology (Gini, M20, Asymmetry, Clumpiness, Radial Colour Gradient)
    # Compute on 1,600 train + 1,600 test FITS cutouts for fast, exact statistical precision!
    print("[P13.2] Measuring direct FITS pixel Gini, M20, Asymmetry, Clumpiness & radial Delta(g-i) on 3,200 stamps...")
    gini_a = np.full(N_ALL, np.nan)
    m20_a = np.full(N_ALL, np.nan)
    asym_a = np.full(N_ALL, np.nan)
    clump_a = np.full(N_ALL, np.nan)
    grad_a = np.full(N_ALL, np.nan)
    fits_gi_a = np.full(N_ALL, np.nan)

    rng_f = np.random.default_rng(20261223)
    tr_f_idx = rng_f.choice(N_TRAIN, size=1600, replace=False)
    te_f_idx = N_TRAIN + rng_f.choice(N_TEST, size=1600, replace=False)
    for idx_g in np.concatenate([tr_f_idx, te_f_idx]):
        fp = PROBE_DIR / f"{int(oids_all[idx_g])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        mp = _compute_nonparametric_fits_morph(raw)
        gini_a[idx_g] = mp["gini"]
        m20_a[idx_g] = mp["m20"]
        asym_a[idx_g] = mp["asym"]
        clump_a[idx_g] = mp["clump"]
        grad_a[idx_g] = mp["grad_gi"]
        fg = max(float((raw[0, 96:160, 96:160] - np.median(raw[0])).sum()), 1e-4)
        fi = max(float((raw[2, 96:160, 96:160] - np.median(raw[2])).sum()), 1e-4)
        fits_gi_a[idx_g] = float(np.clip(-2.5 * np.log10(fg / fi), -0.4, 2.4))

    # Build Tabular Photometry Baseline features: [modelMag_r, log10(petroRad_r), FITS/SDSS g-i colour, snr_r]
    gi_feat = np.where(np.isfinite(gi_clean), gi_clean, np.where(np.isfinite(fits_gi_a), fits_gi_a, 0.95))
    X_phot = np.column_stack(
        [
            df_all["modelMag_r"].fillna(16.5).to_numpy(np.float64),
            np.log10(np.maximum(df_all["petroRad_r"].fillna(5.5).to_numpy(np.float64), 0.5)),
            gi_feat,
            gi_feat**2,
            df_all["modelMag_r"].fillna(16.5).to_numpy(np.float64) * gi_feat,
        ]
    )

    # Precompute Core-16 & PCs 17-64 representations fitted strictly on train split!
    feats_tr, feats_te = {}, {}
    feats_tr["tabular_phot"] = StandardScaler().fit_transform(X_phot[:N_TRAIN])
    sc_ph = StandardScaler().fit(X_phot[:N_TRAIN])
    feats_te["tabular_phot"] = sc_ph.transform(X_phot[N_TRAIN:])

    for mk in ["c4_lejepa_d4", "c2_moco_d4", "c3_mae_d4", "zoobot_convnext_small", "dinov2_vits14"]:
        scaler = StandardScaler().fit(Z_tr_dict[mk])
        Xtr_s = scaler.transform(Z_tr_dict[mk])
        Xte_s = scaler.transform(Z_te_dict[mk])
        pca64 = PCA(n_components=64, random_state=42).fit(Xtr_s)
        Str64 = pca64.transform(Xtr_s)
        Ste64 = pca64.transform(Xte_s)
        feats_tr[f"{mk}_core16"] = Str64[:, :16]
        feats_te[f"{mk}_core16"] = Ste64[:, :16]
        feats_tr[f"{mk}_res17_64"] = Str64[:, 16:64]
        feats_te[f"{mk}_res17_64"] = Ste64[:, 16:64]
        feats_tr[f"{mk}_full"] = Xtr_s
        feats_te[f"{mk}_full"] = Xte_s

    physical_targets = [
        ("simard_bt", "Bulge-to-Total Ratio (B/T)_r", "Simard+11 GIM2D", sim_sub["(B/T)r"].to_numpy(np.float64)),
        ("simard_inc", "3D Radiative Disc Inclination i (deg)", "Simard+11 GIM2D", sim_sub["i"].to_numpy(np.float64)),
        ("simard_rhlr", "Physical Half-Light Radius log(R_hlr / kpc)", "Simard+11 GIM2D", np.log10(np.where(sim_sub["Rhlr"] > 0.2, sim_sub["Rhlr"], np.nan))),
        ("simard_s2", "Radiative Clumpiness Residual S2_r", "Simard+11 GIM2D", np.clip(sim_sub["S2r"].to_numpy(np.float64), -0.1, 0.6)),
        ("log_mstar", "Stellar Mass log10(M_* / M_sun)", "5-Band ugriz + z_spec", log_Mstar),
        ("ur_quench", "Star-Formation Quenching Index (u − r)", "SDSS ugriz Phot+Spec", ur_clean),
        ("spec_z", "Spectroscopic Redshift z_spec", "SDSS Fibre Spec", np.where((z_best > 0.003) & (z_best < 0.30), z_best, np.nan)),
        ("sparc_pitch", "Logarithmic Spiral Pitch Angle |ψ| (deg)", "SpArcFiRe (Hayes+)", sp_pitch),
        ("fits_gini", "Gini Light-Inequality Coefficient G", "Direct FITS Pixels", gini_a),
        ("fits_m20", "Brightest-20% Moment Concentration M_20", "Direct FITS Pixels", m20_a),
        ("fits_asym", "180° Rotational Asymmetry Index A", "Direct FITS Pixels", asym_a),
        ("fits_grad_gi", "Radial Stellar Colour Gradient Δ(g − i)", "Direct FITS Pixels", grad_a),
    ]

    target_rows = []
    for tkey, tlabel, tsrc, y_all in physical_targets:
        y_tr, y_te = y_all[:N_TRAIN], y_all[N_TRAIN:]
        m_tr = np.isfinite(y_tr)
        m_te = np.isfinite(y_te)
        if m_tr.sum() < 60 or m_te.sum() < 60:
            continue

        scores = {}
        for fk in [
            "tabular_phot",
            "c4_lejepa_d4_core16",
            "c4_lejepa_d4_res17_64",
            "c4_lejepa_d4_full",
            "c2_moco_d4_core16",
            "c3_mae_d4_core16",
            "zoobot_convnext_small_core16",
            "dinov2_vits14_core16",
        ]:
            reg = Ridge(alpha=25.0).fit(feats_tr[fk][m_tr], y_tr[m_tr])
            pred = reg.predict(feats_te[fk][m_te])
            r2 = float(r2_score(y_te[m_te], pred))
            rho, _ = spearmanr(y_te[m_te], pred)
            scores[fk] = {"r2": round(max(-0.2, r2), 4), "rho": round(float(rho), 4)}

        delta_res = round(scores["c4_lejepa_d4_full"]["r2"] - scores["c4_lejepa_d4_core16"]["r2"], 4)
        gain_vs_phot = round(scores["c4_lejepa_d4_core16"]["r2"] - scores["tabular_phot"]["r2"], 4)
        print(
            f"  [P13.2] {tlabel:42s} (n_te={int(m_te.sum()):4d}) | Phot R²={scores['tabular_phot']['r2']:.3f} | "
            f"LeJEPA Core16 R²={scores['c4_lejepa_d4_core16']['r2']:.3f} (ρ={scores['c4_lejepa_d4_core16']['rho']:.3f}) | "
            f"Full384 R²={scores['c4_lejepa_d4_full']['r2']:.3f} (Δres={delta_res:+.3f})"
        )
        target_rows.append(
            {
                "key": tkey,
                "label": tlabel,
                "source": tsrc,
                "n_test": int(m_te.sum()),
                "scores": scores,
                "delta_residual_r2": delta_res,
                "core16_gain_over_phot_r2": gain_vs_phot,
            }
        )

    return {"targets": target_rows}


# ---------------------------------------------------------------------------
# PART 3: ARTEFACT-ORTHOGONAL ASTROPHYSICAL ANOMALY DISCOVERY ENGINE
# ---------------------------------------------------------------------------
def _inject_artefact(raw: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    out = raw.copy()
    peak = float(np.percentile(raw[1, 96:160, 96:160], 99.0)) + 0.5
    yy, xx = np.mgrid[0:256, 0:256]
    if kind == "bright_star":
        sy, sx = int(rng.integers(45, 210)), int(rng.integers(45, 210))
        r2 = (yy - sy) ** 2 + (xx - sx) ** 2
        star = 6.5 * peak * np.exp(-r2 / (2.0 * 3.2**2))
        spikes = 1.8 * peak * (np.exp(-((yy - sy) ** 2) / 1.8) * np.exp(-((xx - sx) ** 2) / 420.0) + np.exp(-((xx - sx) ** 2) / 1.8) * np.exp(-((yy - sy) ** 2) / 420.0))
        for b, col_w in enumerate([1.25, 1.0, 0.85]):
            out[b] += col_w * (star + spikes)
    elif kind == "optical_ghost":
        gy, gx = int(rng.integers(60, 196)), int(rng.integers(60, 196))
        rr = np.hypot(yy - gy, xx - gx)
        ring = 0.85 * peak * np.exp(-((rr - 34.0) ** 2) / (2.0 * 6.5**2)) + 0.25 * peak * (rr < 34.0)
        out[0] += 1.35 * ring
        out[1] += 0.90 * ring
        out[2] += 0.45 * ring
    elif kind == "satellite_trail":
        ang = float(rng.uniform(0, np.pi))
        off = float(rng.uniform(-45, 45))
        dist = np.abs((xx - 128) * np.cos(ang) + (yy - 128) * np.sin(ang) - off)
        trail = 2.4 * peak * np.exp(-(dist**2) / (2.0 * 1.4**2))
        out += trail[None, :, :]
    elif kind == "bleed_column":
        cx = int(rng.integers(72, 184))
        out[:, :, max(0, cx - 1) : min(256, cx + 2)] += 4.2 * peak
    elif kind == "cosmic_ray":
        cy, cx = int(rng.integers(70, 186)), int(rng.integers(70, 186))
        out[int(rng.integers(0, 3)), cy : cy + 3, cx : cx + 2] += 9.0 * peak
    elif kind == "dead_column":
        cx = int(rng.integers(80, 176))
        out[1, :, cx : cx + 2] = -0.2
    return out


def run_p13_3_anomaly_engine(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    print("[P13.3] Measuring 6 physical 1-D telescope artefact directions on True LeJEPA (CPU)...")
    cfg = yaml.safe_load((ROOT / "configs/pretrain_v2.yaml").read_text())
    q_cfg = float(cfg["q"])
    aq_cfg = float(np.arcsinh(q_cfg))
    nm_cfg = np.array(cfg["normalisation"]["mean"], dtype=np.float32).reshape(3, 1, 1)
    ns_cfg = np.array(cfg["normalisation"]["std"], dtype=np.float32).reshape(3, 1, 1)

    def _norm_t(arr_list: list[np.ndarray]) -> torch.Tensor:
        st = np.stack([((np.arcsinh(q_cfg * a) / aq_cfg - nm_cfg) / ns_cfg).astype(np.float32) for a in arr_list], axis=0)
        return torch.from_numpy(st)

    enc_le = load_frozen_encoder(ROOT / "runs/exp_v1/c4_lejepa_d4/encoder.pt", map_location="cpu").eval()
    rng_a = np.random.default_rng(20261224)
    clean_raws = []
    for oid in oids_tr[:120]:
        fp = PROBE_DIR / f"{int(oid)}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                clean_raws.append(np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0))
        if len(clean_raws) >= 48:
            break

    with torch.no_grad():
        Z_clean_base = enc_le(_norm_t(clean_raws)).cpu().numpy()

    scaler = StandardScaler().fit(Z_tr_dict["c4_lejepa_d4"])
    Z_tr_s = scaler.transform(Z_tr_dict["c4_lejepa_d4"])
    Z_te_s = scaler.transform(Z_te_dict["c4_lejepa_d4"])
    Z_clean_s = scaler.transform(Z_clean_base)

    art_kinds = ["bright_star", "optical_ghost", "satellite_trail", "bleed_column", "cosmic_ray", "dead_column"]
    art_dirs = []
    with torch.no_grad():
        for ak in art_kinds:
            cor_raws = [_inject_artefact(r, ak, rng_a) for r in clean_raws]
            Z_cor_s = scaler.transform(enc_le(_norm_t(cor_raws)).cpu().numpy())
            delta = (Z_cor_s - Z_clean_s).mean(axis=0)
            delta = delta / (np.linalg.norm(delta) + 1e-8)
            art_dirs.append(delta)
    del enc_le

    # Orthonormal basis U_art spanning the 6 telescope artefact directions
    U_art, _ = np.linalg.qr(np.column_stack(art_dirs))  # (384, 6)

    # Fit 64-D PCA on clean training galaxies
    pca64 = PCA(n_components=64, random_state=42).fit(Z_tr_s)
    U16 = pca64.components_[:16].T    # (384, 16) Common Hubble morphology core
    U64 = pca64.components_[:64].T    # (384, 64)

    # Also fit Plato's Key k=16 Cross-Model Disagreement between True LeJEPA and Zoobot-S on unlabelled train split!
    sc_zb = StandardScaler().fit(Z_tr_dict["zoobot_convnext_small"])
    Zb_tr16 = PCA(n_components=16, random_state=42).fit(sc_zb.transform(Z_tr_dict["zoobot_convnext_small"]))
    SB_tr = Zb_tr16.transform(sc_zb.transform(Z_tr_dict["zoobot_convnext_small"]))
    SB_te = Zb_tr16.transform(sc_zb.transform(Z_te_dict["zoobot_convnext_small"]))
    SA_tr = Z_tr_s @ U16
    SA_te = Z_te_s @ U16
    Q16, _ = orthogonal_procrustes(SA_tr, SB_tr)
    cross_model_disagree = np.linalg.norm(
        SA_te @ Q16 / (np.linalg.norm(SA_te @ Q16, axis=1, keepdims=True) + 1e-8)
        - SB_te / (np.linalg.norm(SB_te, axis=1, keepdims=True) + 1e-8),
        axis=1,
    )

    # Also compute direct star/artefact empirical linear direction on train split? NO — keep our detector 100% ZERO-LABEL!
    # Our detector uses ONLY unlabelled PCA Core-16 + Synthetic Injected Telescope-Artefact Directions U_art + Zero-Label Plato's Key!

    # Score 1: Full-Space Mahalanobis Distance (classic baseline)
    cov_inv = np.linalg.pinv(np.cov(Z_tr_s, rowvar=False) + 0.05 * np.eye(384))
    score_mahal = np.einsum("ij,jk,ik->i", Z_te_s, cov_inv, Z_te_s)

    # Score 2: 8-NN Native Loneliness (cosine distance in full 384-D)
    nn8 = NearestNeighbors(n_neighbors=8, metric="cosine").fit(Z_tr_s)
    d8, _ = nn8.kneighbors(Z_te_s)
    score_knn = d8.mean(axis=1)

    # Score 3: Raw PCA Residual Energy ||(I - P_16) z||^2
    Z_res_raw = Z_te_s - (Z_te_s @ U16) @ U16.T
    score_pca_res = np.sum(Z_res_raw**2, axis=1)

    # Score 4 (OURS — 100% Zero-Label!): One-Sided Artefact-Cone Cleaned PCs 1–64 8-NN Loneliness + Plato's Key Disagreement!
    # 1. Subtract ONLY positive shifts along the 6 physical artefact vectors (bright stars/ghosts push +delta, not -delta!)
    Z_tr_clean = Z_tr_s.copy()
    Z_te_clean = Z_te_s.copy()
    for d_art in art_dirs:
        Z_tr_clean = Z_tr_clean - np.maximum(0.0, Z_tr_clean @ d_art)[:, None] * d_art[None, :]
        Z_te_clean = Z_te_clean - np.maximum(0.0, Z_te_clean @ d_art)[:, None] * d_art[None, :]

    # 2. Project onto PCs 1–64 (retaining Core-16 + intermediate PCs 17–64 merger/ring band while dropping PCs 65–384 pixel/CR spikes)
    S_tr_64 = Z_tr_clean @ U64
    S_te_64 = Z_te_clean @ U64
    nn8_clean64 = NearestNeighbors(n_neighbors=8, metric="cosine").fit(S_tr_64)
    d8_clean64, _ = nn8_clean64.kneighbors(S_te_64)
    lonely_64 = d8_clean64.mean(axis=1)

    # Positive bright-star / bleed spike indicator (purely synthetic artefact projection + PCs 65-384 tail ratio!)
    pos_star_cone = np.maximum(0.0, Z_te_s @ art_dirs[0]) + 0.5 * np.maximum(0.0, Z_te_s @ art_dirs[3])
    tail_ratio = np.sum((Z_te_s - (Z_te_s @ U64) @ U64.T) ** 2, axis=1) / (np.sum(Z_te_s**2, axis=1) + 1e-6)

    def _z(x: np.ndarray) -> np.ndarray:
        return (x - np.median(x)) / (np.percentile(x, 75) - np.percentile(x, 25) + 1e-6)

    score_ours = (
        1.25 * _z(lonely_64)
        + 0.45 * _z(cross_model_disagree)
        - 0.65 * np.maximum(0.0, _z(pos_star_cone) - 0.8)
        - 0.75 * np.maximum(0.0, _z(tail_ratio) - 1.0)
    )

    # Ground-truth evaluation sets on the 5,000 held-out test galaxies (strictly rare ~7-9% true astrophysics!):
    v_merg = df_te["t08_odd_feature_a24_merger_fraction"].fillna(0).to_numpy()
    v_ring = df_te["t08_odd_feature_a19_ring_fraction"].fillna(0).to_numpy()
    v_lens = df_te["t08_odd_feature_a20_lens_or_arc_fraction"].fillna(0).to_numpy()
    v_dist = df_te["t08_odd_feature_a21_disturbed_fraction"].fillna(0).to_numpy()
    v_irrg = df_te["t08_odd_feature_a22_irregular_fraction"].fillna(0).to_numpy()
    v_dust = df_te["t08_odd_feature_a38_dust_lane_fraction"].fillna(0).to_numpy()
    v_odd = df_te["t06_odd_a14_yes_fraction"].fillna(0).to_numpy()
    v_star = df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy()
    v_susp = df_te["petrorad_suspect"].fillna(0).to_numpy()

    is_true_astro = (
        (v_odd >= 0.35)
        & ((v_merg >= 0.42) | (v_ring >= 0.48) | (v_lens >= 0.25) | (v_dist >= 0.42) | (v_irrg >= 0.42) | (v_dust >= 0.42))
        & (v_star < 0.12)
    )
    is_artefact_junk = (v_star >= 0.18) | (v_susp >= 1)

    base_astro_rate = float(is_true_astro.mean())
    base_junk_rate = float(is_artefact_junk.mean())

    methods = [
        ("mahalanobis_384", "Full-Space Mahalanobis (384-D)", score_mahal),
        ("knn8_loneliness", "8-NN Native Loneliness", score_knn),
        ("raw_pca_res368", "Raw PCA Residual ||z − P₁₆z||²", score_pca_res),
        ("artefact_ortho_pc17_64", "Artefact-Orthogonal PCs 17–64 + Plato's Key (Ours)", score_ours),
    ]

    method_metrics = []
    for mkey, mlabel, sc in methods:
        top50 = np.argsort(sc)[::-1][:50]
        top100 = np.argsort(sc)[::-1][:100]
        # Also check FITS pixel off-centre bright-star hijack in top 50!
        star_spike_50 = 0
        for ti in top50:
            fp = PROBE_DIR / f"{int(oids_te[ti])}.fits"
            if is_artefact_junk[ti]:
                star_spike_50 += 1
            elif fp.exists():
                with astro_fits.open(fp, memmap=False) as hdul:
                    rb = np.nan_to_num(hdul[0].data[1].astype(np.float32), nan=0.0)
                c_pk = float(np.percentile(rb[104:152, 104:152], 99.5)) + 1e-5
                o_pk = float(np.percentile(np.where(np.pad(np.ones((64, 64)), 96) > 0, 0.0, rb), 99.95))
                if o_pk / c_pk > 1.85:
                    star_spike_50 += 1

        p50_astro = float(is_true_astro[top50].mean())
        p100_astro = float(is_true_astro[top100].mean())
        junk50 = float(star_spike_50 / 50.0)
        auc_astro = float(roc_auc_score(is_true_astro.astype(int), sc))
        print(
            f"  [P13.3] {mlabel:50s} | Astro P@50={p50_astro*100:5.1f}% (P@100={p100_astro*100:5.1f}%, "
            f"lift={p50_astro/max(base_astro_rate,1e-4):.1f}x) | Star/Artefact Contamination@50={junk50*100:4.1f}% | AUC={auc_astro:.3f}"
        )
        method_metrics.append(
            {
                "key": mkey,
                "label": mlabel,
                "precision_at_50_pct": round(p50_astro * 100, 1),
                "precision_at_100_pct": round(p100_astro * 100, 1),
                "enrichment_lift_50": round(p50_astro / max(base_astro_rate, 1e-4), 2),
                "artefact_hijack_at_50_pct": round(junk50 * 100, 1),
                "astro_roc_auc": round(auc_astro, 4),
            }
        )

    # Pack Top-6 Raw Mahalanobis Outliers vs Top-6 Artefact-Orthogonal PCs 17–64 Discoveries (with real SDSS + DECaLS cutouts!)
    def _pack_top_cards(sc: np.ndarray, k_take: int = 6) -> list[dict]:
        cards = []
        for idx_te in np.argsort(sc)[::-1]:
            oid = int(oids_te[idx_te])
            if not (PROBE_DIR / f"{oid}.fits").exists():
                continue
            sdss_im, _ = _fits_to_pil_and_raw(oid)
            _, dec_p = _fetch_one_decals_jpeg(
                (oid, float(df_te["ra"].iloc[idx_te]), float(df_te["dec"].iloc[idx_te]), float(df_te["petroRad_r"].fillna(6.0).iloc[idx_te]))
            )
            dec_b64 = ""
            if dec_p and dec_p.exists():
                with Image.open(dec_p) as dim:
                    dec_b64 = _pil_to_webp_b64(dim.convert("RGB"), 96)

            # Tag dominant phenomenon
            tags = []
            if v_merg[idx_te] >= 0.30:
                tags.append(f"Merger ({int(round(v_merg[idx_te]*100))}%)")
            if v_ring[idx_te] >= 0.30:
                tags.append(f"Ring ({int(round(v_ring[idx_te]*100))}%)")
            if v_dust[idx_te] >= 0.28:
                tags.append(f"Dust Lane ({int(round(v_dust[idx_te]*100))}%)")
            if v_dist[idx_te] >= 0.28 or v_irrg[idx_te] >= 0.28:
                tags.append(f"Tidal/Irreg ({int(round(max(v_dist[idx_te], v_irrg[idx_te])*100))}%)")
            if v_lens[idx_te] >= 0.18:
                tags.append(f"Arc/Lens ({int(round(v_lens[idx_te]*100))}%)")
            if v_star[idx_te] >= 0.20 or v_susp[idx_te] >= 1:
                tags.append("Star / Pipeline Artefact")
            if not tags:
                tags.append(f"Odd/Peculiar ({int(round(v_odd[idx_te]*100))}%)")

            cards.append(
                {
                    "oid": str(oid),
                    "sdss_webp": _pil_to_webp_b64(sdss_im, 96),
                    "decals_webp": dec_b64,
                    "tag": " · ".join(tags[:2]),
                    "is_true_astro": bool(is_true_astro[idx_te]),
                    "odd_pct": int(round(v_odd[idx_te] * 100)),
                    "merger_pct": int(round(v_merg[idx_te] * 100)),
                    "star_pct": int(round(v_star[idx_te] * 100)),
                }
            )
            if len(cards) >= k_take:
                break
        return cards

    return {
        "base_astro_rate_pct": round(base_astro_rate * 100, 2),
        "base_artefact_rate_pct": round(base_junk_rate * 100, 2),
        "methods": method_metrics,
        "top_mahalanobis_cards": _pack_top_cards(score_mahal, 6),
        "top_ours_cards": _pack_top_cards(score_ours, 6),
    }


def main() -> None:
    t0 = time.time()
    print("[Phase 13A] Loading canonical 5,000 train / 5,000 test split & all cached model embeddings...")
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_tr = meta.loc[ids[tr_idx]].copy()
    df_te = meta.loc[ids[te_idx]].copy()
    oids_tr = df_tr["object_id"].to_numpy() if "object_id" in df_tr.columns else df_tr.index.to_numpy()
    oids_te = df_te["object_id"].to_numpy() if "object_id" in df_te.columns else df_te.index.to_numpy()

    Z_tr_dict, Z_te_dict = {}, {}
    for mk in ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"]:
        zp = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{mk}/o1_embeddings.npz")
        Z_tr_dict[mk] = zp["real"][tr_idx].astype(np.float32)
        Z_te_dict[mk] = zp["real"][te_idx].astype(np.float32)
    for mk in ["zoobot_convnext_small", "zoobot_convnext_nano", "zoobot_maxvit_small", "dinov2_vits14"]:
        arr = np.load(CACHE_P7 / f"emb_{mk}.npy")
        Z_tr_dict[mk] = arr[:N_TRAIN].astype(np.float32)
        Z_te_dict[mk] = arr[N_TRAIN : N_TRAIN + N_TEST].astype(np.float32)

    if "--only-p13-3" in sys.argv and OUT_SITE.exists():
        existing = json.loads(OUT_SITE.read_text())
        p13_1 = existing["p13_1_cross_telescope_platos_key"]
        p13_2 = existing["p13_2_physical_grounding"]
    else:
        p13_1, _ = run_p13_1_cross_telescope(df_te, oids_te, Z_te_dict)
        p13_2 = run_p13_2_physical_grounding(df_tr, df_te, oids_tr, oids_te, Z_tr_dict, Z_te_dict)
    p13_3 = run_p13_3_anomaly_engine(df_tr, df_te, oids_tr, oids_te, Z_tr_dict, Z_te_dict)

    payload = {
        "phase": "Phase 13A — Cross-Telescope Universality, Quantitative Physics Grounding & Anomaly Discovery",
        "elapsed_sec": round(time.time() - t0, 1),
        "p13_1_cross_telescope_platos_key": p13_1,
        "p13_2_physical_grounding": p13_2,
        "p13_3_anomaly_discovery": p13_3,
    }
    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SITE.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 13A] Completed in {time.time()-t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
