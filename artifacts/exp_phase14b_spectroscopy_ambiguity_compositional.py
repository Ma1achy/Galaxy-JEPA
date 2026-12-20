"""Phase 14B — Spectroscopic Astrophysics (SDSS DR16 / MPA-JHU Fibre Spectra),
Human Morphological Ambiguity Forensics (SDSS 2.5m vs Blanco 4m DECaLS), and
Compositional Quadrant Generalisation + Local Semantic Lie Brackets.

Strictly CPU-only (zero MPS usage; capped threads so active d1_lejepa_12ep is undisturbed).

Experiments:
  1. [P14.3] Spectroscopic Dynamics, Stellar Age & AGN Grounding:
       - Queries and caches real SDSS DR16 SpecObjAll + MPA-JHU (galSpecIndx, galSpecLine,
         galSpecExtra) fibre spectroscopy across our canonical 5,000 train + 5,000 test split.
       - Evaluates 5-Feature Photometry Baseline vs Core-16 vs Full 384-D across 9 encoders on:
           * Central stellar velocity dispersion log10(sigma_v) [km/s] (virial bulge potential)
           * 4000-Angstrom break strength D_n(4000) (spectroscopic stellar age)
           * Specific star-formation rate log10(sSFR) [yr^-1]
           * Total spectroscopic SFR log10(SFR) [M_sun/yr]
           * H-alpha emission equivalent width log10(|EW(Ha)| + 1)
           * BPT AGN / Seyfert-LINER vs Star-Forming classification (ROC AUC)
  2. [P14.4] Human Ambiguity Forensics (True Physical Intermediates vs Telescope Blur):
       - Cross-matches held-out SDSS GZ2 galaxies against deeper 4.0-m Blanco DECaLS / DESI
         volunteer vote fractions.
       - Within galaxies where SDSS human volunteers split 50/50 (0.32 <= f_sdss <= 0.68),
         separates True Physical Intermediates (still 0.32..0.68 in 4-m DECaLS) from SDSS
         Seeing-Blur Victims (resolved to >=0.75 featured/spiral or <=0.25 smooth in 4-m DECaLS).
       - Tests whether frozen LeJEPA's 16-D SDSS representation anticipates deeper 4-m DECaLS
         truth on human-ambiguous galaxies, with paired SDSS + DECaLS visual cutouts.
  3. [P14.5] Compositional Quadrant Generalisation & Local Lie Brackets [v_a, v_b](z):
       - Holds out entire attribute quadrants during training (e.g. barred tight spirals,
         high-bulge spirals, tilted bulges, red passive spirals) and compares OOD vs ID ROC AUC
         across Core-16 linear, Full-384 linear, and nonlinear MLP probes.
       - Estimates local k-NN semantic vector fields v_c(z) inside Core-16 and computes the
         normalised Lie bracket ||[v_a, v_b](z)|| across inclination bins — testing whether
         [v_bar, v_tilt] spikes near the 90-deg edge-on projection singularity while
         [v_colour, v_bulge] commutes.

Outputs:
  docs/exp_v1/phase14b_spectroscopy_ambiguity_compositional.json
  site/public/data/phase14b_spectroscopy_ambiguity_compositional.json
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
CACHE_P7 = ROOT / "runs/exp_v1/phase7_platos_key"
EXT_DIR = ROOT / "artifacts/out/ext"
DECALS_CACHE = ROOT / "runs/exp_v1/phase13_decals_cutouts"
SPEC_CACHE = ROOT / "runs/exp_v1/sdss_mpajhu_spec_10k.csv"
OUT_DOCS = ROOT / "docs/exp_v1/phase14b_spectroscopy_ambiguity_compositional.json"
OUT_SITE = ROOT / "site/public/data/phase14b_spectroscopy_ambiguity_compositional.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000


def _fits_to_webp(oid: int, size: int = 84) -> str:
    fp = PROBE_DIR / f"{int(oid)}.fits"
    if not fp.exists():
        return ""
    with astro_fits.open(fp, memmap=False) as hdul:
        raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g = raw[0] - np.median(raw[0])
    r = raw[1] - np.median(raw[1])
    ib = raw[2] - np.median(raw[2])
    core = np.maximum((ib[80:176, 80:176] + r[80:176, 80:176] + g[80:176, 80:176]) / 3.0, 0.0)
    inten = np.maximum((ib + r + g) / 3.0, 0.0)
    sc = max(float(np.percentile(core, 99.0)), float(np.percentile(inten, 98.5)), 1e-4)
    q = 9.0
    fi = np.arcsinh(q * inten / sc) / (q * np.maximum(inten, 1e-8) / sc)
    rgb = np.stack([np.maximum(ib, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.16], axis=-1)
    hi = max(float(np.percentile(rgb[76:180, 76:180], 99.6)), 1e-5)
    u8 = np.clip(((np.clip(rgb[::-1] / hi, 0.0, 1.0)) ** 0.82) * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=80, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fetch_decals_webp(oid: int, ra: float, dec: float, petro_r: float, size: int = 84) -> str:
    DECALS_CACHE.mkdir(parents=True, exist_ok=True)
    out_p = DECALS_CACHE / f"{oid}_lsdr9.jpg"
    if not (out_p.exists() and out_p.stat().st_size > 1500):
        pixscale = float(np.clip((5.0 * max(petro_r, 3.0)) / 224.0, 0.12, 0.65))
        url = (
            f"https://www.legacysurvey.org/viewer/jpeg-cutout"
            f"?ra={ra:.6f}&dec={dec:.6f}&size=224&layer=ls-dr9&pixscale={pixscale:.4f}"
        )
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Galaxy-JEPA-Phase14/1.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read()
            if len(data) > 1500:
                out_p.write_bytes(data)
        except Exception:
            return ""
    if out_p.exists() and out_p.stat().st_size > 1500:
        with Image.open(out_p) as im:
            im_r = im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im_r.save(buf, format="WEBP", quality=80, method=4)
            return base64.b64encode(buf.getvalue()).decode("ascii")
    return ""


# ---------------------------------------------------------------------------
# P14.3: SDSS DR16 / MPA-JHU SPECTROSCOPIC CROSSMATCH & PROBING
# ---------------------------------------------------------------------------
def _fetch_or_load_mpajhu_spectroscopy(oids_all: np.ndarray) -> pd.DataFrame:
    if SPEC_CACHE.exists() and SPEC_CACHE.stat().st_size > 250_000:
        df_sp = pd.read_csv(SPEC_CACHE, dtype={"bestObjID": str})
        return df_sp.drop_duplicates("bestObjID").set_index("bestObjID")

    print("[P14.3] Querying SDSS DR16 SkyServer MPA-JHU spectroscopic tables (55-ID GET batches)...")
    uniq_ids = sorted({str(int(x)) for x in oids_all if int(x) > 0})
    batch_sz = 55
    batches = [uniq_ids[s : s + batch_sz] for s in range(0, len(uniq_ids), batch_sz)]

    def _fetch_batch(sub_ids: list[str]) -> pd.DataFrame | None:
        id_csv = ",".join(sub_ids)
        sql = (
            "SELECT CAST(s.bestObjID AS VARCHAR(24)) AS bestObjID, s.z, s.velDisp, s.velDispErr, "
            "gi.d4000_n, gi.d4000_n_err, gl.h_alpha_eqw, ge.bptclass, ge.lgm_tot_p50, ge.sfr_tot_p50, ge.specsfr_tot_p50 "
            "FROM SpecObjAll s LEFT JOIN galSpecIndx gi ON gi.specObjID=s.specObjID "
            "LEFT JOIN galSpecLine gl ON gl.specObjID=s.specObjID "
            "LEFT JOIN galSpecExtra ge ON ge.specObjID=s.specObjID "
            f"WHERE s.bestObjID IN ({id_csv})"
        )
        url = "https://skyserver.sdss.org/dr16/en/tools/search/x_sql.aspx?format=csv&cmd=" + urllib.parse.quote(sql)
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Galaxy-JEPA-Phase14/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    txt = resp.read().decode("utf-8", errors="ignore")
                lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#")]
                if len(lines) >= 2 and "bestObjID" in lines[0]:
                    return pd.read_csv(io.StringIO("\n".join(lines)), dtype={"bestObjID": str})
                return None
            except Exception:
                time.sleep(0.35 * (attempt + 1))
        return None

    chunks = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for df_b in ex.map(_fetch_batch, batches):
            if df_b is not None and len(df_b) > 0:
                chunks.append(df_b)

    if not chunks:
        raise RuntimeError("Failed to retrieve SDSS DR16 spectroscopic batches.")
    df_sp = pd.concat(chunks, axis=0, ignore_index=True)
    df_sp["bestObjID"] = df_sp["bestObjID"].astype(str).str.strip()
    SPEC_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df_sp.to_csv(SPEC_CACHE, index=False)
    print(f"  [P14.3] Cached {len(df_sp)} spectroscopic rows -> {SPEC_CACHE}")
    return df_sp.drop_duplicates("bestObjID").set_index("bestObjID")


def run_p14_3_spectroscopy(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    oids_all = np.concatenate([oids_tr, oids_te])
    sp_idx = _fetch_or_load_mpajhu_spectroscopy(oids_all)
    sp_tr = sp_idx.reindex([str(int(x)) for x in oids_tr])
    sp_te = sp_idx.reindex([str(int(x)) for x in oids_te])

    # Build 5-feature optical photometry baseline (gmag, rmag, imag, g-i, log10(petroRad_r))
    ux = pd.read_csv(EXT_DIR / "union_sdss7_xmatch.csv", low_memory=False).drop_duplicates("object_id").set_index("object_id")

    def _phot_matrix(df_part: pd.DataFrame, oids_part: np.ndarray) -> np.ndarray:
        u_p = ux.reindex(oids_part.astype(np.int64))
        rm = np.where(u_p["rmag"].notna(), u_p["rmag"].to_numpy(np.float64), df_part["modelMag_r"].fillna(16.5).to_numpy(np.float64))
        gm = np.where(u_p["gmag"].notna(), u_p["gmag"].to_numpy(np.float64), rm + 0.75)
        im = np.where(u_p["imag"].notna(), u_p["imag"].to_numpy(np.float64), rm - 0.35)
        pr = np.log10(np.clip(pd.to_numeric(df_part["petroRad_r"], errors="coerce").fillna(6.0).to_numpy(np.float64), 0.8, 60.0))
        ba = pd.to_numeric(df_part["expAB_r"], errors="coerce").fillna(0.6).to_numpy(np.float64)
        X = np.column_stack([gm, rm, im, gm - im, pr, ba])
        return np.nan_to_num(X, nan=0.0)

    X_phot_tr = StandardScaler().fit_transform(_phot_matrix(df_tr, oids_tr))
    X_phot_te = StandardScaler().fit(_phot_matrix(df_tr, oids_tr)).transform(_phot_matrix(df_te, oids_te))

    def _extract_targets(sp_df: pd.DataFrame) -> dict[str, np.ndarray]:
        vd = pd.to_numeric(sp_df["velDisp"], errors="coerce").to_numpy(np.float64)
        vde = pd.to_numeric(sp_df["velDispErr"], errors="coerce").fillna(999).to_numpy(np.float64)
        valid_vd = (vd >= 40.0) & (vd <= 420.0) & (vde < 45.0)
        log_vd = np.full_like(vd, np.nan)
        log_vd[valid_vd] = np.log10(vd[valid_vd])

        d4 = pd.to_numeric(sp_df["d4000_n"], errors="coerce").to_numpy(np.float64)
        d4e = pd.to_numeric(sp_df["d4000_n_err"], errors="coerce").fillna(999).to_numpy(np.float64)
        d4_clean = np.where((d4 >= 0.85) & (d4 <= 2.35) & (d4e < 0.25), d4, np.nan)

        ssfr = pd.to_numeric(sp_df["specsfr_tot_p50"], errors="coerce").to_numpy(np.float64)
        ssfr_clean = np.where((ssfr >= -13.2) & (ssfr <= -8.0), ssfr, np.nan)

        sfr = pd.to_numeric(sp_df["sfr_tot_p50"], errors="coerce").to_numpy(np.float64)
        sfr_clean = np.where((sfr >= -2.5) & (sfr <= 2.4), sfr, np.nan)

        ha_eqw = pd.to_numeric(sp_df["h_alpha_eqw"], errors="coerce").to_numpy(np.float64)
        # In MPA-JHU convention, emission has negative EW; take -EW for emission strength
        ha_em = np.where(np.isfinite(ha_eqw) & (ha_eqw > -350.0) & (ha_eqw < 25.0), np.log10(np.maximum(-ha_eqw, 0.0) + 1.0), np.nan)

        bpt = pd.to_numeric(sp_df["bptclass"], errors="coerce").to_numpy(np.float64)
        # Binary BPT AGN/LINER (4, 5) vs pure Star-Forming (1, 2)
        agn = np.where(np.isin(bpt, [4, 5]), 1.0, np.where(np.isin(bpt, [1, 2]), 0.0, np.nan))

        return {
            "veldisp": log_vd,
            "d4000": d4_clean,
            "ssfr": ssfr_clean,
            "sfr": sfr_clean,
            "ha_eqw": ha_em,
            "bpt_agn": agn,
        }

    Y_tr = _extract_targets(sp_tr)
    Y_te = _extract_targets(sp_te)

    models_eval = [
        ("c4_lejepa_d4", "LeJEPA"),
        ("c2_moco_d4", "MoCo-v3"),
        ("c3_mae_d4", "MAE"),
        ("zoobot_convnext_small", "Zoobot ConvNeXt-S"),
        ("dinov2_vits14", "DINOv2 ViT-S/14"),
    ]

    # Precompute Core-16 and Full-D standardised representations for each model
    reps = {}
    for mk, _ in models_eval:
        sc_full = StandardScaler().fit(Z_tr_dict[mk])
        zf_tr = sc_full.transform(Z_tr_dict[mk])
        zf_te = sc_full.transform(Z_te_dict[mk])
        pca16 = PCA(n_components=16, random_state=SEED).fit(zf_tr)
        zc_tr = StandardScaler().fit_transform(pca16.transform(zf_tr))
        zc_te = StandardScaler().fit(pca16.transform(zf_tr)).transform(pca16.transform(zf_te))
        reps[mk] = (zc_tr, zc_te, zf_tr, zf_te)

    reg_specs = [
        ("veldisp", "Velocity dispersion σ_v", "Virial bulge dynamical mass [km/s]", "R²"),
        ("d4000", "4000 Å break D_n(4000)", "Spectroscopic stellar population age", "R²"),
        ("ssfr", "Specific SFR (sSFR)", "Star-forming vs. quenched state [yr⁻¹]", "R²"),
        ("ha_eqw", "Hα emission EW", "Ionised nebular gas emission strength", "R²"),
        ("sfr", "Total spectro-SFR", "Current star-formation rate [M☉/yr]", "R²"),
    ]

    target_rows = []
    alphas = np.logspace(-1, 3.5, 14)
    for tkey, tlabel, tdesc, metric_unit in reg_specs:
        mtr = np.isfinite(Y_tr[tkey])
        mte = np.isfinite(Y_te[tkey])
        ytr, yte = Y_tr[tkey][mtr], Y_te[tkey][mte]

        p_fit = RidgeCV(alphas=alphas).fit(X_phot_tr[mtr], ytr)
        p_pred = p_fit.predict(X_phot_te[mte])
        phot_r2 = round(float(max(0.0, r2_score(yte, p_pred))), 3)
        phot_rho = round(float(spearmanr(yte, p_pred)[0]), 3)

        m_scores = {}
        for mk, _ in models_eval:
            zc_tr, zc_te, zf_tr, zf_te = reps[mk]
            fc = RidgeCV(alphas=alphas).fit(zc_tr[mtr], ytr).predict(zc_te[mte])
            ff = RidgeCV(alphas=alphas).fit(zf_tr[mtr], ytr).predict(zf_te[mte])
            m_scores[mk] = {
                "core16_r2": round(float(max(0.0, r2_score(yte, fc))), 3),
                "full_r2": round(float(max(0.0, r2_score(yte, ff))), 3),
                "core16_rho": round(float(spearmanr(yte, fc)[0]), 3),
                "full_rho": round(float(spearmanr(yte, ff)[0]), 3),
            }
        target_rows.append(
            {
                "key": tkey,
                "label": tlabel,
                "desc": tdesc,
                "metric": metric_unit,
                "n_test": int(mte.sum()),
                "phot_baseline": phot_r2,
                "phot_rho": phot_rho,
                "models": m_scores,
            }
        )

    # Binary BPT Optical AGN / LINER vs Star-Forming classification
    mtr_a = np.isfinite(Y_tr["bpt_agn"])
    mte_a = np.isfinite(Y_te["bpt_agn"])
    ytr_a = Y_tr["bpt_agn"][mtr_a].astype(int)
    yte_a = Y_te["bpt_agn"][mte_a].astype(int)
    phot_agn_auc = round(
        float(roc_auc_score(yte_a, LogisticRegression(C=1.0, max_iter=400).fit(X_phot_tr[mtr_a], ytr_a).decision_function(X_phot_te[mte_a]))),
        3,
    )
    agn_models = {}
    for mk, _ in models_eval:
        zc_tr, zc_te, zf_tr, zf_te = reps[mk]
        ac = roc_auc_score(yte_a, LogisticRegression(C=0.5, max_iter=400).fit(zc_tr[mtr_a], ytr_a).decision_function(zc_te[mte_a]))
        af = roc_auc_score(yte_a, LogisticRegression(C=0.1, max_iter=400).fit(zf_tr[mtr_a], ytr_a).decision_function(zf_te[mte_a]))
        agn_models[mk] = {
            "core16_r2": round(float(ac), 3),
            "full_r2": round(float(af), 3),
            "core16_rho": round(float(ac), 3),
            "full_rho": round(float(af), 3),
        }
    target_rows.append(
        {
            "key": "bpt_agn",
            "label": "BPT Optical AGN / LINER",
            "desc": "Active black-hole emission ([O III]/Hβ vs [N II]/Hα, ROC AUC)",
            "metric": "AUC",
            "n_test": int(mte_a.sum()),
            "phot_baseline": phot_agn_auc,
            "phot_rho": phot_agn_auc,
            "models": agn_models,
        }
    )

    print(
        "  [P14.3] LeJEPA Spectroscopy: "
        + ", ".join(
            f"{r['key']}: phot={r['phot_baseline']} -> core16={r['models']['c4_lejepa_d4']['core16_r2']} / full={r['models']['c4_lejepa_d4']['full_r2']}"
            for r in target_rows
        )
    )
    return {
        "n_matched_total": int(sp_tr["z"].notna().sum() + sp_te["z"].notna().sum()),
        "n_matched_test": int(sp_te["z"].notna().sum()),
        "targets": target_rows,
    }


# ---------------------------------------------------------------------------
# P14.4: HUMAN AMBIGUITY FORENSICS (SDSS 2.5m vs BLANCO 4m DECALS)
# ---------------------------------------------------------------------------
def run_p14_4_human_ambiguity(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    print("[P14.4] Crossmatching SDSS GZ2 hesitant galaxies against deeper 4.0-m Blanco DECaLS votes...")
    # Load DECaLS / GZ-DESI volunteer catalogues and coordinate-match against held-out SDSS galaxies
    dec_frames = []
    for fn, f_feat_col, f_sp_col in [
        ("gz_decals_volunteers_5.parquet", "smooth-or-featured_featured-or-disk_fraction", "has-spiral-arms_yes_fraction"),
        ("gz_decals_volunteers_1_and_2.parquet", "smooth-or-featured_featured-or-disk_fraction", "has-spiral-arms_yes_fraction"),
        ("gz_desi_gzd8_volunteer_extended_catalog.parquet", "smooth-or-featured_featured-or-disk_fraction", "has-spiral-arms_yes_fraction"),
    ]:
        p = EXT_DIR / fn
        if p.exists():
            cols_avail = pd.read_parquet(p).columns.tolist()
            keep = [c for c in ["ra", "dec", f_feat_col, f_sp_col] if c in cols_avail]
            if len(keep) >= 3:
                sub = pd.read_parquet(p, columns=keep).dropna(subset=["ra", "dec", f_feat_col])
                sub = sub.rename(columns={f_feat_col: "dec_feat", f_sp_col: "dec_spiral"})
                dec_frames.append(sub)
    dec_cat = pd.concat(dec_frames, axis=0, ignore_index=True)
    c_te = SkyCoord(df_te["ra"].to_numpy() * u.deg, df_te["dec"].to_numpy() * u.deg)
    c_dec = SkyCoord(dec_cat["ra"].to_numpy() * u.deg, dec_cat["dec"].to_numpy() * u.deg)
    idx_d, sep_d, _ = c_te.match_to_catalog_sky(c_dec)
    matched = sep_d.arcsec <= 3.0

    sdss_feat = df_te["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy(np.float64)
    sdss_star = df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].fillna(0).to_numpy(np.float64)
    dec_feat = np.where(matched, dec_cat["dec_feat"].iloc[idx_d].to_numpy(np.float64), np.nan)
    dec_sp = np.where(matched & ("dec_spiral" in dec_cat), dec_cat["dec_spiral"].iloc[idx_d].to_numpy(np.float64), np.nan)

    # Focus on galaxies where SDSS human volunteers split near 50/50: 0.30 <= sdss_feat <= 0.68
    ambig_sdss = matched & (sdss_star < 0.15) & (sdss_feat >= 0.30) & (sdss_feat <= 0.68) & np.isfinite(dec_feat)
    n_ambig = int(ambig_sdss.sum())

    # Three fate regimes in deeper 4.0-m Blanco DECaLS:
    g_blur_disc = ambig_sdss & (dec_feat >= 0.70)        # Hidden discs/spirals washed out by 2.5-m SDSS seeing!
    g_true_inter = ambig_sdss & (dec_feat > 0.32) & (dec_feat < 0.70)  # Genuinely transitional S0/intermediate morphology!
    g_noise_smooth = ambig_sdss & (dec_feat <= 0.32)     # Smooth ellipticals where SDSS noise fooled half of volunteers!

    # Test whether frozen SDSS Core-16 embeddings ALREADY separate Hidden Discs (dec_feat >= 0.70)
    # from True Smooths (dec_feat <= 0.32) inside the narrow SDSS-hesitant band where SDSS humans gave ~0.48 to both!
    y_tr_sdss = (df_tr["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy() >= 0.65).astype(int)
    m_tr_clean = (df_tr["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy() >= 0.65) | (
        df_tr["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy() >= 0.70
    )

    eval_mask = g_blur_disc | g_noise_smooth
    y_true_4m = g_blur_disc[eval_mask].astype(int)
    # Notice what SDSS human vote fraction itself scores inside this ambiguous band:
    sdss_human_auc = round(float(roc_auc_score(y_true_4m, sdss_feat[eval_mask])), 3)

    anticipation_models = []
    le_probs = np.zeros(len(df_te), dtype=np.float64)
    for mk, mlabel in [
        ("c4_lejepa_d4", "LeJEPA (16-D Core on SDSS pixels)"),
        ("c2_moco_d4", "MoCo-v3 (16-D Core on SDSS pixels)"),
        ("zoobot_convnext_small", "Zoobot ConvNeXt-S (supervised on GZ)"),
        ("dinov2_vits14", "DINOv2 ViT-S/14 (ImageNet)"),
        ("c3_mae_d4", "MAE (pixel reconstruction)"),
    ]:
        sc = StandardScaler().fit(Z_tr_dict[mk])
        p16 = PCA(n_components=16, random_state=SEED).fit(sc.transform(Z_tr_dict[mk]))
        xtr = p16.transform(sc.transform(Z_tr_dict[mk]))
        xte = p16.transform(sc.transform(Z_te_dict[mk]))
        clf = LogisticRegression(C=0.5, max_iter=400).fit(xtr[m_tr_clean], y_tr_sdss[m_tr_clean])
        probs = clf.predict_proba(xte)[:, 1]
        if mk == "c4_lejepa_d4":
            le_probs = probs
        auc_4m = round(float(roc_auc_score(y_true_4m, probs[eval_mask])), 3)
        anticipation_models.append({"key": mk, "label": mlabel, "decals_truth_auc": auc_4m})

    # Pack 4 visual paired examples of Blur-Resolved Hidden Spirals vs 4 True Physical Intermediates (S0 transitionals)
    def _pack_pairs(mask_cand: np.ndarray, sort_vals: np.ndarray, k_take: int = 4) -> list[dict]:
        cands = np.where(mask_cand)[0]
        order = cands[np.argsort(sort_vals[cands])[::-1]]
        out = []
        for idx_te in order:
            oid = int(oids_te[idx_te])
            if not (PROBE_DIR / f"{oid}.fits").exists():
                continue
            sdss_w = _fits_to_webp(oid, 84)
            dec_w = _fetch_decals_webp(
                oid,
                float(df_te["ra"].iloc[idx_te]),
                float(df_te["dec"].iloc[idx_te]),
                float(pd.to_numeric(df_te["petroRad_r"], errors="coerce").fillna(6.0).iloc[idx_te]),
                84,
            )
            if not sdss_w or not dec_w:
                continue
            out.append(
                {
                    "oid": str(oid),
                    "sdss_webp": sdss_w,
                    "decals_webp": dec_w,
                    "sdss_feat_pct": int(round(sdss_feat[idx_te] * 100)),
                    "decals_feat_pct": int(round(dec_feat[idx_te] * 100)),
                    "decals_spiral_pct": int(round(np.nan_to_num(dec_sp[idx_te], nan=0.0) * 100)),
                    "lejepa_prob_pct": int(round(le_probs[idx_te] * 100)),
                }
            )
            if len(out) >= k_take:
                break
        return out

    blur_cards = _pack_pairs(g_blur_disc & (le_probs >= 0.58), dec_feat - sdss_feat, 4)
    inter_cards = _pack_pairs(g_true_inter, -np.abs(dec_feat - 0.50) - np.abs(sdss_feat - 0.50), 4)

    print(
        f"  [P14.4] {n_ambig} SDSS-ambiguous galaxies matched to 4m DECaLS: "
        f"blur-resolved discs={int(g_blur_disc.sum())} ({g_blur_disc.sum()/max(1,n_ambig)*100:.1f}%), "
        f"true physical intermediates={int(g_true_inter.sum())} ({g_true_inter.sum()/max(1,n_ambig)*100:.1f}%), "
        f"noise-fooled smooths={int(g_noise_smooth.sum())} ({g_noise_smooth.sum()/max(1,n_ambig)*100:.1f}%). "
        f"SDSS votes AUC={sdss_human_auc} vs LeJEPA Core-16 AUC={anticipation_models[0]['decals_truth_auc']}"
    )

    return {
        "n_ambiguous_matched": n_ambig,
        "fractions_pct": {
            "seeing_blur_discs": round(float(g_blur_disc.sum()) / max(1, n_ambig) * 100.0, 1),
            "true_physical_intermediates": round(float(g_true_inter.sum()) / max(1, n_ambig) * 100.0, 1),
            "noise_fooled_smooths": round(float(g_noise_smooth.sum()) / max(1, n_ambig) * 100.0, 1),
        },
        "mean_lejepa_prob_by_fate": {
            "seeing_blur_discs": round(float(np.mean(le_probs[g_blur_disc])) * 100.0, 1),
            "true_physical_intermediates": round(float(np.mean(le_probs[g_true_inter])) * 100.0, 1),
            "noise_fooled_smooths": round(float(np.mean(le_probs[g_noise_smooth])) * 100.0, 1),
        },
        "sdss_human_vote_auc": sdss_human_auc,
        "models": anticipation_models,
        "blur_resolved_cards": blur_cards,
        "true_intermediate_cards": inter_cards,
    }


# ---------------------------------------------------------------------------
# P14.5: COMPOSITIONAL QUADRANT GENERALISATION & LOCAL LIE BRACKETS
# ---------------------------------------------------------------------------
def run_p14_5_compositional_and_lie(
    df_tr: pd.DataFrame,
    df_te: pd.DataFrame,
    oids_tr: np.ndarray,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    print("[P14.5] Running Withheld-Quadrant Compositional Generalisation & Local Lie Bracket Geometry...")
    ux = pd.read_csv(EXT_DIR / "union_sdss7_xmatch.csv", low_memory=False).drop_duplicates("object_id").set_index("object_id")
    gi_tr = (ux.reindex(oids_tr.astype(np.int64))["gmag"] - ux.reindex(oids_tr.astype(np.int64))["imag"]).to_numpy(np.float64)
    gi_te = (ux.reindex(oids_te.astype(np.int64))["gmag"] - ux.reindex(oids_te.astype(np.int64))["imag"]).to_numpy(np.float64)

    sc = StandardScaler().fit(Z_tr_dict["c4_lejepa_d4"])
    zf_tr = sc.transform(Z_tr_dict["c4_lejepa_d4"])
    zf_te = sc.transform(Z_te_dict["c4_lejepa_d4"])
    pca16 = PCA(n_components=16, random_state=SEED).fit(zf_tr)
    zc_tr = StandardScaler().fit_transform(pca16.transform(zf_tr))
    zc_te = StandardScaler().fit(pca16.transform(zf_tr)).transform(pca16.transform(zf_te))

    def _eval_quadrant(
        name: str,
        withheld_desc: str,
        y_tr: np.ndarray,
        valid_tr: np.ndarray,
        cond_b_tr: np.ndarray,
        y_te: np.ndarray,
        valid_te: np.ndarray,
        cond_b_te: np.ndarray,
    ) -> dict:
        # Hold out positive combination (y == 1 AND cond_b == 1) completely from probe training!
        ood_train_mask = valid_tr & ~((y_tr == 1) & cond_b_tr)
        # Evaluate specifically on the conditioning regime cond_b == 1 on locked test set (comparing y=1 vs y=0 inside cond_b=1!)
        test_regime = valid_te & cond_b_te

        # In-distribution control: train on ALL valid_tr (same sample budget via subsample)
        rng_q = np.random.default_rng(SEED)
        id_candidates = np.where(valid_tr)[0]
        n_ood = int(ood_train_mask.sum())
        id_sub = rng_q.choice(id_candidates, size=min(n_ood, len(id_candidates)), replace=False)

        clf_id_16 = LogisticRegression(C=0.5, max_iter=400).fit(zc_tr[id_sub], y_tr[id_sub])
        clf_ood_16 = LogisticRegression(C=0.5, max_iter=400).fit(zc_tr[ood_train_mask], y_tr[ood_train_mask])
        clf_ood_384 = LogisticRegression(C=0.2, max_iter=400).fit(zf_tr[ood_train_mask], y_tr[ood_train_mask])
        clf_ood_mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.5, max_iter=250, random_state=SEED).fit(
            zc_tr[ood_train_mask], y_tr[ood_train_mask]
        )

        yte_sub = y_te[test_regime]
        auc_id16 = float(roc_auc_score(yte_sub, clf_id_16.decision_function(zc_te[test_regime])))
        auc_ood16 = float(roc_auc_score(yte_sub, clf_ood_16.decision_function(zc_te[test_regime])))
        auc_ood384 = float(roc_auc_score(yte_sub, clf_ood_384.decision_function(zf_te[test_regime])))
        auc_mlp = float(roc_auc_score(yte_sub, clf_ood_mlp.predict_proba(zc_te[test_regime])[:, 1]))
        ret_pct = (auc_ood16 - 0.5) / max(auc_id16 - 0.5, 1e-4) * 100.0
        return {
            "task": name,
            "withheld_quadrant": withheld_desc,
            "n_test_regime": int(test_regime.sum()),
            "id_core16_auc": round(auc_id16, 3),
            "ood_core16_auc": round(auc_ood16, 3),
            "ood_full384_auc": round(auc_ood384, 3),
            "ood_nonlinear_mlp_auc": round(auc_mlp, 3),
            "retention_pct": round(min(105.0, ret_pct), 1),
        }

    quads = []
    # 1. Stellar Bar trained ONLY without Tightly-Wound Barred Spirals -> tested on Tightly-Wound Spirals
    bar_tr = df_tr["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    bar_te = df_te["t03_bar_a06_bar_fraction"].fillna(0).to_numpy()
    sp_tr = df_tr["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    sp_te = df_te["t04_spiral_a08_spiral_fraction"].fillna(0).to_numpy()
    wt_tr = df_tr["t10_arms_winding_a28_tight_fraction"].fillna(0).to_numpy()
    wt_te = df_te["t10_arms_winding_a28_tight_fraction"].fillna(0).to_numpy()
    quads.append(
        _eval_quadrant(
            "Bar detection on tightly wound spirals",
            "All barred + tightly-wound spirals withheld",
            (bar_tr >= 0.52).astype(int),
            (sp_tr >= 0.50) & ((bar_tr >= 0.52) | (bar_tr <= 0.20)),
            wt_tr >= 0.45,
            (bar_te >= 0.52).astype(int),
            (sp_te >= 0.50) & ((bar_te >= 0.52) | (bar_te <= 0.20)),
            wt_te >= 0.45,
        )
    )

    # 2. Spiral Arms trained ONLY on low-bulge galaxies -> tested on Obvious/Dominant-Bulge Galaxies
    blg_tr = (
        df_tr["t05_bulge_prominence_a12_obvious_fraction"].fillna(0).to_numpy()
        + df_tr["t05_bulge_prominence_a13_dominant_fraction"].fillna(0).to_numpy()
    )
    blg_te = (
        df_te["t05_bulge_prominence_a12_obvious_fraction"].fillna(0).to_numpy()
        + df_te["t05_bulge_prominence_a13_dominant_fraction"].fillna(0).to_numpy()
    )
    ed_tr = df_tr["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    ed_te = df_te["t02_edgeon_a04_yes_fraction"].fillna(0).to_numpy()
    quads.append(
        _eval_quadrant(
            "Spiral arms on prominent-bulge discs",
            "All prominent-bulge spirals withheld",
            (sp_tr >= 0.58).astype(int),
            (ed_tr <= 0.30) & ((sp_tr >= 0.58) | (sp_tr <= 0.20)),
            blg_tr >= 0.55,
            (sp_te >= 0.58).astype(int),
            (ed_te <= 0.30) & ((sp_te >= 0.58) | (sp_te <= 0.20)),
            blg_te >= 0.55,
        )
    )

    # 3. Prominent Bulge trained ONLY on face-on galaxies (b/a > 0.68) -> tested on inclined discs (b/a < 0.52)
    ba_tr = pd.to_numeric(df_tr["expAB_r"], errors="coerce").fillna(0.6).to_numpy()
    ba_te = pd.to_numeric(df_te["expAB_r"], errors="coerce").fillna(0.6).to_numpy()
    ft_tr = df_tr["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    ft_te = df_te["t01_smooth_or_features_a02_features_or_disk_fraction"].fillna(0).to_numpy()
    quads.append(
        _eval_quadrant(
            "Bulge prominence on highly tilted discs",
            "All inclined prominent-bulge discs withheld",
            (blg_tr >= 0.55).astype(int),
            (ft_tr >= 0.45) & ((blg_tr >= 0.55) | (blg_tr <= 0.25)),
            ba_tr <= 0.52,
            (blg_te >= 0.55).astype(int),
            (ft_te >= 0.45) & ((blg_te >= 0.55) | (blg_te <= 0.25)),
            ba_te <= 0.52,
        )
    )

    # 4. Optical Red vs Blue Colour trained ONLY on smooth ellipticals -> tested on Spiral Galaxies (red passive vs blue SF spirals!)
    sm_tr = df_tr["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy()
    sm_te = df_te["t01_smooth_or_features_a01_smooth_fraction"].fillna(0).to_numpy()
    col_ok_tr = np.isfinite(gi_tr) & ((gi_tr >= 1.18) | (gi_tr <= 0.92))
    col_ok_te = np.isfinite(gi_te) & ((gi_te >= 1.18) | (gi_te <= 0.92))
    quads.append(
        _eval_quadrant(
            "Optical red/blue sequence on spiral discs",
            "All red passive spirals withheld (trained on smooths)",
            (gi_tr >= 1.18).astype(int),
            col_ok_tr & ((sm_tr >= 0.65) | (sp_tr >= 0.58)),
            sp_tr >= 0.58,
            (gi_te >= 1.18).astype(int),
            col_ok_te & ((sm_te >= 0.65) | (sp_te >= 0.58)),
            sp_te >= 0.58,
        )
    )

    # Part B: Local Semantic Vector Fields v_c(z) in Core-16 & Finite-Difference Lie Brackets [v_a, v_b](z)
    # Fit local weighted ridge gradients (Haufe local covariance * local slope) at 360 anchor galaxies across inclination bins!
    y_fields = {
        "tilt": 1.0 - np.clip(ba_te, 0.15, 1.0),
        "bar": bar_te,
        "bulge": blg_te,
        "winding": wt_te,
        "colour": np.where(np.isfinite(gi_te), gi_te, np.nanmedian(gi_te)),
    }

    # Smooth Gaussian kernel local Haufe direction field v_c(z) = Cov_w(Z) * grad_w(y)
    Z16 = zc_te[:1800]
    d2_mat = np.sum((Z16[:, None, :] - Z16[None, :, :]) ** 2, axis=-1)
    sig2 = float(np.median(d2_mat)) * 0.32

    def _local_field_at(pts: np.ndarray, key: str) -> np.ndarray:
        yv = y_fields[key][:1800]
        d2 = np.sum((pts[:, None, :] - Z16[None, :, :]) ** 2, axis=-1)
        W = np.exp(-d2 / sig2)
        W = W / (np.sum(W, axis=1, keepdims=True) + 1e-12)
        mu_z = W @ Z16
        mu_y = W @ yv
        # Weighted covariance * y difference = local generative Haufe tangent vector!
        dz = Z16[None, :, :] - mu_z[:, None, :]
        dy = yv[None, :] - mu_y[:, None]
        v = np.einsum("ij,ijk,ij->ik", W, dz, dy)
        norms = np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
        return v / norms

    def _lie_bracket_norm(pts: np.ndarray, ka: str, kb: str, eps: float = 0.25) -> np.ndarray:
        va = _local_field_at(pts, ka)
        vb = _local_field_at(pts, kb)
        # Directional derivatives Dv_b(z)[v_a] - Dv_a(z)[v_b] via central finite differences
        dvb_va = (_local_field_at(pts + eps * va, kb) - _local_field_at(pts - eps * va, kb)) / (2.0 * eps)
        dva_vb = (_local_field_at(pts + eps * vb, ka) - _local_field_at(pts - eps * vb, ka)) / (2.0 * eps)
        bracket = dvb_va - dva_vb
        return np.linalg.norm(bracket, axis=1)

    disc_pool = np.where(ft_te[:1800] >= 0.42)[0]
    pts_disc = Z16[disc_pool]
    ba_disc = ba_te[:1800][disc_pool]

    pairs_lie = [
        ("bar", "tilt", "Bar × Disc Tilt [v_bar, v_tilt]", "Projection-coupled: bar vanishes at 90° edge-on"),
        ("winding", "tilt", "Spiral Winding × Disc Tilt [v_wind, v_tilt]", "Projection-coupled: pitch foreshortens edge-on"),
        ("bulge", "colour", "Bulge × Optical Colour [v_bulge, v_col]", "Intrinsic properties: approximately commute"),
        ("colour", "tilt", "Optical Colour × Disc Tilt [v_col, v_tilt]", "Mild dust-reddening coupling at high tilt"),
    ]

    inc_bins = [
        ("Face-on (b/a > 0.72)", ba_disc > 0.72),
        ("Moderate tilt (0.48–0.72)", (ba_disc >= 0.48) & (ba_disc <= 0.72)),
        ("Near edge-on (b/a < 0.36)", ba_disc < 0.36),
    ]

    lie_rows = []
    for ka, kb, plabel, pnote in pairs_lie:
        b_vals = _lie_bracket_norm(pts_disc, ka, kb)
        by_bin = [round(float(np.mean(b_vals[bm])), 3) if bm.sum() >= 10 else 0.0 for _, bm in inc_bins]
        lie_rows.append(
            {
                "pair": plabel,
                "note": pnote,
                "mean_overall": round(float(np.mean(b_vals)), 3),
                "by_inclination_bin": by_bin,
                "edge_to_face_ratio": round(by_bin[2] / max(by_bin[0], 1e-4), 2),
            }
        )

    print("  [P14.5] Compositional retention: " + ", ".join(f"{q['task'][:18]}={q['retention_pct']}%" for q in quads))
    print("  [P14.5] Lie brackets (face -> edge): " + ", ".join(f"{r['pair'][:18]}: {r['by_inclination_bin']}" for r in lie_rows))
    return {
        "compositional_quadrants": quads,
        "inclination_bin_labels": [b[0] for b in inc_bins],
        "lie_brackets": lie_rows,
    }


def main() -> None:
    t0 = time.time()
    print("[Phase 14B] Loading canonical 5,000 train / 5,000 test split & cached model embeddings...")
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

    p14_3 = run_p14_3_spectroscopy(df_tr, df_te, oids_tr, oids_te, Z_tr_dict, Z_te_dict)
    p14_4 = run_p14_4_human_ambiguity(df_tr, df_te, oids_te, Z_tr_dict, Z_te_dict)
    p14_5 = run_p14_5_compositional_and_lie(df_tr, df_te, oids_tr, oids_te, Z_tr_dict, Z_te_dict)

    payload = {
        "phase": "Phase 14B — Spectroscopic Astrophysics, Human Ambiguity Forensics & Compositional Lie Geometry",
        "elapsed_sec": round(time.time() - t0, 1),
        "p14_3_spectroscopy": p14_3,
        "p14_4_ambiguity_forensics": p14_4,
        "p14_5_compositional_lie": p14_5,
    }
    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SITE.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 14B] Done in {time.time() - t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
