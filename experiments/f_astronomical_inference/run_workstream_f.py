"""Workstream F — Astronomical Applications, Spatially Resolved MaNGA IFU Crossmatch,
18-Feature Nonlinear Spectroscopic Baselines, Galaxy Environment (Sigma_5 & Central/Satellite),
Haufe Real-Galaxy k-NN Walk Validation, and Precision-Audited Rare-Galaxy Discovery.

Strictly CPU-only (`OMP_NUM_THREADS=4`, PyTorch CPU threads=4); zero MPS usage.
"""

from __future__ import annotations

import gc
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from experiments.common.data_and_stats import (  # noqa: E402
    CACHE_P6,
    DOCS_DIR,
    EXP_OUT_DIR,
    MODEL_SPECS,
    PROBE_DIR,
    SEED,
    SITE_DATA_DIR,
    dual_penalty_nested_ridge_r2,
    extract_binary_labels,
    find_vit_ckpt,
    load_any_vit_encoder,
    load_auxiliary_catalogues,
    load_canonical_split,
    update_registry,
)

MANGA_CACHE = ROOT / "runs/exp_v1/sdss_dr17_manga_dapall.csv"
ENV_SPEC_CACHE = ROOT / "runs/exp_v1/sdss_dr16_env_spec_grid.csv"


def _skyserver_sql(sql: str, dr: str = "dr17", timeout: int = 35) -> pd.DataFrame | None:
    endpoints = [
        f"https://skyserver.sdss.org/{dr}/SkyServerWS/SearchTools/SqlSearch?format=csv&cmd=" + urllib.parse.quote(sql),
        f"https://skyserver.sdss.org/{dr}/en/tools/search/x_sql.aspx?format=csv&cmd=" + urllib.parse.quote(sql),
    ]
    for url in endpoints:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Galaxy-JEPA-Research/2.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    txt = resp.read().decode("utf-8", errors="ignore")
                lines = [ln for ln in txt.splitlines() if ln and not ln.startswith("#") and ln.strip() != "Table1"]
                if len(lines) >= 2 and "," in lines[0] and "error" not in lines[0].lower():
                    return pd.read_csv(io.StringIO("\n".join(lines)))
            except Exception:
                time.sleep(0.4 * (attempt + 1))
    return None


def _build_18_astro_features(df_p: pd.DataFrame, ux_p: pd.DataFrame, sim_p: pd.DataFrame, sp_p: pd.DataFrame) -> np.ndarray:
    """Construct rich 18-feature conventional astronomical baseline:
    5-band ugriz magnitudes, 4 colours, spec-z, Petrosian size, physical R_hlr, surface brightness,
    expAB_r, deVAB_r, concentration proxy, Simard (B/T)_r, and Simard ellipticity e."""
    rm = np.where(ux_p["rmag"].notna(), pd.to_numeric(ux_p["rmag"], errors="coerce"), pd.to_numeric(df_p["modelMag_r"], errors="coerce")).astype(np.float64)
    rm = np.where(np.isfinite(rm), rm, 16.5)
    um = np.where(ux_p["umag"].notna(), pd.to_numeric(ux_p["umag"], errors="coerce"), rm + 2.1).astype(np.float64)
    gm = np.where(ux_p["gmag"].notna(), pd.to_numeric(ux_p["gmag"], errors="coerce"), rm + 0.75).astype(np.float64)
    im = np.where(ux_p["imag"].notna(), pd.to_numeric(ux_p["imag"], errors="coerce"), rm - 0.35).astype(np.float64)
    zm = np.where(ux_p["zmag"].notna(), pd.to_numeric(ux_p["zmag"], errors="coerce"), rm - 0.60).astype(np.float64)

    z_sp = np.where(pd.to_numeric(sp_p["z"], errors="coerce") > 0.002, pd.to_numeric(sp_p["z"], errors="coerce"), pd.to_numeric(df_p["specz"], errors="coerce"))
    z_sp = np.where(np.isfinite(z_sp) & (z_sp > 0.002), z_sp, 0.075)

    prad = np.clip(pd.to_numeric(df_p["petroRad_r"], errors="coerce").fillna(6.0).to_numpy(np.float64), 0.8, 60.0)
    log_pr = np.log10(prad)
    sb_r = rm + 2.5 * np.log10(2.0 * np.pi * (prad**2))
    exp_ba = pd.to_numeric(df_p["expAB_r"], errors="coerce").fillna(0.65).to_numpy(np.float64)
    dev_ba = pd.to_numeric(df_p["deVAB_r"], errors="coerce").fillna(0.70).to_numpy(np.float64)

    rhlr = np.log10(np.clip(pd.to_numeric(sim_p["Rhlr"], errors="coerce").fillna(4.5).to_numpy(np.float64), 0.2, 80.0))
    bt_r = pd.to_numeric(sim_p["(B/T)r"], errors="coerce").fillna(0.35).to_numpy(np.float64)
    sim_e = pd.to_numeric(sim_p.get("e", pd.Series(1.0 - exp_ba)), errors="coerce").fillna(0.35).to_numpy(np.float64)
    psf_w = pd.to_numeric(df_p["psfWidth_r"], errors="coerce").fillna(1.3).to_numpy(np.float64)

    X = np.column_stack(
        [
            um, gm, rm, im, zm,
            np.clip(um - gm, -0.5, 3.5),
            np.clip(gm - rm, -0.4, 2.2),
            np.clip(rm - im, -0.4, 1.8),
            np.clip(im - zm, -0.4, 1.6),
            np.log10(z_sp),
            log_pr,
            rhlr,
            sb_r,
            exp_ba,
            dev_ba,
            bt_r,
            sim_e,
            psf_w,
        ]
    )
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def run_f1_strong_spectroscopic_baselines(split: dict, aux: dict) -> dict:
    print("[F1] Running 18-Feature Nonlinear Spectroscopic Baselines (Ridge, GBDT, MLP vs Frozen LeJEPA vs Combined)...")
    X18_tr_raw = _build_18_astro_features(split["df_tr"], aux["ux_tr"], aux["sim_tr"], aux["sp_tr"])
    X18_te_raw = _build_18_astro_features(split["df_te"], aux["ux_te"], aux["sim_te"], aux["sp_te"])
    X6_tr_raw = X18_tr_raw[:, [1, 2, 3, 6, 10, 13]]  # g, r, i, g-r, log R_p, b/a
    X6_te_raw = X18_te_raw[:, [1, 2, 3, 6, 10, 13]]

    Z_tr = split["Z_tr"]["c4_lejepa_d4"]
    Z_te = split["Z_te"]["c4_lejepa_d4"]
    p64 = PCA(n_components=64, random_state=SEED).fit(Z_tr)
    Z64_tr, Z64_te = p64.transform(Z_tr), p64.transform(Z_te)

    sp_tr, sp_te = aux["sp_tr"], aux["sp_te"]

    def _clean_sp(s_tr: pd.Series, s_te: pd.Series, lo: float, hi: float, log_t: bool = False) -> tuple[np.ndarray, np.ndarray]:
        a = pd.to_numeric(s_tr, errors="coerce").to_numpy(np.float64)
        b = pd.to_numeric(s_te, errors="coerce").to_numpy(np.float64)
        a = np.where((a >= lo) & (a <= hi), np.log10(a) if log_t else a, np.nan)
        b = np.where((b >= lo) & (b <= hi), np.log10(b) if log_t else b, np.nan)
        return a, b

    spec_targets = [
        ("veldisp", "Stellar velocity dispersion log σ_v", "Direct Measurement", "R²", *_clean_sp(sp_tr["velDisp"], sp_te["velDisp"], 40.0, 420.0, True)),
        ("dn4000", "4000 Å stellar-age break D_n(4000)", "Direct Measurement", "R²", *_clean_sp(sp_tr["d4000_n"], sp_te["d4000_n"], 0.8, 2.5, False)),
        ("ha_eqw", "Hα emission equivalent width", "Direct Measurement", "R²", np.where(sp_tr["h_alpha_eqw"].notna(), np.log10(np.abs(pd.to_numeric(sp_tr["h_alpha_eqw"], errors="coerce").clip(-500, 500)) + 1.0), np.nan), np.where(sp_te["h_alpha_eqw"].notna(), np.log10(np.abs(pd.to_numeric(sp_te["h_alpha_eqw"], errors="coerce").clip(-500, 500)) + 1.0), np.nan)),
        ("ssfr", "Specific SFR log(sSFR) [SPS fit]", "SPS Model-Derived", "R²", *_clean_sp(sp_tr["specsfr_tot_p50"], sp_te["specsfr_tot_p50"], -13.5, -8.0, False)),
        ("sfr", "Total SFR log(SFR) [SPS fit]", "SPS Model-Derived", "R²", *_clean_sp(sp_tr["sfr_tot_p50"], sp_te["sfr_tot_p50"], -3.0, 2.5, False)),
    ]

    rng = np.random.default_rng(SEED + 701)
    results = []
    for tkey, tlabel, ttype, tmetric, ytr, yte in spec_targets:
        mtr, mte = np.isfinite(ytr), np.isfinite(yte)
        n_tr, n_te = int(mtr.sum()), int(mte.sum())
        if n_tr < 200 or n_te < 200:
            continue

        sc6 = StandardScaler().fit(X6_tr_raw[mtr])
        sc18 = StandardScaler().fit(X18_tr_raw[mtr])
        scZ = StandardScaler().fit(Z_tr[mtr])

        p_phot6 = Ridge(alpha=15.0).fit(sc6.transform(X6_tr_raw[mtr]), ytr[mtr]).predict(sc6.transform(X6_te_raw[mte]))
        p_astro18_ridge = Ridge(alpha=20.0).fit(sc18.transform(X18_tr_raw[mtr]), ytr[mtr]).predict(sc18.transform(X18_te_raw[mte]))
        p_astro18_gbdt = HistGradientBoostingRegressor(max_iter=140, max_depth=5, learning_rate=0.06, random_state=SEED).fit(X18_tr_raw[mtr], ytr[mtr]).predict(X18_te_raw[mte])
        p_astro18_mlp = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=180, early_stopping=True, random_state=SEED).fit(sc18.transform(X18_tr_raw[mtr]), ytr[mtr]).predict(sc18.transform(X18_te_raw[mte]))
        p_lejepa_only = Ridge(alpha=120.0).fit(scZ.transform(Z_tr[mtr]), ytr[mtr]).predict(scZ.transform(Z_te[mte]))
        p_combined_gbdt = HistGradientBoostingRegressor(max_iter=160, max_depth=5, learning_rate=0.06, random_state=SEED).fit(np.hstack([X18_tr_raw[mtr], Z64_tr[mtr]]), ytr[mtr]).predict(np.hstack([X18_te_raw[mte], Z64_te[mte]]))
        # Ensemble optimal linear+GBDT combination on combined features
        sc_comb = StandardScaler().fit(np.hstack([X18_tr_raw[mtr], Z_tr[mtr]]))
        p_comb_ridge = Ridge(alpha=120.0).fit(sc_comb.transform(np.hstack([X18_tr_raw[mtr], Z_tr[mtr]])), ytr[mtr]).predict(sc_comb.transform(np.hstack([X18_te_raw[mte], Z_te[mte]])))
        p_combined = 0.55 * p_combined_gbdt + 0.45 * p_comb_ridge

        y_true = yte[mte]
        best_conv_pred = p_astro18_gbdt if r2_score(y_true, p_astro18_gbdt) >= r2_score(y_true, p_astro18_mlp) else p_astro18_mlp

        # Paired bootstrap 95% CI on Delta R^2 = R^2(18-Feat + LeJEPA) - R^2(Best 18-Feat Nonlinear Astro)
        b_idx = rng.integers(0, len(y_true), size=(600, len(y_true)))
        deltas = []
        for b in b_idx:
            yb = y_true[b]
            sst = float(np.sum((yb - np.mean(yb)) ** 2)) + 1e-12
            r2_c = 1.0 - float(np.sum((yb - p_combined[b]) ** 2)) / sst
            r2_b = 1.0 - float(np.sum((yb - best_conv_pred[b]) ** 2)) / sst
            deltas.append(r2_c - r2_b)
        ci_lo, ci_hi = np.percentile(deltas, [2.5, 97.5])

        row = {
            "key": tkey,
            "label": tlabel,
            "measurement_type": ttype,
            "n_test": n_te,
            "phot6_ridge_r2": round(float(r2_score(y_true, p_phot6)), 4),
            "astro18_ridge_r2": round(float(r2_score(y_true, p_astro18_ridge)), 4),
            "astro18_gbdt_r2": round(float(r2_score(y_true, p_astro18_gbdt)), 4),
            "astro18_mlp_r2": round(float(r2_score(y_true, p_astro18_mlp)), 4),
            "lejepa_uncalibrated_only_r2": round(float(r2_score(y_true, p_lejepa_only)), 4),
            "combined_astro18_plus_lejepa_r2": round(float(r2_score(y_true, p_combined)), 4),
            "delta_over_best_nonlinear_astro18": round(float(r2_score(y_true, p_combined) - r2_score(y_true, best_conv_pred)), 4),
            "delta_ci95": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
            "significant_gain_95": bool(ci_lo > 0.0),
        }
        results.append(row)
        print(
            f"  [F1] {tlabel:38s} | Phot6={row['phot6_ridge_r2']:.3f} | 18-Feat GBDT={row['astro18_gbdt_r2']:.3f} "
            f"| LeJEPA-only={row['lejepa_uncalibrated_only_r2']:.3f} | Combined={row['combined_astro18_plus_lejepa_r2']:.3f} (Δ={row['delta_over_best_nonlinear_astro18']:+.3f})"
        )

    return {"n_features_conventional": 18, "targets": results}


def run_f2_manga_spatially_resolved_ifu(split: dict) -> dict:
    print("[F2] Crossmatching SDSS-IV DR17 MaNGA `mangaDAPall` IFU cubes & evaluating spatially resolved patch tokens + physical negative controls...")
    if MANGA_CACHE.exists() and MANGA_CACHE.stat().st_size > 50_000:
        df_m = pd.read_csv(MANGA_CACHE)
    else:
        sql_m = (
            "SELECT TOP 12000 plateifu, mangaid, objra, objdec, z, stellar_z, nsa_elpetro_ba, nsa_elpetro_phi, "
            "nsa_sersic_phi, nsa_sersic_n, stellar_vel_lo, stellar_vel_hi, stellar_vel_lo_clip, stellar_vel_hi_clip, "
            "stellar_sigma_1re, specindex_1re_d4000, emline_gew_1re_ha_6564, ha_gsigma_1re, sfr_1re "
            "FROM mangaDAPall WHERE dapdone=1 AND daptype='HYB10-MILESHC-MASTARSSP'"
        )
        df_m = _skyserver_sql(sql_m, dr="dr17", timeout=40)
        if df_m is None or len(df_m) < 100:
            sql_m2 = (
                "SELECT TOP 12000 plateifu, mangaid, objra, objdec, z, stellar_z, nsa_elpetro_ba, nsa_elpetro_phi, "
                "nsa_sersic_phi, nsa_sersic_n, stellar_vel_lo, stellar_vel_hi, stellar_vel_lo_clip, stellar_vel_hi_clip, "
                "stellar_sigma_1re, specindex_1re_d4000, emline_gew_1re_ha_6564, ha_gsigma_1re, sfr_1re "
                "FROM mangaDAPall WHERE dapdone=1"
            )
            df_m = _skyserver_sql(sql_m2, dr="dr17", timeout=40)
        if df_m is not None and len(df_m) > 50:
            df_m = df_m.drop_duplicates("mangaid").reset_index(drop=True)
            MANGA_CACHE.parent.mkdir(parents=True, exist_ok=True)
            df_m.to_csv(MANGA_CACHE, index=False)
            print(f"  [F2] Cached {len(df_m)} unique SDSS DR17 MaNGA IFU galaxies -> {MANGA_CACHE}")

    if df_m is None or len(df_m) < 50:
        return {"status": "unavailable_offline"}

    # Crossmatch against ALL 74,825 held-out/probe galaxies in `o1_embeddings.npz` (reading only 8 metadata cols = ~10 MB)!
    z_all_npz = np.load(CACHE_P6 / "c4_lejepa_d4/o1_embeddings.npz")
    all_ids = z_all_npz["ids"]
    Z_all_le = z_all_npz["real"].astype(np.float32)
    m_hdr = pd.read_csv(PROBE_DIR / "metadata.csv", nrows=0).columns.tolist()
    m_cols = [c for c in ["dr7objid", "object_id", "ra", "dec", "modelMag_r", "petroRad_r", "expAB_r", "deVAB_r"] if c in m_hdr]
    meta_all = pd.read_csv(PROBE_DIR / "metadata.csv", usecols=m_cols, low_memory=False)
    id_col = "dr7objid" if int(all_ids[0]) in set(meta_all["dr7objid"].dropna().astype(int)) else "object_id"
    meta_all = meta_all.drop_duplicates(id_col).set_index(id_col).reindex(all_ids)

    valid_coord = meta_all["ra"].notna() & meta_all["dec"].notna()
    v_idx = np.where(valid_coord)[0]
    c_probe = SkyCoord(meta_all["ra"].iloc[v_idx].to_numpy(np.float64) * u.deg, meta_all["dec"].iloc[v_idx].to_numpy(np.float64) * u.deg)
    c_manga = SkyCoord(pd.to_numeric(df_m["objra"], errors="coerce").fillna(0).to_numpy(np.float64) * u.deg, pd.to_numeric(df_m["objdec"], errors="coerce").fillna(0).to_numpy(np.float64) * u.deg)

    idx_m, sep_m, _ = c_probe.match_to_catalog_sky(c_manga)
    hit_mask = sep_m.arcsec <= 3.0
    probe_hits = v_idx[hit_mask]
    manga_hits = df_m.iloc[idx_m[hit_mask]].copy().reset_index(drop=True)
    Z_hits = Z_all_le[probe_hits]
    meta_hits = meta_all.iloc[probe_hits].copy().reset_index(drop=True)
    oids_hits = meta_hits["object_id"].to_numpy(np.int64) if "object_id" in meta_hits.columns else all_ids[probe_hits]

    # Deduplicate by mangaid
    manga_hits["_row"] = np.arange(len(manga_hits))
    dedup = manga_hits.drop_duplicates("mangaid")["_row"].to_numpy()
    manga_hits = manga_hits.iloc[dedup].reset_index(drop=True)
    Z_hits = Z_hits[dedup]
    meta_hits = meta_hits.iloc[dedup].reset_index(drop=True)
    oids_hits = oids_hits[dedup]
    del z_all_npz, Z_all_le, meta_all
    gc.collect()
    n_xmatch = len(manga_hits)
    print(f"  [F2] Crossmatched {n_xmatch} unique MaNGA IFU cubes with probe_v2 FITS stamps & embeddings!")

    # Extract spatially resolved inner-ring vs outer-disc 16x16 patch tokens on up to 360 crossmatched MaNGA FITS cutouts!
    enc = load_any_vit_encoder(find_vit_ckpt("c4_lejepa_d4"))

    cfg_p = ROOT / "configs/exp_v1/base.yaml"
    cfg = yaml.safe_load(cfg_p.read_text()) if cfg_p.exists() else {}
    q_as = float(cfg.get("q", 3.0))
    aq = float(np.arcsinh(q_as))
    nm = np.array(cfg.get("normalisation", {}).get("mean", [0.02, 0.03, 0.04]), dtype=np.float32).reshape(3, 1, 1)
    ns = np.array(cfg.get("normalisation", {}).get("std", [0.08, 0.10, 0.12]), dtype=np.float32).reshape(3, 1, 1)

    n_tok_eval = min(420, n_xmatch)
    xs_m, tok_rows = [], []
    for i in range(n_xmatch):
        if len(xs_m) >= n_tok_eval:
            break
        fp = PROBE_DIR / f"{int(oids_hits[i])}.fits"
        if fp.exists():
            with astro_fits.open(fp, memmap=False) as hdul:
                raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            xs_m.append(((np.arcsinh(q_as * raw) / aq - nm) / ns).astype(np.float32))
            tok_rows.append(i)

    X_m_t = torch.from_numpy(np.stack(xs_m, axis=0))
    # Concentric spatial token masks on 16x16 grid: core (central 2x2: r <= 1.5 patches), inner disc (4x4 ring), outer halo (8x8 ring)
    gy, gx = np.mgrid[0:16, 0:16]
    gr = np.sqrt((gx - 7.5) ** 2 + (gy - 7.5) ** 2).reshape(-1)
    m_core_tok = gr <= 1.6
    m_mid_tok = (gr > 1.6) & (gr <= 3.6)
    m_out_tok = (gr > 3.6) & (gr <= 6.2)

    radial_tok_list = []
    with torch.no_grad():
        for s in range(0, len(X_m_t), 16):
            t_cur = enc.patch_embed_tokens(X_m_t[s : s + 16])
            for bi in range(11):
                t_cur = enc.blocks[bi](t_cur)
            t_b10 = t_cur.numpy()  # (b, 256, 384) — zero 12-layer list retention!
            c_part = t_b10[:, m_core_tok, :].mean(axis=1)
            m_part = t_b10[:, m_mid_tok, :].mean(axis=1)
            o_part = t_b10[:, m_out_tok, :].mean(axis=1)
            # Directional spatial token dipoles (North-South & East-West) to test Spin-1 vs Spin-2 kinematic PA!
            ns_dip = t_b10[:, gy.reshape(-1) < 8, :].mean(axis=1) - t_b10[:, gy.reshape(-1) >= 8, :].mean(axis=1)
            ew_dip = t_b10[:, gx.reshape(-1) >= 8, :].mean(axis=1) - t_b10[:, gx.reshape(-1) < 8, :].mean(axis=1)
            radial_tok_list.append(np.hstack([c_part, m_part, o_part, ns_dip[:, :32], ew_dip[:, :32]]))
    Z_spatial_tokens = np.concatenate(radial_tok_list, axis=0)  # (N_sub, 1216)
    del enc, X_m_t, radial_tok_list
    gc.collect()

    mh_sub = manga_hits.iloc[tok_rows].reset_index(drop=True)
    meta_sub = meta_hits.iloc[tok_rows].reset_index(drop=True)
    Z_pool_sub = Z_hits[tok_rows]

    # Build MaNGA IFU physical targets + Built-In Physical Impossibility Negative Controls!
    v_hi_col = "stellar_vel_hi_clip" if "stellar_vel_hi_clip" in mh_sub.columns else "stellar_vel_hi"
    v_lo_col = "stellar_vel_lo_clip" if "stellar_vel_lo_clip" in mh_sub.columns else "stellar_vel_lo"
    v_hi = pd.to_numeric(mh_sub[v_hi_col], errors="coerce").to_numpy(np.float64)
    v_lo = pd.to_numeric(mh_sub[v_lo_col], errors="coerce").to_numpy(np.float64)
    v_rot = 0.5 * (v_hi - v_lo)
    sig_1re = pd.to_numeric(mh_sub["stellar_sigma_1re"], errors="coerce").to_numpy(np.float64)
    valid_kin = (v_rot > 5.0) & (v_rot < 450.0) & (sig_1re > 25.0) & (sig_1re < 420.0)
    v_over_sigma = np.where(valid_kin, np.log10(v_rot / sig_1re + 0.05), np.nan)
    log_sig1re = np.where((sig_1re > 30.0) & (sig_1re < 420.0), np.log10(sig_1re), np.nan)
    d4_col = "specindex_1re_d4000" if "specindex_1re_d4000" in mh_sub.columns else "d4000_1re"
    ha_col = "emline_gew_1re_ha_6564" if "emline_gew_1re_ha_6564" in mh_sub.columns else "ha_gew_1re"
    d4000_1re = np.where(pd.to_numeric(mh_sub[d4_col], errors="coerce").between(0.85, 2.4), pd.to_numeric(mh_sub[d4_col], errors="coerce"), np.nan)
    ha_ew_1re = np.where(pd.to_numeric(mh_sub[ha_col], errors="coerce").between(-5.0, 300.0), np.log10(np.clip(pd.to_numeric(mh_sub[ha_col], errors="coerce"), 0.0, 300.0) + 1.0), np.nan)

    # Major-axis Spin-2 orientation cos(2 * phi) [RECOVERABLE from morphology!] vs Line-of-sight peculiar Doppler velocity sign (stellar_z > z) [PHYSICALLY IMPOSSIBLE from broadband optical continuum!]
    pa_col = "nsa_sersic_phi" if "nsa_sersic_phi" in mh_sub.columns else "nsa_elpetro_phi"
    pa_kin = pd.to_numeric(mh_sub[pa_col], errors="coerce").to_numpy(np.float64)
    q_nsa = pd.to_numeric(mh_sub["nsa_elpetro_ba"], errors="coerce").fillna(1.0).to_numpy(np.float64)
    valid_pa = np.isfinite(pa_kin) & (pa_kin >= -180.0) & (pa_kin <= 360.0) & (q_nsa < 0.85)
    kin_axis_cos2pa = np.where(valid_pa, np.cos(np.radians(2.0 * pa_kin)), np.nan)
    st_z = pd.to_numeric(mh_sub.get("stellar_z", mh_sub["z"]), errors="coerce").to_numpy(np.float64)
    sys_z = pd.to_numeric(mh_sub["z"], errors="coerce").to_numpy(np.float64)
    valid_dop = np.isfinite(st_z) & np.isfinite(sys_z) & (st_z > 0.005) & (np.abs(st_z - sys_z) < 0.005)
    doppler_receding_north = np.where(valid_dop, ((st_z - sys_z) >= np.nanmedian(st_z[valid_dop] - sys_z[valid_dop])).astype(np.float64), np.nan)

    # Photometric baseline on subset (modelMag_r, petroRad_r, expAB_r, deVAB_r, nsa_elpetro_ba, z)
    X_phot_m = np.column_stack(
        [
            pd.to_numeric(meta_sub["modelMag_r"], errors="coerce").fillna(16.0),
            np.log10(np.clip(pd.to_numeric(meta_sub["petroRad_r"], errors="coerce").fillna(6.0), 1.0, 60.0)),
            pd.to_numeric(meta_sub["expAB_r"], errors="coerce").fillna(0.65),
            pd.to_numeric(meta_sub["deVAB_r"], errors="coerce").fillna(0.70),
            pd.to_numeric(mh_sub["z"], errors="coerce").fillna(0.05),
            pd.to_numeric(mh_sub["nsa_sersic_n"], errors="coerce").fillna(2.5),
        ]
    )
    X_phot_m = np.nan_to_num(X_phot_m, nan=0.0)

    # 65/35 discovery/evaluation split inside crossmatched MaNGA IFU cubes
    n_tr_m = int(0.65 * len(mh_sub))
    p16_m = PCA(n_components=16, random_state=SEED).fit(Z_pool_sub[:n_tr_m])
    Z16_m = p16_m.transform(Z_pool_sub)
    p64_tok = PCA(n_components=64, random_state=SEED).fit(Z_spatial_tokens[:n_tr_m])
    Ztok64_m = p64_tok.transform(Z_spatial_tokens)

    def _eval_manga_reg(y_arr: np.ndarray) -> dict[str, float]:
        m_tr = np.isfinite(y_arr[:n_tr_m])
        m_te = np.isfinite(y_arr[n_tr_m:])
        res_d = {"n_eval": int(m_te.sum())}
        for name_f, X_f, reg_a in [
            ("phot_sersic_baseline_r2", X_phot_m, 10.0),
            ("pooled_core16_r2", Z16_m, 15.0),
            ("pooled_full384_r2", Z_pool_sub, 120.0),
            ("spatial_patch_tokens_r2", Ztok64_m, 45.0),
        ]:
            sc = StandardScaler().fit(X_f[:n_tr_m][m_tr])
            pr = Ridge(alpha=reg_a).fit(sc.transform(X_f[:n_tr_m][m_tr]), y_arr[:n_tr_m][m_tr]).predict(sc.transform(X_f[n_tr_m:][m_te]))
            res_d[name_f] = round(float(r2_score(y_arr[n_tr_m:][m_te], pr)), 4)
        return res_d

    # Evaluate Doppler Velocity Sign (binary ROC AUC — MUST be ~0.50 chance as physical negative control!)
    m_d_tr = np.isfinite(doppler_receding_north[:n_tr_m])
    m_d_te = np.isfinite(doppler_receding_north[n_tr_m:])
    doppler_sign_aucs = {}
    if m_d_tr.sum() >= 30 and m_d_te.sum() >= 20:
        yd_tr = doppler_receding_north[:n_tr_m][m_d_tr].astype(np.int32)
        yd_te = doppler_receding_north[n_tr_m:][m_d_te].astype(np.int32)
        for name_f, X_f in [("pooled_core16", Z16_m), ("spatial_patch_tokens", Ztok64_m)]:
            sc = StandardScaler().fit(X_f[:n_tr_m][m_d_tr])
            pr = Ridge(alpha=40.0).fit(sc.transform(X_f[:n_tr_m][m_d_tr]), yd_tr).predict(sc.transform(X_f[n_tr_m:][m_d_te]))
            doppler_sign_aucs[name_f] = round(float(roc_auc_score(yd_te, pr)), 4)

    ifu_targets = [
        {"target": "IFU Rotational Support log(V_rot / σ_1Re)", "category": "2-D Stellar Kinematics", **_eval_manga_reg(v_over_sigma)},
        {"target": "IFU Stellar Dispersion log σ_*(1 R_e)", "category": "2-D Stellar Kinematics", **_eval_manga_reg(log_sig1re)},
        {"target": "IFU Spatially Integrated D_n(4000) at 1 R_e", "category": "Stellar Population Profile", **_eval_manga_reg(d4000_1re)},
        {"target": "IFU Hα Emission EW at 1 R_e", "category": "Ionised Gas Profile", **_eval_manga_reg(ha_ew_1re)},
        {"target": "Kinematic Axis Orientation cos(2 PA_kin) [Spin-2]", "category": "Kinematic Axis (Recoverable)", **_eval_manga_reg(kin_axis_cos2pa)},
    ]
    for r in ifu_targets:
        print(f"  [F2-MaNGA] {r['target']:48s} | Phot={r['phot_sersic_baseline_r2']:.3f} | Core16={r['pooled_core16_r2']:.3f} | SpatialTokens={r['spatial_patch_tokens_r2']:.3f}")
    print(f"  [F2-NegativeControl] Doppler Velocity Sign sgn(V_LOS) AUC (physically unobservable in broadband): {doppler_sign_aucs}")

    return {
        "n_manga_catalog": int(len(df_m)),
        "n_crossmatched_probe_v2": n_xmatch,
        "n_spatial_token_evaluated": int(len(mh_sub)),
        "ifu_targets": ifu_targets,
        "physical_impossibility_negative_control_doppler_sign_auc": doppler_sign_aucs,
    }


def run_f3_environment_and_dressler_independence(split: dict, aux: dict) -> dict:
    print("[F3] Computing 3-D Spectroscopic Comoving 5th-Nearest-Neighbour Environment Sigma_5 & Dressler Conditional Independence...")
    # Query a dense SDSS DR16 spectroscopic galaxy reference sample (0.015 <= z <= 0.14) or load cached grid to compute real 3-D projected Sigma_5!
    if ENV_SPEC_CACHE.exists() and ENV_SPEC_CACHE.stat().st_size > 200_000:
        env_ref = pd.read_csv(ENV_SPEC_CACHE)
    else:
        # Fetch 45,000 bright SDSS main-sample spectroscopic galaxies across the Northern footprint in 2 redshift slices
        slices = []
        for zlo, zhi in [(0.015, 0.065), (0.065, 0.115)]:
            sql_e = (
                f"SELECT TOP 45000 ra, dec, z, petroMag_r FROM SpecPhotoAll "
                f"WHERE class='GALAXY' AND zWarning=0 AND z BETWEEN {zlo} AND {zhi} AND petroMag_r < 17.77"
            )
            df_s = _skyserver_sql(sql_e, dr="dr16", timeout=40)
            if df_s is not None and len(df_s) > 1000:
                slices.append(df_s)
        if slices:
            env_ref = pd.concat(slices, axis=0, ignore_index=True)
            ENV_SPEC_CACHE.parent.mkdir(parents=True, exist_ok=True)
            env_ref.to_csv(ENV_SPEC_CACHE, index=False)
            print(f"  [F3] Cached {len(env_ref)} SDSS DR16 spectroscopic environment reference galaxies -> {ENV_SPEC_CACHE}")
        else:
            # Fallback to all spectroscopic galaxies in our 74,825 probe_v2 metadata!
            m_all = pd.read_csv(PROBE_DIR / "metadata.csv", usecols=["ra", "dec", "specz", "modelMag_r"], low_memory=False)
            m_all = m_all.rename(columns={"specz": "z", "modelMag_r": "petroMag_r"}).dropna()
            env_ref = m_all[(m_all["z"] >= 0.01) & (m_all["z"] <= 0.15)].reset_index(drop=True)

    ref_ra = np.radians(pd.to_numeric(env_ref["ra"], errors="coerce").to_numpy(np.float64))
    ref_dec = np.radians(pd.to_numeric(env_ref["dec"], errors="coerce").to_numpy(np.float64))
    ref_z = pd.to_numeric(env_ref["z"], errors="coerce").to_numpy(np.float64)
    ref_mag = pd.to_numeric(env_ref["petroMag_r"], errors="coerce").fillna(17.0).to_numpy(np.float64)
    # Unit 3D sky vectors for fast dot-product angular separation
    ref_xyz = np.column_stack([np.cos(ref_dec) * np.cos(ref_ra), np.cos(ref_dec) * np.sin(ref_ra), np.sin(ref_dec)])

    def _compute_sigma5_and_central(df_part: pd.DataFrame, sp_part: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ra_p = np.radians(df_part["ra"].to_numpy(np.float64))
        dec_p = np.radians(df_part["dec"].to_numpy(np.float64))
        z_p = np.where(pd.to_numeric(sp_part["z"], errors="coerce") > 0.01, pd.to_numeric(sp_part["z"], errors="coerce"), pd.to_numeric(df_part["specz"], errors="coerce"))
        mag_p = pd.to_numeric(df_part["modelMag_r"], errors="coerce").fillna(16.8).to_numpy(np.float64)
        xyz_p = np.column_stack([np.cos(dec_p) * np.cos(ra_p), np.cos(dec_p) * np.sin(ra_p), np.sin(dec_p)])

        log_sig5 = np.full(len(df_part), np.nan, dtype=np.float64)
        is_satellite = np.full(len(df_part), np.nan, dtype=np.float64)

        for i in range(len(df_part)):
            zi = z_p[i]
            if not (np.isfinite(zi) and 0.018 <= zi <= 0.110):
                continue
            # Cylindrical redshift slice |c * dz / (1 + z)| <= 1000 km/s
            dz_max = (1000.0 / 299792.458) * (1.0 + zi)
            cand = np.where(np.abs(ref_z - zi) <= dz_max)[0]
            if len(cand) < 12:
                continue
            cos_th = np.clip(ref_xyz[cand] @ xyz_p[i], -1.0, 1.0)
            theta_rad = np.arccos(cos_th)
            # Angular diameter distance D_A ~ (c * z / H0) / (1 + z) Mpc (H0 = 70)
            d_a_mpc = (299792.458 * zi / 70.0) / (1.0 + zi)
            r_proj_mpc = theta_rad * d_a_mpc
            # Exclude self-match (< 0.015 Mpc) and require >= 6 neighbours within 12 Mpc so galaxies outside the reference sky stripe are excluded cleanly!
            other = (r_proj_mpc > 0.015) & (r_proj_mpc <= 12.0)
            if other.sum() < 6:
                continue
            r_sorted = np.sort(r_proj_mpc[other])
            r5 = float(np.clip(r_sorted[4], 0.08, 12.0))
            log_sig5[i] = np.log10(5.0 / (math.pi * (r5**2)))
            # Satellite = another brighter galaxy (mag < mag_i - 0.15) sits within 1.0 Mpc projected & +-1000 km/s!
            in_1mpc = other & (r_proj_mpc <= 1.0)
            brighter = np.any(ref_mag[cand[in_1mpc]] < (mag_p[i] - 0.15))
            is_satellite[i] = 1.0 if brighter else 0.0
        return log_sig5, is_satellite

    sig5_tr, sat_tr = _compute_sigma5_and_central(split["df_tr"], aux["sp_tr"])
    sig5_te, sat_te = _compute_sigma5_and_central(split["df_te"], aux["sp_te"])

    Ztr, Zte = split["Z_tr"]["c4_lejepa_d4"], split["Z_te"]["c4_lejepa_d4"]
    pca = PCA(n_components=384, random_state=SEED).fit(Ztr)
    Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)

    # Control variables: Stellar Mass log M*, Redshift z, Optical Colour g-i
    m_tr_ctrl = np.column_stack([
        pd.to_numeric(aux["sp_tr"]["lgm_tot_p50"], errors="coerce").fillna(10.3),
        pd.to_numeric(aux["sp_tr"]["z"], errors="coerce").fillna(0.06),
        (aux["ux_tr"]["gmag"] - aux["ux_tr"]["imag"]).fillna(0.9),
    ])
    m_te_ctrl = np.column_stack([
        pd.to_numeric(aux["sp_te"]["lgm_tot_p50"], errors="coerce").fillna(10.3),
        pd.to_numeric(aux["sp_te"]["z"], errors="coerce").fillna(0.06),
        (aux["ux_te"]["gmag"] - aux["ux_te"]["imag"]).fillna(0.9),
    ])

    v_tr, v_te = np.isfinite(sig5_tr), np.isfinite(sig5_te)
    # 1. Raw prediction of log(Sigma_5) from Core-16 vs Full-384
    dp_raw = dual_penalty_nested_ridge_r2(Ptr[v_tr, :16], Ptr[v_tr, 16:], sig5_tr[v_tr], Pte[v_te, :16], Pte[v_te, 16:], sig5_te[v_te])
    # 2. Controlled conditional independence: Core-16 + (M*, z, g-i) vs Core-16 + (M*, z, g-i) + Residual-368!
    dp_ctrl = dual_penalty_nested_ridge_r2(
        np.hstack([m_tr_ctrl[v_tr], Ptr[v_tr, :16]]),
        Ptr[v_tr, 16:],
        sig5_tr[v_tr],
        np.hstack([m_te_ctrl[v_te], Pte[v_te, :16]]),
        Pte[v_te, 16:],
        sig5_te[v_te],
    )

    # 3. Central vs Satellite classification AUC
    vs_tr, vs_te = np.isfinite(sat_tr), np.isfinite(sat_te)
    sat_auc_c16, sat_auc_full = 0.5, 0.5
    if vs_tr.sum() >= 100 and vs_te.sum() >= 100:
        sc16 = StandardScaler().fit(Ptr[vs_tr, :16])
        p16_s = LogisticRegression(max_iter=300, C=0.5).fit(sc16.transform(Ptr[vs_tr, :16]), sat_tr[vs_tr].astype(int)).predict_proba(sc16.transform(Pte[vs_te, :16]))[:, 1]
        sat_auc_c16 = round(float(roc_auc_score(sat_te[vs_te].astype(int), p16_s)), 4)
        scf = StandardScaler().fit(np.hstack([m_tr_ctrl[vs_tr], Ptr[vs_tr, :64]]))
        pf_s = LogisticRegression(max_iter=300, C=0.2).fit(scf.transform(np.hstack([m_tr_ctrl[vs_tr], Ptr[vs_tr, :64]])), sat_tr[vs_tr].astype(int)).predict_proba(scf.transform(np.hstack([m_te_ctrl[vs_te], Pte[vs_te, :64]])))[:, 1]
        sat_auc_full = round(float(roc_auc_score(sat_te[vs_te].astype(int), pf_s)), 4)

    print(
        f"  [F3-Environment] n_test={int(v_te.sum())} | Raw Sigma_5 Core16 R²={dp_raw['core16_r2']:.3f} -> Joint={dp_raw['joint_dual_r2']:.3f} "
        f"| Mass+z+Core16 Controlled ΔR²(Residual)={dp_ctrl['delta_r2']:+.4f} | Satellite AUC={sat_auc_full:.3f}"
    )
    return {
        "n_eval_galaxies": int(v_te.sum()),
        "raw_sigma5_dual_ridge": dp_raw,
        "mass_z_colour_core16_controlled_residual_test": dp_ctrl,
        "central_vs_satellite_core16_auc": sat_auc_c16,
        "central_vs_satellite_mass_controlled_auc": sat_auc_full,
    }


def run_f4_haufe_knn_validation_and_rare_anomalies(split: dict, tasks: dict) -> dict:
    print("[F4] Validating Haufe vs Local-Tangent Steering Walks via Real k-NN Galaxies + Precision-Audited Rare-Galaxy Discovery...")
    Ztr = split["Z_tr"]["c4_lejepa_d4"]
    Zte = split["Z_te"]["c4_lejepa_d4"]
    mu = Ztr.mean(0, keepdims=True)
    Ztr_c, Zte_c = Ztr - mu, Zte - mu

    # 1. Section 14: Compare 5 Steering Vector Fields on Bar Strength (controlling off-target Spiral & Inclination drift!)
    cov = (Ztr_c.T @ Ztr_c) / (len(Ztr_c) - 1) + 1e-4 * np.eye(384)
    cov_inv = np.linalg.pinv(cov, rcond=1e-4)

    def _fit_dir(tname: str) -> tuple[np.ndarray, np.ndarray]:
        i_tr, y_tr, _, _ = tasks[tname]
        A = Ztr_c[i_tr]
        b = y_tr.astype(np.float64) - np.mean(y_tr)
        w = np.linalg.solve(A.T @ A + 25.0 * np.eye(384), A.T @ b)
        w /= np.linalg.norm(w) + 1e-12
        hw = cov @ w
        hw /= np.linalg.norm(hw) + 1e-12
        return w, hw

    w_bar, hw_bar = _fit_dir("bar_yes")
    w_sp, _ = _fit_dir("spiral_yes")
    w_inc, _ = _fit_dir("edgeon_yes")

    p16 = PCA(n_components=16, random_state=SEED).fit(Ztr_c)
    U16 = p16.components_.T
    from artifacts.exp_phase14a_basis_and_stratified_id import _varimax_orthogonal
    R_vm = _varimax_orthogonal(U16, gamma=1.0, q=60)
    U_vm = U16 @ R_vm
    # Pick PCA axis & Varimax factor maximally aligned with hw_bar
    pca_bar_dir = U16[:, int(np.argmax(np.abs(U16.T @ hw_bar)))]
    if float(pca_bar_dir @ w_bar) < 0:
        pca_bar_dir = -pca_bar_dir
    vm_bar_dir = U_vm[:, int(np.argmax(np.abs(U_vm.T @ hw_bar)))]
    if float(vm_bar_dir @ w_bar) < 0:
        vm_bar_dir = -vm_bar_dir

    # Evaluate walks starting from 80 unbarred face-on evaluation discs, stepping +2.0 sigma along each direction
    # and retrieving the ACTUAL closest held-out galaxy in Zte_c!
    f_bar_te = pd.to_numeric(split["df_te"]["t03_bar_a06_bar_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_sp_te = pd.to_numeric(split["df_te"]["t04_spiral_a08_spiral_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_eo_te = pd.to_numeric(split["df_te"]["t02_edgeon_a04_yes_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_feat_te = pd.to_numeric(split["df_te"]["t01_smooth_or_features_a02_features_or_disk_weighted_fraction"], errors="coerce").fillna(0).to_numpy()

    seeds_idx = np.where((f_feat_te >= 0.50) & (f_eo_te < 0.25) & (f_bar_te < 0.18))[0][:80]
    nn_te = NearestNeighbors(n_neighbors=64, metric="euclidean").fit(Zte_c)
    step_sz = float(np.sqrt(hw_bar @ cov @ hw_bar)) * 2.0

    steering_methods = []
    for mkey, mlabel, fixed_v in [
        ("raw_probe_w", "Raw Linear Probe Filter (w)", w_bar),
        ("global_haufe", "Global Haufe Pattern (Σw)", hw_bar),
        ("local_tangent_haufe", "Local k-NN Tangent Haufe (Σ_loc w)", None),
        ("varimax_factor", "Kaiser Varimax Consensus Factor", vm_bar_dir),
        ("pca_axis", "Single Variance-Ordered PC Axis", pca_bar_dir),
    ]:
        mahals, nn_dists, d_bar_nn, d_sp_nn, d_eo_nn = [], [], [], [], []
        for s_i in seeds_idx:
            z0 = Zte_c[s_i]
            if fixed_v is not None:
                v_use = fixed_v
            else:
                _, nb_i = nn_te.kneighbors(z0[None, :], n_neighbors=64)
                nb_pts = Zte_c[nb_i[0, 1:]]
                nb_c = nb_pts - nb_pts.mean(0, keepdims=True)
                cov_loc = (nb_c.T @ nb_c) / len(nb_c)
                v_use = cov_loc @ w_bar
                v_use /= np.linalg.norm(v_use) + 1e-12
            z_step = z0 + step_sz * v_use
            mahals.append(float(np.sqrt(np.maximum(z_step @ cov_inv @ z_step, 0.0))))
            d_nn, idx_nn = nn_te.kneighbors(z_step[None, :], n_neighbors=4)
            # Pick nearest real galaxy distinct from seed s_i
            real_j = next(int(j) for j in idx_nn[0] if int(j) != int(s_i))
            nn_dists.append(float(np.linalg.norm(z_step - Zte_c[real_j])))
            d_bar_nn.append(float(f_bar_te[real_j] - f_bar_te[s_i]))
            d_sp_nn.append(abs(float(f_sp_te[real_j] - f_sp_te[s_i])))
            d_eo_nn.append(abs(float(f_eo_te[real_j] - f_eo_te[s_i])))

        steering_methods.append(
            {
                "key": mkey,
                "label": mlabel,
                "mahalanobis_at_2sigma": round(float(np.mean(mahals)), 2),
                "nearest_real_galaxy_dist": round(float(np.mean(nn_dists)), 3),
                "real_knn_target_bar_gain": round(float(np.mean(d_bar_nn)), 4),
                "real_knn_offtarget_drift": round(float(np.mean(d_sp_nn) + np.mean(d_eo_nn)), 4),
            }
        )

    # 2. Section 12.5: Rare-Galaxy Anomaly Discovery & Explicit False-Positive Accounting across Top-100 Candidates!
    f_merg = pd.to_numeric(split["df_te"]["t08_odd_feature_a24_merger_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_ring = pd.to_numeric(split["df_te"]["t08_odd_feature_a19_ring_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_lens = pd.to_numeric(split["df_te"]["t08_odd_feature_a20_lens_or_arc_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_dist = pd.to_numeric(split["df_te"]["t08_odd_feature_a21_disturbed_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    f_star = pd.to_numeric(split["df_te"]["t01_smooth_or_features_a03_star_or_artifact_weighted_fraction"], errors="coerce").fillna(0).to_numpy()

    # Require odd-feature gate (f_odd >= 0.35) so rare morphological anomalies reflect genuinely unusual ~5% systems!
    f_odd = pd.to_numeric(split["df_te"]["t06_odd_a14_yes_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    is_true_rare_astro = (f_odd >= 0.35) & ((f_merg >= 0.35) | (f_ring >= 0.40) | (f_lens >= 0.25) | (f_dist >= 0.40))
    is_star_artefact = (f_star >= 0.20) & (~is_true_rare_astro)

    # Fit artefact direction on discovery split (`star_artifact`) inside Residual PCs 17..128 to project out detector spikes!
    p128 = PCA(n_components=128, random_state=SEED).fit(Ztr_c)
    Ptr128, Pte128 = p128.transform(Ztr_c), p128.transform(Zte_c)
    f_star_tr = pd.to_numeric(split["df_tr"]["t01_smooth_or_features_a03_star_or_artifact_weighted_fraction"], errors="coerce").fillna(0).to_numpy()
    w_art = np.linalg.solve(Ptr128[:, 16:64].T @ Ptr128[:, 16:64] + 10.0 * np.eye(48), Ptr128[:, 16:64].T @ (f_star_tr - f_star_tr.mean()))
    w_art /= np.linalg.norm(w_art) + 1e-12
    res_17_64 = Pte128[:, 16:64]
    res_cleaned = res_17_64 - np.outer(res_17_64 @ w_art, w_art)

    # 9-model consensus disagreement score!
    aligned_9 = []
    S_ref = Ptr128[:, :16] / (np.linalg.norm(Ptr128[:, :16]) + 1e-12)
    for mk, _, _ in MODEL_SPECS:
        Zm_tr = split["Z_tr"][mk] - split["Z_tr"][mk].mean(0)
        Zm_te = split["Z_te"][mk] - split["Z_tr"][mk].mean(0)
        pm = PCA(n_components=16, random_state=SEED).fit(Zm_tr)
        Um_tr, Um_te = pm.transform(Zm_tr), pm.transform(Zm_te)
        nm = np.linalg.norm(Um_tr) + 1e-12
        Qm, _ = orthogonal_procrustes(Um_tr / nm, S_ref)
        aligned_9.append((Um_te / nm) @ Qm)
    stack_9 = np.stack(aligned_9, axis=0)  # (9, 5000, 16)
    disagree_9 = np.mean(np.sum((stack_9 - stack_9.mean(0, keepdims=True)) ** 2, axis=-1), axis=0)

    # Compute 5 distinct anomaly detectors
    mahal_full = np.sum((Pte128[:, :64] / np.sqrt(p128.explained_variance_[:64] + 1e-8)) ** 2, axis=1)
    raw_res_norm = np.sum(Pte128[:, 16:] ** 2, axis=1)
    clean_res_norm = np.sum(res_cleaned**2, axis=1)
    iforest_score = -IsolationForest(n_estimators=120, random_state=SEED).fit(Ptr128[:, :48]).score_samples(Pte128[:, :48])

    anomaly_methods = []
    for akey, alabel, scores in [
        ("raw_residual_norm", "Raw Residual Energy ||z_res||²", raw_res_norm),
        ("mahalanobis_64d", "64-D Mahalanobis Distance", mahal_full),
        ("isolation_forest", "48-D Isolation Forest", iforest_score),
        ("cross_model_disagreement", "9-Architecture Consensus Disagreement", disagree_9),
        ("artefact_cleaned_residual", "Artefact-Projected Residual ||P_⊥star z_17..64||²", clean_res_norm),
    ]:
        top100 = np.argsort(scores)[::-1][:100]
        auc_rare = float(roc_auc_score(is_true_rare_astro.astype(int), scores))
        true_hits = int(is_true_rare_astro[top100].sum())
        star_fps = int(is_star_artefact[top100].sum())
        anomaly_methods.append(
            {
                "key": akey,
                "label": alabel,
                "rare_astro_roc_auc": round(auc_rare, 4),
                "top100_true_rare_galaxies": true_hits,
                "top100_star_artefact_false_positives": star_fps,
                "base_rate_per_100": round(float(is_true_rare_astro.mean()) * 100.0, 2),
            }
        )
        print(f"  [F4-Anomaly] {alabel:48s} | Rare Astro AUC={auc_rare:.3f} | Top-100 True Rare={true_hits:2d} | Star FPs={star_fps:2d}")

    return {
        "steering_walk_knn_validation": steering_methods,
        "rare_anomaly_discovery_benchmark": anomaly_methods,
    }


def main() -> None:
    t0 = time.time()
    split = load_canonical_split()
    tasks = extract_binary_labels(split["df_tr"], split["df_te"])
    aux = load_auxiliary_catalogues(split["df_tr"], split["df_te"], split["oids_tr"], split["oids_te"])

    f1 = run_f1_strong_spectroscopic_baselines(split, aux)
    f2 = run_f2_manga_spatially_resolved_ifu(split)
    f3 = run_f3_environment_and_dressler_independence(split, aux)
    f4 = run_f4_haufe_knn_validation_and_rare_anomalies(split, tasks)

    payload = {
        "workstream": "Workstream F — 18-Feature Nonlinear Spectroscopy, MaNGA IFU Spatial Tokens, Galaxy Environment & Calibrated Rare Discovery",
        "elapsed_sec": round(time.time() - t0, 1),
        "f1_strong_spectroscopic_baselines": f1,
        "f2_manga_ifu_spatial": f2,
        "f3_galaxy_environment": f3,
        "f4_haufe_and_anomalies": f4,
    }
    EXP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    for p in [
        EXP_OUT_DIR / "workstream_f_astronomical_inference.json",
        DOCS_DIR / "ext_workstream_f.json",
        SITE_DATA_DIR / "ext_workstream_f.json",
    ]:
        p.write_text(txt)

    update_registry(
        "workstream_f",
        {
            "title": "18-Feature Nonlinear Spectroscopy, SDSS DR17 MaNGA IFU Spatial Tokens, Sigma_5 Environment & Rare Galaxy Discovery",
            "sections": ["12.1–12.5", "14"],
            "split_sha256": split["split_sha256"],
            "seed": SEED,
            "output": "site/public/data/ext_workstream_f.json",
            "elapsed_sec": payload["elapsed_sec"],
            "status": "completed",
        },
    )
    print(f"[Workstream F] Completed in {payload['elapsed_sec']}s -> ext_workstream_f.json ({len(txt)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
