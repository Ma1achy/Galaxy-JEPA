"""Phase 7B — DECaLS Imaging-Depth Referee Tests across all 5 clean exp_v1 encoders.

Uses ONLY DECaLS human volunteer votes (GZD-1/2, GZD-5, GZD-8 in artifacts/out/ext/;
never Zoobot predictions) crossmatched within 3 arcsec to probe_v2 test galaxies.

Tests:
  1. DECaLS Winding Referee: SDSS-fitted winding axis vs deeper DECaLS winding score
     (raw & partial Spearman rho controlling SDSS visibility).
  2. Paired Sign Test: on galaxies where SDSS volunteers were uncertain (<0.6) and
     deeper DECaLS volunteers were confident (>=0.8), does the frozen encoder side
     with the deeper DECaLS truth?
  3. Cross-Survey Depth Transfer: probes trained on SDSS GZ2 train votes evaluated on
     held-out DECaLS confident labels across all mapped questions.
"""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXT = ROOT / "artifacts" / "out" / "ext"
OUT_JSON = ROOT / "docs" / "exp_v1" / "phase7_decals_referee.json"

ENCS = ["c4_lejepa_d4", "c2_moco_d4", "b1_beta0", "c1_ijepa_d4", "c3_mae_d4"]
CAMPAIGNS = [
    ("gzd8", EXT / "gz_desi_gzd8_volunteer_core_catalog.parquet"),
    ("gzd5", EXT / "gz_decals_volunteers_5.parquet"),
    ("gzd12", EXT / "gz_decals_volunteers_1_and_2.parquet"),
]


def _partial_spearman(x: np.ndarray, y: np.ndarray, cov: np.ndarray) -> tuple[float, float]:
    """Rank-based partial Spearman rho of x and y controlling covariates cov."""
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    rc = np.column_stack([stats.rankdata(cov[:, j]) for j in range(cov.shape[1])])
    ex = rx - LinearRegression().fit(rc, rx).predict(rc)
    ey = ry - LinearRegression().fit(rc, ry).predict(rc)
    r, p = stats.pearsonr(ex, ey)
    return float(r), float(p)


def _load_decals_crossmatch(meta: pd.DataFrame) -> pd.DataFrame:
    """Crossmatch probe_v2 to DECaLS volunteer catalogues (priority gzd8 > gzd5 > gzd12)."""
    ours_coord = SkyCoord(meta["ra"].values * u.deg, meta["dec"].values * u.deg)
    matched = pd.DataFrame(index=meta.index)
    matched["decals_matched"] = False

    # Target columns we want from DECaLS
    cols_wanted = [
        "smooth_n",
        "smooth_feat_frac",
        "edge_n",
        "edge_yes_frac",
        "bar_n",
        "bar_yes_frac",
        "spiral_n",
        "spiral_yes_frac",
        "wind_n",
        "wind_tight_frac",
        "wind_loose_frac",
    ]
    for c in cols_wanted:
        matched[c] = np.nan

    for tag, path in CAMPAIGNS:
        if not path.exists():
            continue
        d = pd.read_parquet(path)
        ra_c = "ra" if "ra" in d.columns else "RA"
        dec_c = "dec" if "dec" in d.columns else "DEC"
        dc = SkyCoord(d[ra_c].values * u.deg, d[dec_c].values * u.deg)
        idx, sep, _ = ours_coord.match_to_catalog_sky(dc)
        ok = (sep.arcsec <= 3.0) & (~matched["decals_matched"].values)
        if ok.sum() == 0:
            continue
        dsub = d.iloc[idx[ok]]
        m_idx = matched.index[ok]

        def col_sum(names: list[str], frame: pd.DataFrame = dsub) -> np.ndarray:
            arr = np.zeros(len(frame), dtype=np.float64)
            for n in names:
                if n in frame.columns:
                    arr += np.nan_to_num(frame[n].values, nan=0.0)
            return arr

        # Smooth vs featured
        s_sm = col_sum(["smooth-or-featured_smooth"])
        s_ft = col_sum(["smooth-or-featured_featured-or-disk"])
        s_ar = col_sum(["smooth-or-featured_artifact"])
        s_tot = s_sm + s_ft + s_ar
        matched.loc[m_idx, "smooth_n"] = s_tot
        matched.loc[m_idx, "smooth_feat_frac"] = np.where(
            s_tot > 0, s_ft / np.maximum(s_tot, 1), np.nan
        )

        # Edge-on
        e_y = col_sum(["disk-edge-on_yes"])
        e_n = col_sum(["disk-edge-on_no"])
        e_tot = e_y + e_n
        matched.loc[m_idx, "edge_n"] = e_tot
        matched.loc[m_idx, "edge_yes_frac"] = np.where(
            e_tot > 0, e_y / np.maximum(e_tot, 1), np.nan
        )

        # Bar
        b_y = col_sum(["bar_yes"] if tag == "gzd12" else ["bar_strong", "bar_weak"])
        b_n = col_sum(["bar_no"])
        b_tot = b_y + b_n
        matched.loc[m_idx, "bar_n"] = b_tot
        matched.loc[m_idx, "bar_yes_frac"] = np.where(b_tot > 0, b_y / np.maximum(b_tot, 1), np.nan)

        # Spiral
        sp_y = col_sum(["has-spiral-arms_yes"])
        sp_n = col_sum(["has-spiral-arms_no"])
        sp_tot = sp_y + sp_n
        matched.loc[m_idx, "spiral_n"] = sp_tot
        matched.loc[m_idx, "spiral_yes_frac"] = np.where(
            sp_tot > 0, sp_y / np.maximum(sp_tot, 1), np.nan
        )

        # Winding
        w_t = col_sum(["spiral-winding_tight"])
        w_m = col_sum(["spiral-winding_medium"])
        w_l = col_sum(["spiral-winding_loose"])
        w_tot = w_t + w_m + w_l
        matched.loc[m_idx, "wind_n"] = w_tot
        matched.loc[m_idx, "wind_tight_frac"] = np.where(
            w_tot > 0, w_t / np.maximum(w_tot, 1), np.nan
        )
        matched.loc[m_idx, "wind_loose_frac"] = np.where(
            w_tot > 0, w_l / np.maximum(w_tot, 1), np.nan
        )

        matched.loc[m_idx, "decals_matched"] = True
        print(f"  [decals] {tag}: newly matched {int(ok.sum())} galaxies", flush=True)

    return matched


def main() -> None:
    t0 = time.time()
    print("=== Phase 7B: DECaLS Imaging-Depth Referee ===", flush=True)
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    n_tr = 39997

    meta = pd.read_csv(ROOT / "data/probe_v2/metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].values) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col).loc[ids]

    dec = _load_decals_crossmatch(meta)
    te_meta = meta.iloc[n_tr:]
    te_dec = dec.iloc[n_tr:]
    tr_meta = meta.iloc[:n_tr]
    print(
        f"Total test matched to DECaLS: {int(te_dec['decals_matched'].sum())}/{len(te_dec)}",
        flush=True,
    )

    # Visibility covariates on test split
    vis_cols = [
        c for c in ["petroR90_r", "petroMag_r", "redshift", "psfWidth_r"] if c in te_meta.columns
    ]
    vis_te = te_meta[vis_cols].values.astype(np.float64)
    vis_ok = np.all(np.isfinite(vis_te), axis=1)

    results: dict[str, dict] = {
        "n_test_matched": int(te_dec["decals_matched"].sum()),
        "encoders": {},
    }

    for enc in ENCS:
        z = np.load(ROOT / f"runs/exp_v1/phase6_ladder/{enc}/o1_embeddings.npz")
        x_tr = z["real"][:n_tr].astype(np.float32)
        x_te = z["real"][n_tr:].astype(np.float32)
        erec: dict[str, dict] = {}

        # 1. DECaLS Winding Referee
        wt_tr = tr_meta["t10_arms_winding_a28_tight_fraction"].values
        wl_tr = tr_meta["t10_arms_winding_a30_loose_fraction"].values
        wn_tr = (
            tr_meta["t10_arms_winding_a28_tight_count"].values
            + tr_meta["t10_arms_winding_a29_medium_count"].values
            + tr_meta["t10_arms_winding_a30_loose_count"].values
        )
        m_tr = (wn_tr >= 10) & ((wt_tr >= 0.7) | (wl_tr >= 0.7))
        y_w = (wl_tr[m_tr] >= 0.7).astype(int)
        clf_w = LogisticRegression(C=1.0, max_iter=500).fit(x_tr[m_tr], y_w)
        proj_w = clf_w.decision_function(x_te)

        # Evaluate against DECaLS winding (wind_n >= 10)
        d_ok = (
            (te_dec["wind_n"].values >= 10) & np.isfinite(te_dec["wind_loose_frac"].values) & vis_ok
        )
        d_score = te_dec["wind_loose_frac"].values[d_ok] - te_dec["wind_tight_frac"].values[d_ok]
        raw_rho, raw_p = stats.spearmanr(proj_w[d_ok], d_score)
        part_rho, part_p = _partial_spearman(proj_w[d_ok], d_score, vis_te[d_ok])
        erec["winding_referee"] = {
            "n_test": int(d_ok.sum()),
            "raw_spearman": round(float(raw_rho), 4),
            "raw_p": float(raw_p),
            "partial_spearman": round(float(part_rho), 4),
            "partial_p": float(part_p),
            "retention": round(float(part_rho / max(abs(raw_rho), 1e-6)), 4),
        }

        # 2. Paired Sign Test & 3. Cross-Survey Depth Transfer
        q_specs = [
            (
                "smooth_featured",
                "t01_smooth_or_features_a02_features_or_disk_fraction",
                "smooth_feat_frac",
                "smooth_n",
            ),
            ("edge_on", "t02_edgeon_a04_yes_fraction", "edge_yes_frac", "edge_n"),
            ("bar", "t03_bar_a06_bar_fraction", "bar_yes_frac", "bar_n"),
            ("spiral", "t04_spiral_a08_spiral_fraction", "spiral_yes_frac", "spiral_n"),
        ]
        sign_tests: dict[str, dict] = {}
        depth_transfer: dict[str, dict] = {}
        for qname, sdss_col, dec_col, dec_ncol in q_specs:
            f_tr = tr_meta[sdss_col].values
            ok_tr = np.isfinite(f_tr) & ((f_tr >= 0.8) | (f_tr <= 0.2))
            clf = LogisticRegression(C=1.0, max_iter=500).fit(
                x_tr[ok_tr], (f_tr[ok_tr] >= 0.8).astype(int)
            )
            scores = clf.decision_function(x_te)

            # Cross-survey depth transfer (all DECaLS confident >=0.8 or <=0.2, n>=10)
            df_te = te_dec[dec_col].values
            dn_te = te_dec[dec_ncol].values
            ok_dec = (dn_te >= 10) & np.isfinite(df_te) & ((df_te >= 0.8) | (df_te <= 0.2))
            y_dec = (df_te[ok_dec] >= 0.8).astype(int)
            auc_dec = (
                float(roc_auc_score(y_dec, scores[ok_dec]))
                if (y_dec.sum() >= 10 and (len(y_dec) - y_dec.sum()) >= 10)
                else None
            )

            sf_te = te_meta[sdss_col].values
            ok_sdss = np.isfinite(sf_te) & ((sf_te >= 0.8) | (sf_te <= 0.2))
            y_sdss = (sf_te[ok_sdss] >= 0.8).astype(int)
            auc_sdss = float(roc_auc_score(y_sdss, scores[ok_sdss]))
            depth_transfer[qname] = {
                "sdss_auc": round(auc_sdss, 4),
                "decals_auc": round(auc_dec, 4) if auc_dec is not None else None,
                "n_decals": int(ok_dec.sum()),
            }

            # Paired sign test: SDSS uncertain (0.4..0.6) & DECaLS confident (>=0.8 or <=0.2)
            ok_ref = np.isfinite(sf_te) & (sf_te >= 0.4) & (sf_te <= 0.6) & ok_dec
            if ok_ref.sum() >= 20:
                y_ref = (df_te[ok_ref] >= 0.8).astype(int)
                # Center score at median of all SDSS-uncertain galaxies so threshold is unbiased
                unc_med = float(
                    np.median(scores[np.isfinite(sf_te) & (sf_te >= 0.4) & (sf_te <= 0.6)])
                )
                pred = (scores[ok_ref] >= unc_med).astype(int)
                agree = int(np.sum(pred == y_ref))
                n_ref = int(ok_ref.sum())
                pval = float(stats.binomtest(agree, n_ref, 0.5, alternative="greater").pvalue)
                ref_auc = (
                    float(roc_auc_score(y_ref, scores[ok_ref]))
                    if (y_ref.sum() >= 10 and (n_ref - y_ref.sum()) >= 10)
                    else None
                )
                sign_tests[qname] = {
                    "n": n_ref,
                    "n_pos": int(y_ref.sum()),
                    "n_neg": int(n_ref - y_ref.sum()),
                    "agree": agree,
                    "agree_rate": round(agree / n_ref, 4),
                    "binom_p": pval,
                    "auc_on_sdss_uncertain": round(ref_auc, 4) if ref_auc is not None else None,
                }
        erec["paired_sign_tests"] = sign_tests
        erec["depth_transfer"] = depth_transfer
        results["encoders"][enc] = erec
        wr = erec["winding_referee"]
        print(
            f"  {enc:14s}: wind_ref raw={wr['raw_spearman']:.4f} "
            f"part={wr['partial_spearman']:.4f} (n={wr['n_test']}) | "
            f"decals_AUC bar={depth_transfer['bar']['decals_auc']} "
            f"spiral={depth_transfer['spiral']['decals_auc']} "
            f"smooth={depth_transfer['smooth_featured']['decals_auc']}",
            flush=True,
        )

    results["elapsed_seconds"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(
        f"DONE Phase 7B DECaLS referee in {results['elapsed_seconds']}s -> {OUT_JSON}", flush=True
    )


if __name__ == "__main__":
    main()
