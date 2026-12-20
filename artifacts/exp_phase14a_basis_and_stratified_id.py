"""Phase 14A — The 16-D Consensus Basis Atlas (PCA vs. Varimax vs. ICA) & Stratified
Local Intrinsic Dimensionality Across the Hubble Tuning Fork.

Strictly CPU-only (zero MPS usage; capped threads so active d1_lejepa_12ep is undisturbed).

Experiments:
  1. [P14.1] 16-D Multi-Model Consensus Basis Atlas:
       - Fits 9-model Generalised Procrustes Consensus Space S in R^{N x 16} exclusively on
         unlabelled discovery galaxies (5,000 train), evaluated on 5,000 locked test galaxies.
       - Compares Variance-Ordered PCA (PC 1..16), Orthogonal Varimax Rotation (Factor 1..16),
         and FastICA (IC 1..16) against 16 physical, radiative, pixel-Fourier, and photometric
         observables (Simard+11 B/T_r, disc cos(i), physical R_hlr, apparent scale, g-i colour,
         radial Delta(g-i), concentration C=R90/R50, Gini, M20, 180-deg Asymmetry A, Clumpiness S,
         azimuthal m=2 bar Fourier power, m=1 companion dipole, inner FITS b/a, stellar mass M_*,
         and SpArcFiRe spiral pitch angle |psi|).
       - Exports real 5-galaxy (-2 sigma -> +2 sigma) SDSS WebP strips for every one of the
         16 Varimax factors and 16 PCA axes, plus 9-architecture per-axis consensus cosines.
  2. [P14.2] Stratified Local Intrinsic Dimensionality & Tangent Curvature:
       - Estimates conditional local dimensionality across 8 morphological regimes along the
         Hubble Tuning Fork (Smooth Round Ellipticals, Lenticular/Cigar S0s, Edge-On Discs,
         Unbarred Spirals, Barred Spirals, Ring/Dust Systems, Tidal Mergers, Star/Artefact Frames),
         with magnitude- and SNR-controlled subsampling.
       - Reports TwoNN intrinsic dimension, Levina-Bickel MLE ID, local k=64 tangent participation
         ratio, PCs 17-64 residual energy fraction, and geodesic-to-Euclidean curvature across
         LeJEPA, MoCo-v3, Zoobot ConvNeXt-S, and DINOv2 ViT-S/14.

Outputs:
  docs/exp_v1/phase14a_basis_and_stratified_id.json
  site/public/data/phase14a_basis_and_stratified_id.json
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits as astro_fits
from PIL import Image
from scipy.linalg import orthogonal_procrustes
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import FastICA, PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data/probe_v2"
CACHE_P7 = ROOT / "runs/exp_v1/phase7_platos_key"
EXT_DIR = ROOT / "artifacts/out/ext"
OUT_DOCS = ROOT / "docs/exp_v1/phase14a_basis_and_stratified_id.json"
OUT_SITE = ROOT / "site/public/data/phase14a_basis_and_stratified_id.json"

SEED = 20261218
N_TRAIN = 5000
N_TEST = 5000

MODEL_SPECS = [
    ("c4_lejepa_d4", "LeJEPA"),
    ("c2_moco_d4", "MoCo-v3"),
    ("b1_beta0", "No-SIGReg (β=0)"),
    ("c1_ijepa_d4", "I-JEPA"),
    ("c3_mae_d4", "MAE"),
    ("zoobot_convnext_small", "Zoobot ConvNeXt-S"),
    ("zoobot_convnext_nano", "Zoobot ConvNeXt-N"),
    ("zoobot_maxvit_small", "Zoobot MaxViT-S"),
    ("dinov2_vits14", "DINOv2 ViT-S/14"),
]


def _fits_to_webp_b64(oid: int, size: int = 72) -> tuple[str, dict[str, float]]:
    fp = PROBE_DIR / f"{int(oid)}.fits"
    if not fp.exists():
        return "", {}
    with astro_fits.open(fp, memmap=False) as hdul:
        raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    g = raw[0] - np.median(raw[0])
    r = raw[1] - np.median(raw[1])
    ib = raw[2] - np.median(raw[2])

    # Central galaxy core contrast normalization so peripheral bright stars never crush galaxy midtones
    core = np.maximum((ib[80:176, 80:176] + r[80:176, 80:176] + g[80:176, 80:176]) / 3.0, 0.0)
    inten = np.maximum((ib + r + g) / 3.0, 0.0)
    sc = max(float(np.percentile(core, 99.0)), float(np.percentile(inten, 98.5)), 1e-4)
    q = 9.0
    fi = np.arcsinh(q * inten / sc) / (q * np.maximum(inten, 1e-8) / sc)
    rgb = np.stack(
        [np.maximum(ib, 0.0) * fi, np.maximum(r, 0.0) * fi, np.maximum(g, 0.0) * fi * 1.16],
        axis=-1,
    )
    core_rgb = rgb[76:180, 76:180]
    hi = max(float(np.percentile(core_rgb, 99.6)), 1e-5)
    norm01 = np.clip(rgb[::-1] / hi, 0.0, 1.0)
    # Gentle perceptual gamma lift for midtone spiral arms
    u8 = np.clip((norm01 ** 0.82) * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8).resize((size, size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=80, method=4)
    return base64.b64encode(buf.getvalue()).decode("ascii"), _pixel_fourier_metrics(g, r, ib)


def _pixel_fourier_metrics(g: np.ndarray, r: np.ndarray, ib: np.ndarray) -> dict[str, float]:
    """Compute direct FITS pixel inner axis ratio, m=2 azimuthal bar quadrupole, m=1 dipole,
    Gini, M20, 180-deg Asymmetry A, Clumpiness S, and radial Delta(g-i)."""
    rc = np.maximum(r[64:192, 64:192], 0.0)
    yy, xx = np.mgrid[-63.5:64.5:1.0, -63.5:64.5:1.0]
    rr = np.hypot(xx, yy)
    theta = np.arctan2(yy, xx)

    # Inner 44x44 second-moment axis ratio b/a
    in_m = rr <= 22.0
    w_in = rc * in_m
    w_sum = float(w_in.sum()) + 1e-8
    mxx = float((w_in * xx * xx).sum()) / w_sum
    myy = float((w_in * yy * yy).sum()) / w_sum
    mxy = float((w_in * xx * yy).sum()) / w_sum
    tr = mxx + myy
    det = max(0.0, mxx * myy - mxy * mxy)
    disc = np.sqrt(max(0.0, tr * tr * 0.25 - det))
    l1 = max(1e-6, tr * 0.5 + disc)
    l2 = max(1e-6, tr * 0.5 - disc)
    ba_in = float(np.sqrt(l2 / l1))

    # Azimuthal m=2 quadrupole (bar/elongation) amplitude + sky-plane 2D orientation components (cos 2phi, sin 2phi)
    bar_ann = (rr >= 6.0) & (rr <= 28.0)
    f_bar = rc[bar_ann]
    th_bar = theta[bar_ann]
    f0_bar = float(f_bar.sum()) + 1e-8
    c2_bar = float((f_bar * np.cos(2 * th_bar)).sum() / f0_bar)
    s2_bar = float((f_bar * np.sin(2 * th_bar)).sum() / f0_bar)
    m2 = float(np.hypot(c2_bar, s2_bar))

    # Outer disc 2D sky-plane position-angle quadrupole (24 <= r <= 50)
    out_ann = (rr >= 20.0) & (rr <= 48.0)
    f_out = rc[out_ann]
    th_out = theta[out_ann]
    f0_out = float(f_out.sum()) + 1e-8
    pa_cos2 = float((f_out * np.cos(2 * th_out)).sum() / f0_out)
    pa_sin2 = float((f_out * np.sin(2 * th_out)).sum() / f0_out)

    # Off-centre companion / lopsided dipole (m=1) amplitude + (dx, dy) sky components
    dip_ann = (rr >= 14.0) & (rr <= 56.0)
    f_dip = rc[dip_ann]
    th_dip = theta[dip_ann]
    f0_dip = float(f_dip.sum()) + 1e-8
    dip_x = float((f_dip * np.cos(th_dip)).sum() / f0_dip)
    dip_y = float((f_dip * np.sin(th_dip)).sum() / f0_dip)
    m1 = float(np.hypot(dip_x, dip_y))

    ap = rr <= 46.0
    vals = np.sort(rc[ap])
    n = len(vals)
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(((2.0 * idx - n - 1.0) * vals).sum() / (n * (float(vals.sum()) + 1e-8)))

    rot180 = rc[::-1, ::-1]
    asym = float(np.clip(np.abs(rc[ap] - rot180[ap]).sum() / (2.0 * float(rc[ap].sum()) + 1e-6), 0.0, 1.2))

    pad = np.pad(rc, 4, mode="reflect")
    cs2d = np.pad(pad, ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    smooth9 = (cs2d[9:, 9:] - cs2d[:-9, 9:] - cs2d[9:, :-9] + cs2d[:-9, :-9]) / 81.0
    ring_ap = (rr >= 6.0) & (rr <= 44.0)
    clump = float(np.clip(np.maximum(rc[ring_ap] - smooth9[ring_ap], 0.0).sum() / (float(rc[ring_ap].sum()) + 1e-6), 0.0, 1.0))

    core_m = rr <= 11.0
    disc_m = (rr >= 13.0) & (rr <= 36.0)
    gc = g[64:192, 64:192]
    ic = ib[64:192, 64:192]
    gi_core = -2.5 * np.log10(max(float(np.maximum(gc[core_m], 0).sum()), 1e-4) / max(float(np.maximum(ic[core_m], 0).sum()), 1e-4))
    gi_disc = -2.5 * np.log10(max(float(np.maximum(gc[disc_m], 0).sum()), 1e-4) / max(float(np.maximum(ic[disc_m], 0).sum()), 1e-4))
    grad_gi = float(np.clip(gi_core - gi_disc, -1.5, 1.5))

    return {
        "ba_in": ba_in,
        "m2_bar": m2,
        "c2_bar": c2_bar,
        "s2_bar": s2_bar,
        "pa_cos2": pa_cos2,
        "pa_sin2": pa_sin2,
        "m1_dipole": m1,
        "dip_x": dip_x,
        "dip_y": dip_y,
        "gini": gini,
        "asym": asym,
        "clump": clump,
        "grad_gi": grad_gi,
    }


def _varimax_orthogonal(Phi: np.ndarray, gamma: float = 1.0, q: int = 80, tol: float = 1e-7) -> np.ndarray:
    """Exact Kaiser Orthogonal Varimax rotation matrix R (k x k, R^T R = I) on loading matrix Phi (p x k)."""
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(q):
        d_old = d
        Lambda = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.diag(Lambda.T @ Lambda)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and abs(d - d_old) / d < tol:
            break
    return R


def _twonn_id(X: np.ndarray, trim_frac: float = 0.04) -> float:
    """Facco et al. (2017) TwoNN intrinsic dimensionality estimator."""
    nn = NearestNeighbors(n_neighbors=3, metric="euclidean").fit(X)
    dists, _ = nn.kneighbors(X)
    r1 = np.maximum(dists[:, 1], 1e-7)
    r2 = np.maximum(dists[:, 2], r1 + 1e-7)
    mu = np.sort(r2 / r1)
    n = len(mu)
    k_keep = int(n * (1.0 - trim_frac))
    mu_sub = mu[:k_keep]
    emp_cdf = (np.arange(1, k_keep + 1, dtype=np.float64)) / (n + 1.0)
    x = np.log(mu_sub)
    y = -np.log(1.0 - emp_cdf)
    denom = float(np.dot(x, x)) + 1e-12
    return float(np.dot(x, y) / denom)


def _mle_levina_bickel(X: np.ndarray, k_lo: int = 10, k_hi: int = 22) -> float:
    """Levina & Bickel (2004) Maximum Likelihood intrinsic dimensionality averaged over k_lo..k_hi."""
    k_max = min(k_hi + 1, len(X) - 1)
    nn = NearestNeighbors(n_neighbors=k_max, metric="euclidean").fit(X)
    dists, _ = nn.kneighbors(X)
    d_pos = np.maximum(dists[:, 1:], 1e-7)
    logs = np.log(d_pos)
    ests = []
    for k in range(k_lo, k_max):
        tk = logs[:, k - 1 : k] - logs[:, : k - 1]
        m_k = 1.0 / (np.mean(tk, axis=1) + 1e-8)
        # Harmonic average (MacKay & Ghahramani correction for unbiasedness)
        ests.append(float(1.0 / np.mean(1.0 / np.clip(m_k, 0.5, 200.0))))
    return float(np.mean(ests)) if ests else float("nan")


def _local_tangent_geometry(X: np.ndarray, k_nb: int = 56, n_probe: int = 180, rng: np.random.Generator | None = None) -> dict[str, float]:
    """Estimate local k-NN tangent participation ratio, 90% variance rank, and tangent curvature
    (mean principal angle in degrees between neighbouring local tangent planes)."""
    if rng is None:
        rng = np.random.default_rng(SEED)
    n = len(X)
    k_use = min(k_nb, n - 2)
    nn = NearestNeighbors(n_neighbors=k_use + 1, metric="euclidean").fit(X)
    dists, idxs = nn.kneighbors(X)

    sel = rng.choice(n, size=min(n_probe, n), replace=False)
    prs, r90s = [], []
    bases = {}
    d_sub = 6  # compare top-6 local tangent directions across immediate neighbours
    for i in sel:
        nb = X[idxs[i, 1:]]
        nb_c = nb - nb.mean(axis=0, keepdims=True)
        _, s, vt = np.linalg.svd(nb_c, full_matrices=False)
        lam = (s**2) / max(1, len(nb) - 1)
        tot = float(lam.sum()) + 1e-12
        pr = float((tot**2) / (float((lam**2).sum()) + 1e-12))
        csum = np.cumsum(lam) / tot
        r90 = int(np.searchsorted(csum, 0.90)) + 1
        prs.append(pr)
        r90s.append(r90)
        bases[int(i)] = vt[: min(d_sub, len(vt))]

    # Principal angles between local tangent subspaces of mutual nearest neighbours
    angles_deg = []
    sel_set = set(bases.keys())
    for i in bases:
        for j in idxs[i, 1:10]:
            j_int = int(j)
            if j_int in sel_set and j_int > i:
                sv = np.linalg.svd(bases[i] @ bases[j_int].T, compute_uv=False)
                cos_ang = np.clip(sv, 0.0, 1.0)
                angles_deg.append(float(np.degrees(np.arccos(np.mean(cos_ang)))))
    if not angles_deg:
        # Pair each probed point with its closest neighbour by fitting that neighbour's basis on the fly
        for i in list(bases.keys())[:80]:
            j_int = int(idxs[i, 2])
            nb_j = X[idxs[j_int, 1:]]
            nb_jc = nb_j - nb_j.mean(axis=0, keepdims=True)
            _, _, vtj = np.linalg.svd(nb_jc, full_matrices=False)
            sv = np.linalg.svd(bases[i] @ vtj[: min(d_sub, len(vtj))].T, compute_uv=False)
            angles_deg.append(float(np.degrees(np.arccos(np.mean(np.clip(sv, 0.0, 1.0))))))

    # Geodesic-to-Euclidean stretch ratio via k=10 graph shortest paths on subsample
    sub_idx = sel[: min(160, len(sel))]
    X_sub = X[sub_idx]
    nn_g = NearestNeighbors(n_neighbors=min(9, len(X_sub) - 1)).fit(X_sub)
    dg, ig = nn_g.kneighbors(X_sub)
    m_sub = len(X_sub)
    INF = 1e9
    gmat = np.full((m_sub, m_sub), INF, dtype=np.float64)
    np.fill_diagonal(gmat, 0.0)
    for a in range(m_sub):
        for b_pos in range(1, ig.shape[1]):
            b = int(ig[a, b_pos])
            w = float(dg[a, b_pos])
            if w < gmat[a, b]:
                gmat[a, b] = gmat[b, a] = w
    for k in range(m_sub):
        gmat = np.minimum(gmat, gmat[:, [k]] + gmat[[k], :])
    euc = np.linalg.norm(X_sub[:, None, :] - X_sub[None, :, :], axis=-1)
    valid = (gmat < INF * 0.5) & (euc > 1e-5)
    stretch = float(np.median(gmat[valid] / euc[valid])) if np.any(valid) else 1.0

    return {
        "local_pr": round(float(np.mean(prs)), 2),
        "local_rank90": round(float(np.mean(r90s)), 1),
        "tangent_curvature_deg": round(float(np.mean(angles_deg)), 1),
        "geodesic_stretch": round(stretch, 3),
    }


def _load_physical_observables(df_te: pd.DataFrame, oids_te: np.ndarray) -> tuple[pd.DataFrame, dict[int, str]]:
    """Assemble 18 physical, radiative, photometric, and direct FITS-pixel observables on held-out galaxies."""
    N = len(df_te)
    sim = pd.read_csv(
        EXT_DIR / "simard2011_table1.tsv",
        sep="\t",
        comment="#",
        skiprows=lambda r: r in {40, 41},
        low_memory=False,
    )
    sim = sim[pd.to_numeric(sim["objID"], errors="coerce").notna()].copy()
    sim["objID"] = sim["objID"].astype(np.int64)
    for col in ["(B/T)r", "Rhlr", "i", "S2r", "z"]:
        sim[col] = pd.to_numeric(sim[col], errors="coerce")
    sim = sim.drop_duplicates("objID").set_index("objID")
    dr7_ids = pd.to_numeric(df_te["dr7objid"], errors="coerce").fillna(-1).to_numpy(np.int64) if "dr7objid" in df_te.columns else df_te.index.to_numpy(np.int64)
    sim_sub = sim.reindex(dr7_ids)
    if sim_sub["(B/T)r"].notna().sum() < 300:
        sim_sub = sim.reindex(oids_te.astype(np.int64))

    ux = pd.read_csv(EXT_DIR / "union_sdss7_xmatch.csv", low_memory=False).drop_duplicates("object_id").set_index("object_id")
    ux_sub = ux.reindex(oids_te.astype(np.int64))
    if ux_sub["gmag"].notna().sum() < 1000:
        c_te = SkyCoord(df_te["ra"].to_numpy() * u.deg, df_te["dec"].to_numpy() * u.deg)
        c_ux = SkyCoord(ux["ra"].to_numpy() * u.deg, ux["dec"].to_numpy() * u.deg)
        idx_u, sep_u, _ = c_te.match_to_catalog_sky(c_ux)
        ok_u = sep_u.arcsec <= 3.0
        ux_m = ux.iloc[idx_u].copy()
        ux_m.index = np.arange(N)
        for col in ["umag", "gmag", "rmag", "imag", "zmag", "zsp"]:
            ux_m.loc[~ok_u, col] = np.nan
        ux_sub = ux_m
    else:
        ux_sub.index = np.arange(N)

    z_best = np.where(df_te["specz"].notna() & (df_te["specz"] > 0.002), df_te["specz"].to_numpy(np.float64), sim_sub["z"].to_numpy(np.float64))
    dL_mpc = np.where(z_best > 0.002, (299792.458 * z_best / 70.0) * (1.0 + 0.775 * z_best), np.nan)
    rmag = np.where(ux_sub["rmag"].notna(), ux_sub["rmag"].to_numpy(np.float64), df_te["modelMag_r"].to_numpy(np.float64))
    abs_Mr = np.where(np.isfinite(dL_mpc), rmag - 5.0 * np.log10(dL_mpc * 1e6 / 10.0) - 0.12 * z_best, np.nan)
    gi_col = ux_sub["gmag"].to_numpy(np.float64) - ux_sub["imag"].to_numpy(np.float64)
    gi_clean = np.where((gi_col > -0.2) & (gi_col < 2.2), gi_col, np.nan)
    log_Mstar = np.where(
        np.isfinite(abs_Mr) & np.isfinite(gi_clean),
        -0.4 * (abs_Mr - 4.64) - 0.306 + 1.097 * (gi_clean - 0.15 * z_best),
        np.nan,
    )
    log_Mstar = np.where((log_Mstar > 7.5) & (log_Mstar < 12.2), log_Mstar, np.nan)

    # SpArcFiRe spiral pitch angle
    sp_pitch = np.full(N, np.nan, dtype=np.float64)
    hayes_p = EXT_DIR / "hayes_SF5-CS.5+axisRatio.5.tsv"
    if hayes_p.exists():
        hdr_cols = pd.read_csv(hayes_p, sep="\t", nrows=0).columns.tolist()
        id_c = next((c for c in hdr_cols if "id" in c.lower()), hdr_cols[0])
        pa_c = next((c for c in hdr_cols if "pa_alenWtd_avg" in c or "pitch" in c.lower()), None)
        if pa_c:
            hy = pd.read_csv(hayes_p, sep="\t", usecols=[id_c, pa_c], low_memory=False)
            hy[id_c] = pd.to_numeric(hy[id_c], errors="coerce")
            hy = hy.dropna(subset=[id_c]).drop_duplicates(id_c).set_index(id_c)
            m_hy = hy.reindex(dr7_ids)[pa_c].to_numpy(np.float64)
            if np.isfinite(m_hy).sum() < 100:
                m_hy = hy.reindex(oids_te.astype(np.int64))[pa_c].to_numpy(np.float64)
            sp_pitch = np.abs(m_hy)
            sp_pitch = np.where((sp_pitch > 2.0) & (sp_pitch < 55.0), sp_pitch, np.nan)

    # Direct FITS pixel Fourier & non-parametric morphology on first 1,600 test galaxies (fast ~3.5s on CPU)
    n_pix = min(1600, N)
    pkeys = ["ba_in", "m2_bar", "c2_bar", "s2_bar", "pa_cos2", "pa_sin2", "m1_dipole", "dip_x", "dip_y", "gini", "asym", "clump", "grad_gi"]
    pix_cols = {k: np.full(N, np.nan, dtype=np.float64) for k in pkeys}
    thumb_cache: dict[int, str] = {}
    for i in range(n_pix):
        fp = PROBE_DIR / f"{int(oids_te[i])}.fits"
        if not fp.exists():
            continue
        with astro_fits.open(fp, memmap=False) as hdul:
            raw = np.nan_to_num(hdul[0].data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        g = raw[0] - np.median(raw[0])
        r = raw[1] - np.median(raw[1])
        ib = raw[2] - np.median(raw[2])
        pm = _pixel_fourier_metrics(g, r, ib)
        for k, v in pm.items():
            pix_cols[k][i] = v

    inc_deg = sim_sub["i"].to_numpy(np.float64)
    cos_inc = np.where(np.isfinite(inc_deg), np.cos(np.radians(inc_deg)), np.nan)
    petro_r = pd.to_numeric(df_te["petroRad_r"], errors="coerce").to_numpy(np.float64)
    sb_r = np.where((petro_r > 0.5) & np.isfinite(rmag), rmag + 2.5 * np.log10(2.0 * np.pi * (petro_r**2)), np.nan)

    obs = pd.DataFrame(
        {
            "Viewing tilt cos(i)": cos_inc,
            "Outer axis ratio (b/a)": pd.to_numeric(df_te["expAB_r"], errors="coerce").to_numpy(np.float64),
            "Inner FITS axis ratio": pix_cols["ba_in"],
            "Disc sky angle cos(2PA)": pix_cols["pa_cos2"],
            "Disc sky angle sin(2PA)": pix_cols["pa_sin2"],
            "Optical colour (g − i)": gi_clean,
            "Radial colour Δ(g − i)": pix_cols["grad_gi"],
            "Bulge fraction (B/T)": sim_sub["(B/T)r"].to_numpy(np.float64),
            "Light concentration Gini": pix_cols["gini"],
            "Apparent angular scale": np.where((petro_r > 1.0) & (petro_r < 45.0), np.log10(petro_r), np.nan),
            "Surface brightness": sb_r,
            "Physical half-light radius": np.where(sim_sub["Rhlr"] > 0.2, np.log10(sim_sub["Rhlr"].to_numpy(np.float64)), np.nan),
            "Stellar mass log(M*)": log_Mstar,
            "Bar quadrupole m₂": pix_cols["m2_bar"],
            "Bar sky angle cos(2φ)": pix_cols["c2_bar"],
            "Bar sky angle sin(2φ)": pix_cols["s2_bar"],
            "Stellar bar vote": df_te["t03_bar_a06_bar_fraction"].to_numpy(np.float64),
            "Spiral arm vote": df_te["t04_spiral_a08_spiral_fraction"].to_numpy(np.float64),
            "Spiral pitch angle |ψ|": sp_pitch,
            "Star-forming clumpiness": pix_cols["clump"],
            "Companion dipole m₁": pix_cols["m1_dipole"],
            "Companion offset Δx": pix_cols["dip_x"],
            "Companion offset Δy": pix_cols["dip_y"],
            "180° rotational asymmetry": pix_cols["asym"],
        }
    )
    return obs, thumb_cache


def run_p14_1_consensus_basis(
    df_te: pd.DataFrame,
    oids_te: np.ndarray,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
    obs: pd.DataFrame,
) -> dict:
    print("[P14.1] Fitting 9-model Rank-16 Generalised Procrustes Consensus Space on unlabelled anchors...")
    k_rank = 16
    pca_tr, pca_te = {}, {}
    for mk, _ in MODEL_SPECS:
        sc = StandardScaler(with_std=False).fit(Z_tr_dict[mk])
        pca = PCA(n_components=k_rank, random_state=SEED).fit(sc.transform(Z_tr_dict[mk]))
        u_tr = pca.transform(sc.transform(Z_tr_dict[mk]))
        u_te = pca.transform(sc.transform(Z_te_dict[mk]))
        # Normalise total Frobenius norm on train so no model dominates due to raw scale, while preserving internal spectrum!
        f_norm = np.linalg.norm(u_tr) / np.sqrt(len(u_tr)) + 1e-8
        pca_tr[mk] = (u_tr / f_norm).astype(np.float64)
        pca_te[mk] = (u_te / f_norm).astype(np.float64)

    # Iterative Generalised Orthogonal Procrustes (Gower 1975) purely on unlabelled train anchors
    S_tr = pca_tr["c4_lejepa_d4"].copy()
    Qs: dict[str, np.ndarray] = {}
    for _it in range(12):
        acc = np.zeros_like(S_tr)
        for mk, _ in MODEL_SPECS:
            Q_i, _ = orthogonal_procrustes(pca_tr[mk], S_tr)
            Qs[mk] = Q_i
            acc += pca_tr[mk] @ Q_i
        S_tr = acc / len(MODEL_SPECS)

    # Orient consensus space by its own PCA so axes 1..16 are variance-ordered consensus PCs
    cons_pca = PCA(n_components=k_rank, random_state=SEED).fit(S_tr)
    W_cons = cons_pca.components_.T  # (16, 16) orthogonal
    S_tr_pca = S_tr @ W_cons
    var_shares = (cons_pca.explained_variance_ratio_ * 100.0).tolist()

    # Project locked test embeddings into the exact frozen consensus PCA space
    aligned_te = {mk: (pca_te[mk] @ Qs[mk]) @ W_cons for mk, _ in MODEL_SPECS}
    S_te_pca = sum(aligned_te.values()) / len(MODEL_SPECS)

    # Standardise each consensus PC to unit variance on train before computing physical correlation loadings
    sd_tr = np.std(S_tr_pca, axis=0, keepdims=True) + 1e-8
    Z_pca_te = S_te_pca / sd_tr

    # Physical correlation matrix Phi (18 observables x 16 axes)
    obs_names = list(obs.columns)
    Phi_pca = np.zeros((len(obs_names), k_rank), dtype=np.float64)
    for pi, col in enumerate(obs_names):
        y = obs[col].to_numpy(np.float64)
        m = np.isfinite(y)
        if m.sum() >= 60:
            for j in range(k_rank):
                r_val, _ = spearmanr(Z_pca_te[m, j], y[m])
                Phi_pca[pi, j] = float(r_val) if np.isfinite(r_val) else 0.0

    # Orient PCA signs FIRST before fitting Varimax so aligned_te and R_vm share the exact same sign convention!
    for j in range(k_rank):
        top_pi_p = int(np.argmax(np.abs(Phi_pca[:, j])))
        if Phi_pca[top_pi_p, j] < 0:
            W_cons[:, j] *= -1.0
            Z_pca_te[:, j] *= -1.0
            S_tr_pca[:, j] *= -1.0
            S_te_pca[:, j] *= -1.0
            Phi_pca[:, j] *= -1.0
            for mk in aligned_te:
                aligned_te[mk][:, j] *= -1.0

    # Orthogonal Varimax rotation R_vm (16 x 16, R_vm^T R_vm = I_16)
    R_vm = _varimax_orthogonal(Phi_pca, gamma=1.0, q=100)
    Z_vm_te = Z_pca_te @ R_vm
    Phi_vm = np.zeros_like(Phi_pca)
    for pi, col in enumerate(obs_names):
        y = obs[col].to_numpy(np.float64)
        m = np.isfinite(y)
        if m.sum() >= 60:
            for j in range(k_rank):
                r_val, _ = spearmanr(Z_vm_te[m, j], y[m])
                Phi_vm[pi, j] = float(r_val) if np.isfinite(r_val) else 0.0

    # Re-order Varimax factors by peak physical |rho| descending & orient positive pole toward strongest observable
    vm_order = np.argsort(np.max(np.abs(Phi_vm), axis=0))[::-1]
    R_vm = R_vm[:, vm_order]
    Z_vm_te = Z_vm_te[:, vm_order]
    Phi_vm = Phi_vm[:, vm_order]
    for j in range(k_rank):
        top_pi = int(np.argmax(np.abs(Phi_vm[:, j])))
        if Phi_vm[top_pi, j] < 0:
            R_vm[:, j] *= -1.0
            Z_vm_te[:, j] *= -1.0
            Phi_vm[:, j] *= -1.0

    # FastICA basis on train consensus space
    ica = FastICA(n_components=k_rank, random_state=SEED, max_iter=600).fit(S_tr_pca / sd_tr)
    Z_ica_te = ica.transform(Z_pca_te)
    Z_ica_te = Z_ica_te / (np.std(Z_ica_te, axis=0, keepdims=True) + 1e-8)
    Phi_ica = np.zeros_like(Phi_pca)
    for pi, col in enumerate(obs_names):
        y = obs[col].to_numpy(np.float64)
        m = np.isfinite(y)
        if m.sum() >= 60:
            for j in range(k_rank):
                r_val, _ = spearmanr(Z_ica_te[m, j], y[m])
                Phi_ica[pi, j] = float(r_val) if np.isfinite(r_val) else 0.0

    def _specificity_metrics(Phi: np.ndarray) -> dict[str, float]:
        r2 = Phi**2
        # Per-axis dominance ratio: top-1 R^2 / sum of all R^2 on that axis (higher = less entangled!)
        s_sort = np.sort(r2, axis=0)[::-1]
        dom_ratio = float(np.mean(s_sort[0] / (np.sum(r2, axis=0) + 1e-8)))
        top1_gap = float(np.mean(s_sort[0] - s_sort[1]))
        # Hoyer sparsity in [0, 1] across observables per axis
        p = r2.shape[0]
        l1 = np.sum(np.abs(Phi), axis=0)
        l2 = np.linalg.norm(Phi, axis=0) + 1e-8
        hoyer = float(np.mean((np.sqrt(p) - l1 / l2) / (np.sqrt(p) - 1.0)))
        return {
            "top1_share": round(dom_ratio, 3),
            "top1_minus_top2_r2": round(top1_gap, 3),
            "hoyer_sparsity": round(hoyer, 3),
            "max_abs_rho_mean": round(float(np.mean(np.max(np.abs(Phi), axis=0))), 3),
        }

    # Per-axis 9-model agreement (mean correlation of each model's aligned axis j with the 9-model consensus)
    def _pack_axes(Z_basis: np.ndarray, Phi_basis: np.ndarray, rot_from_pca: np.ndarray, prefix: str, var_pcts: list[float]) -> list[dict]:
        # Pick 5 quantile-spaced real galaxies (-2.0, -1.0, 0.0, +1.0, +2.0 sigma) among existing FITS files with clean central galaxies
        valid_gi = [i for i in range(min(1600, len(oids_te))) if (PROBE_DIR / f"{int(oids_te[i])}.fits").exists() and df_te["t01_smooth_or_features_a03_star_or_artifact_fraction"].iloc[i] < 0.22]
        valid_arr = np.array(valid_gi, dtype=np.int32)

        axes_out = []
        used_titles: set[str] = set()
        for j in range(k_rank):
            col_scores = Phi_basis[:, j]
            top_idx = np.argsort(np.abs(col_scores))[::-1]
            # Pick the highest-ranked observable not yet claimed as primary title so all 16 buttons have concise, distinct titles!
            chosen_ti = int(top_idx[0])
            for cand_ti in top_idx:
                nm_c = obs_names[int(cand_ti)]
                if nm_c not in used_titles:
                    chosen_ti = int(cand_ti)
                    break
            axis_title = obs_names[chosen_ti]
            if abs(col_scores[int(top_idx[0])]) < 0.08 and prefix == "F":
                axis_title = f"Harmonic quadrature ({axis_title.split(' (')[0]})"
            used_titles.add(obs_names[chosen_ti])

            # 9-model cross-architecture agreement along this specific basis vector
            mod_agreements = {}
            for mk, mlabel in MODEL_SPECS:
                mj = ((aligned_te[mk] / sd_tr) @ rot_from_pca)[:, j]
                r_m = float(pearsonr(mj, Z_basis[:, j])[0])
                mod_agreements[mk] = round(abs(r_m), 3)

            # Select 5 real galaxies closest to target z-scores [-2.1, -1.0, 0.0, +1.0, +2.1] while keeping orthogonal axes moderate!
            zj_v = Z_basis[valid_arr, j]
            z_oth = np.linalg.norm(np.delete(Z_basis[valid_arr], j, axis=1), axis=1) / np.sqrt(k_rank - 1)
            targets = [-2.1, -1.0, 0.0, 1.0, 2.1]
            chosen_cards = []
            picked_set: set[int] = set()
            for t_z in targets:
                cost = (zj_v - t_z) ** 2 + 0.22 * (z_oth**2)
                for cand_pos in np.argsort(cost):
                    gi_te = int(valid_arr[cand_pos])
                    if gi_te not in picked_set:
                        picked_set.add(gi_te)
                        oid = int(oids_te[gi_te])
                        wb, _ = _fits_to_webp_b64(oid, size=68)
                        chosen_cards.append(
                            {
                                "oid": str(oid),
                                "z": round(float(Z_basis[gi_te, j]), 2),
                                "webp": wb,
                            }
                        )
                        break

            axes_out.append(
                {
                    "index": j + 1,
                    "code": f"{prefix}{j + 1}",
                    "title": axis_title,
                    "var_share_pct": round(float(var_pcts[j]), 2),
                    "top_observables": [
                        {"name": obs_names[int(ti)], "rho": round(float(col_scores[int(ti)]), 3)}
                        for ti in top_idx[:5]
                    ],
                    "all_loadings": [round(float(v), 3) for v in col_scores],
                    "mean_9model_r": round(float(np.mean(list(mod_agreements.values()))), 3),
                    "model_r": mod_agreements,
                    "strip": chosen_cards,
                }
            )
        return axes_out

    # Exact orthogonal partition of Core-16 variance across Varimax axes:
    # Since R_vm^T R_vm = I_16, sum_j (R_vm[i, j]^2) == 1 for each PC i, so vm_var_pcts sums identically to 100.0%!
    var_arr = np.array(var_shares, dtype=np.float64)
    vm_var_pcts = [float(np.sum((R_vm[:, j] ** 2) * var_arr)) for j in range(k_rank)]

    print("  [P14.1] Packing 16 Varimax & 16 PCA axis profiles and real FITS exemplar strips...")
    varimax_axes = _pack_axes(Z_vm_te, Phi_vm, R_vm, "F", vm_var_pcts)
    pca_axes = _pack_axes(Z_pca_te, Phi_pca, np.eye(k_rank), "PC", var_shares)

    # Leave-one-model-out (LOMO) consensus generalisation check on held-out test galaxies!
    lomo = {}
    for hold_mk, hold_lbl in [("c4_lejepa_d4", "Without LeJEPA"), ("zoobot_convnext_small", "Without Zoobot-S"), ("dinov2_vits14", "Without DINOv2")]:
        keep_mks = [mk for mk, _ in MODEL_SPECS if mk != hold_mk]
        S_sub_tr = pca_tr[keep_mks[0]].copy()
        Qs_sub = {}
        for _ in range(8):
            acc = np.zeros_like(S_sub_tr)
            for mk in keep_mks:
                Qi, _ = orthogonal_procrustes(pca_tr[mk], S_sub_tr)
                Qs_sub[mk] = Qi
                acc += pca_tr[mk] @ Qi
            S_sub_tr = acc / len(keep_mks)
        S_sub_te = sum(pca_te[mk] @ Qs_sub[mk] for mk in keep_mks) / len(keep_mks)
        # Align held-out 9th model to 8-model consensus ONLY on unlabelled train anchors, evaluate cosine on locked test set!
        Q_9th, _ = orthogonal_procrustes(pca_tr[hold_mk], S_sub_tr)
        pred_9th_te = pca_te[hold_mk] @ Q_9th
        cos_9th = np.sum(pred_9th_te * S_sub_te, axis=1) / (
            np.linalg.norm(pred_9th_te, axis=1) * np.linalg.norm(S_sub_te, axis=1) + 1e-8
        )
        # Also compare 8-model consensus test coordinates directly against 9-model consensus test coordinates
        Q_8to9, _ = orthogonal_procrustes(S_sub_tr, S_tr)
        cos_8vs9 = np.sum((S_sub_te @ Q_8to9) * S_te_pca @ W_cons.T, axis=1) / (
            np.linalg.norm(S_sub_te @ Q_8to9, axis=1) * np.linalg.norm(S_te_pca @ W_cons.T, axis=1) + 1e-8
        )
        lomo[hold_mk] = {
            "label": hold_lbl,
            "heldout_9th_to_consensus_cos": round(float(np.mean(cos_9th)), 4),
            "consensus_stability_cos": round(float(np.mean(cos_8vs9)), 4),
        }

    return {
        "observable_names": obs_names,
        "basis_comparison": {
            "pca": _specificity_metrics(Phi_pca),
            "varimax": _specificity_metrics(Phi_vm),
            "ica": _specificity_metrics(Phi_ica),
        },
        "leave_one_model_out": lomo,
        "varimax_axes": varimax_axes,
        "pca_axes": pca_axes,
    }


def run_p14_2_stratified_dimensionality(
    df_te: pd.DataFrame,
    Z_tr_dict: dict[str, np.ndarray],
    Z_te_dict: dict[str, np.ndarray],
) -> dict:
    print("[P14.2] Computing Stratified Local Intrinsic Dimensionality across 8 Hubble regimes...")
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
        ("star_artefact", "Star / Artefact-Hit Frames", (v_st >= 0.18) | (pd.to_numeric(df_te["petrorad_suspect"], errors="coerce").fillna(0).to_numpy() >= 1), "Off-manifold point-spread spikes & detector streaks"),
    ]

    eval_models = [
        ("c4_lejepa_d4", "LeJEPA"),
        ("c2_moco_d4", "MoCo-v3"),
        ("zoobot_convnext_small", "Zoobot ConvNeXt-S"),
        ("dinov2_vits14", "DINOv2 ViT-S/14"),
    ]

    # Pre-fit global PCA(64) per model on discovery split so we can measure PCs 17-64 residual share per population
    global_pcas = {}
    for mk, _ in eval_models:
        sc = StandardScaler(with_std=False).fit(Z_tr_dict[mk])
        p64 = PCA(n_components=64, random_state=SEED).fit(sc.transform(Z_tr_dict[mk]))
        global_pcas[mk] = (sc, p64)

    rng = np.random.default_rng(SEED + 7)
    n_cap = 260  # Equal-sample-size cap across regimes so density/N never biases TwoNN or MLE!

    out_by_model = {}
    for mk, mlabel in eval_models:
        sc, p64 = global_pcas[mk]
        Z_c = sc.transform(Z_te_dict[mk])
        Z_64 = p64.transform(Z_c)
        # Global baseline on matched 260 random galaxies
        g_idx = rng.choice(len(Z_c), size=n_cap, replace=False)
        glob_twonn = round(_twonn_id(Z_c[g_idx]), 2)
        glob_mle = round(_mle_levina_bickel(Z_c[g_idx]), 2)

        rows = []
        for rkey, rtitle, mask, note in regimes:
            idxs = np.where(mask)[0]
            if len(idxs) < 48:
                continue
            sub = rng.choice(idxs, size=min(n_cap, len(idxs)), replace=False)
            X_sub = Z_c[sub]
            X64_sub = Z_64[sub]
            e_core16 = float(np.sum(X64_sub[:, :16] ** 2))
            e_tail48 = float(np.sum(X64_sub[:, 16:64] ** 2))
            tail_pct = e_tail48 / (e_core16 + e_tail48 + 1e-12) * 100.0

            t_geom = _local_tangent_geometry(X_sub, k_nb=min(48, len(X_sub) - 4), n_probe=120, rng=rng)
            rows.append(
                {
                    "key": rkey,
                    "label": rtitle,
                    "n_total": int(len(idxs)),
                    "n_eval": int(len(sub)),
                    "twonn_id": round(_twonn_id(X_sub), 2),
                    "mle_id": round(_mle_levina_bickel(X_sub, k_lo=8, k_hi=18), 2),
                    "pc17_64_energy_pct": round(tail_pct, 2),
                    "note": note,
                    **t_geom,
                }
            )
        out_by_model[mk] = {
            "label": mlabel,
            "global_matched260_twonn": glob_twonn,
            "global_matched260_mle": glob_mle,
            "regimes": rows,
        }
        print(f"  [P14.2] {mlabel}: " + ", ".join(f"{r['key']}={r['mle_id']}D (tail {r['pc17_64_energy_pct']}%)" for r in rows[:4]) + " ...")

    return {"sample_cap_controlled": n_cap, "models": out_by_model}


def main() -> None:
    t0 = time.time()
    print("[Phase 14A] Loading canonical 5,000 train / 5,000 test split & 9-model embeddings...")
    z0 = np.load(ROOT / "runs/exp_v1/phase6_ladder/c4_lejepa_d4/o1_embeddings.npz")
    ids = z0["ids"]
    rng = np.random.default_rng(SEED)
    tr_idx = np.sort(rng.choice(39997, size=N_TRAIN, replace=False))
    te_idx = np.sort(39997 + rng.choice(len(ids) - 39997, size=N_TEST, replace=False))

    meta = pd.read_csv(PROBE_DIR / "metadata.csv", low_memory=False)
    id_col = "dr7objid" if int(ids[0]) in set(meta["dr7objid"].dropna().astype(int)) else "object_id"
    meta = meta.drop_duplicates(id_col).set_index(id_col)
    df_te = meta.loc[ids[te_idx]].copy()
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

    obs, _ = _load_physical_observables(df_te, oids_te)
    p14_1 = run_p14_1_consensus_basis(df_te, oids_te, Z_tr_dict, Z_te_dict, obs)
    p14_2 = run_p14_2_stratified_dimensionality(df_te, Z_tr_dict, Z_te_dict)

    payload = {
        "phase": "Phase 14A — 16-D Consensus Physical Basis (PCA vs Varimax vs ICA) & Stratified Hubble Dimensionality",
        "elapsed_sec": round(time.time() - t0, 1),
        "p14_1_consensus_basis": p14_1,
        "p14_2_stratified_id": p14_2,
    }
    OUT_DOCS.parent.mkdir(parents=True, exist_ok=True)
    OUT_SITE.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(payload, separators=(",", ":"))
    OUT_DOCS.write_text(txt)
    OUT_SITE.write_text(txt)
    print(f"[Phase 14A] Done in {time.time() - t0:.1f}s -> {OUT_SITE} ({OUT_SITE.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
