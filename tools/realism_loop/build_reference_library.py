#!/usr/bin/env python3
"""Build and verify the calibrated multi-survey reference library for the realism loop.

Implements Phase 2 of ``docs/realism_goal.md``:
- Extracts calibrated ``float32`` cutouts with full provenance (survey, bands, pixel scale,
  coordinates, physical units, source catalogue, licence, raw GZ2 votes / Gaia DR3 magnitudes).
- Covers all 15 categories / multi-band regimes:
  ``spirals``, ``flocculent``, ``barred``, ``ringed``, ``edge_on`` (incl. multi-band NGC 891,
  NGC 4565, NGC 5907, M104), ``ellipticals``, ``irregulars``, ``mergers`` (GZ2/Darg + Arp),
  ``shells_streams`` (GZ2 disturbed + MATLAS LSB), ``lenses`` (SLACS/SuGOHI/Legacy/Euclid/GZ2),
  ``bright_stars`` (ESA Gaia DR3 TAP across magnitudes + GZ2 star/bleed/trail artefacts),
  ``multiband_decals`` (DECaLS DR10 + HSC DR2 + Euclid Q1/ERO + 2MASS + unWISE),
  ``multiband_galex_uv`` (GALEX FUV/NUV co-registered with optical targets),
  ``mode_a_hst_jwst`` (PHANGS-HST/JWST NIRCam+MIRI, M31 PHAT, archival HST nearby galaxies),
  and ``s5_interior_mw`` (Milky Way interior in Gaia DR3 flux, Planck HFI dust, HI4PI, CO(1-0),
  Finkbeiner WHAM/SHASSA/VTSS H-alpha, 2MASS, unWISE + HST/JWST Orion/Carina/Eagle/NGC3603/30Dor).
- Enforces strict >120" sky-coordinate isolation between ``DEV`` and ``HOLDOUT`` across ALL
  categories and bands (and disjoint Galactic longitude sectors for wide-FOV S5 Milky Way tiles).
- Partitions ``HOLDOUT`` into disjoint rotation slices (``holdout_slice`` in ``{0, 1, 2}``) with
  >=50 images per slice in high-volume categories so rotating after 3 milestone uses is exact.
- Writes local cache to ``datasets/splat_realism_bench/`` (gitignored) and a lightweight
  provenance & SHA-256 lock summary to ``configs/realism_reference_summary.json`` (tracked).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import time
from typing import Any

from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
CUTOUT_DIR = BENCH_DIR / "cutouts_f32"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
HOLDOUT_SHA_PATH = BENCH_DIR / "holdout_sha256.txt"
SUMMARY_PATH = REPO_ROOT / "configs" / "realism_reference_summary.json"
PROBE_V2_ROOT = Path("/Volumes/X10 Pro/galaxy-jepa/raw/probe_v2")

HIPS2FITS_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
ESA_GAIA_TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"

MIN_DEV_HOLDOUT_SEP_ARCSEC = 120.0


def angular_sep_arcsec(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    """Vectorised haversine angular separation in arcseconds."""
    r1 = math.radians(ra1)
    d1 = math.radians(dec1)
    r2 = np.radians(ra2)
    d2 = np.radians(dec2)
    dr = r2 - r1
    dd = d2 - d1
    a = np.sin(dd * 0.5) ** 2 + math.cos(d1) * np.cos(d2) * (np.sin(dr * 0.5) ** 2)
    c = 2.0 * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))
    return np.degrees(c) * 3600.0


class CoordinateRegistry:
    """Tracks sky coordinates across all categories so DEV and HOLDOUT never share an object."""

    def __init__(self) -> None:
        self.coords_by_split: dict[str, list[tuple[float, float]]] = {"DEV": [], "HOLDOUT": []}

    def can_place(self, split: str, ra: float, dec: float, min_sep_arcsec: float = MIN_DEV_HOLDOUT_SEP_ARCSEC) -> bool:
        other = "HOLDOUT" if split == "DEV" else "DEV"
        pts = self.coords_by_split[other]
        if not pts:
            return True
        arr = np.asarray(pts, dtype=np.float64)
        seps = angular_sep_arcsec(ra, dec, arr[:, 0], arr[:, 1])
        return bool(np.all(seps > min_sep_arcsec))

    def register(self, split: str, ra: float, dec: float) -> None:
        self.coords_by_split[split].append((float(ra), float(dec)))


def clean_gz2_votes(row: pd.Series) -> dict[str, float]:
    """Extract raw GZ2 vote fractions (never reading _debiased or _flag columns)."""
    return {
        "f_smooth": round(float(row.get("t01_smooth_or_features_a01_smooth_fraction", 0.0)), 4),
        "f_feat": round(float(row.get("t01_smooth_or_features_a02_features_or_disk_fraction", 0.0)), 4),
        "f_star": round(float(row.get("t01_smooth_or_features_a03_star_or_artifact_fraction", 0.0)), 4),
        "f_edge": round(float(row.get("t02_edgeon_a04_yes_fraction", 0.0)), 4),
        "f_bar": round(float(row.get("t03_bar_a06_bar_fraction", 0.0)), 4),
        "f_spir": round(float(row.get("t04_spiral_a08_spiral_fraction", 0.0)), 4),
        "f_odd": round(float(row.get("t06_odd_a14_yes_fraction", 0.0)), 4),
        "f_ring": round(float(row.get("t08_odd_feature_a19_ring_fraction", 0.0)), 4),
        "f_lens": round(float(row.get("t08_odd_feature_a20_lens_or_arc_fraction", 0.0)), 4),
        "f_dist": round(float(row.get("t08_odd_feature_a21_disturbed_fraction", 0.0)), 4),
        "f_irreg": round(float(row.get("t08_odd_feature_a22_irregular_fraction", 0.0)), 4),
        "f_merg": round(float(row.get("t08_odd_feature_a24_merger_fraction", 0.0)), 4),
        "f_dust": round(float(row.get("t08_odd_feature_a38_dust_lane_fraction", 0.0)), 4),
        "f_arms_2": round(float(row.get("t11_arms_number_a32_2_fraction", 0.0)), 4),
        "f_arms_gt4": round(
            float(row.get("t11_arms_number_a36_more_than_4_fraction", 0.0))
            + float(row.get("t11_arms_number_a37_cant_tell_fraction", 0.0)),
            4,
        ),
    }


def load_local_sdss_fits(fits_path: Path) -> np.ndarray | None:
    """Read a calibrated (3, 256, 256) SDSS DR17 nanomaggy FITS file."""
    if not fits_path.is_file():
        return None
    try:
        with fits.open(fits_path, memmap=False) as hdul:
            data = hdul[0].data
            if data is None:
                return None
            arr = np.asarray(data, dtype=np.float32)
            if arr.shape != (3, 256, 256) or not np.isfinite(arr).all():
                return None
            if float(np.std(arr)) <= 1e-8:
                return None
            return arr
    except Exception:
        return None


def fetch_hips_stack(
    session: requests.Session,
    hips_list: list[str],
    ra: float,
    dec: float,
    fov_deg: float,
    px: int = 256,
    scale_factor: float = 1.0,
    retries: int = 3,
) -> np.ndarray | None:
    """Fetch a multi-band calibrated FITS stack (C, H, W) from CDS hips2fits."""
    planes: list[np.ndarray] = []
    for hips_id in hips_list:
        ok = False
        for attempt in range(retries):
            try:
                resp = session.get(
                    HIPS2FITS_URL,
                    params={
                        "hips": hips_id,
                        "width": px,
                        "height": px,
                        "fov": fov_deg,
                        "projection": "TAN",
                        "coordsys": "icrs",
                        "ra": ra,
                        "dec": dec,
                        "format": "fits",
                    },
                    timeout=22,
                )
                if resp.status_code == 200 and len(resp.content) > 512:
                    with fits.open(io.BytesIO(resp.content), memmap=False) as hdul:
                        raw = hdul[0].data
                        if raw is not None:
                            arr64 = np.asarray(raw, dtype=np.float64) * scale_factor
                            if arr64.ndim == 3:
                                arr64 = arr64[0]
                            finite_frac = float(np.isfinite(arr64).mean())
                            if arr64.shape == (px, px) and finite_frac >= 0.85:
                                med = float(np.nanmedian(arr64)) if finite_frac < 1.0 else 0.0
                                arr64 = np.where(np.isfinite(arr64), arr64, med)
                                if float(np.std(arr64)) > 1e-11:
                                    planes.append(arr64.astype(np.float32))
                                    ok = True
                                    break
            except Exception:
                pass
            time.sleep(0.35 * (attempt + 1))
        if not ok:
            return None
    return np.stack(planes, axis=0)


def save_or_reuse_cutout(uid: str, loader_fn: Any) -> tuple[str, tuple[int, ...]] | None:
    """Idempotently reuse existing valid .npy cutout or compute & save it."""
    rel = f"cutouts_f32/{uid}.npy"
    out_path = BENCH_DIR / rel
    if out_path.is_file():
        try:
            arr = np.load(out_path)
            if arr.dtype == np.float32 and arr.ndim == 3 and np.isfinite(arr).all() and float(np.std(arr.astype(np.float64))) > 1e-11:
                return rel, tuple(int(x) for x in arr.shape)
        except Exception:
            pass
    arr = loader_fn()
    if arr is None:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, arr.astype(np.float32))
    return rel, tuple(int(x) for x in arr.shape)


def query_gaia_bright_stars() -> list[dict[str, Any]]:
    """Query ESA Gaia DR3 TAP across magnitude bins G in [7.0, 14.2] inside SDSS/DECaLS/HSC/Euclid fields."""
    fields = [
        ("cosmos_hsc_decals", 150.119, 2.206, 1.4),
        ("sdss_ngp_1", 185.0, 15.0, 2.0),
        ("sdss_ngp_2", 215.0, 25.0, 2.0),
        ("sdss_stripe82", 35.0, 0.0, 2.0),
        ("euclid_edfn", 269.73, 66.02, 0.9),
        ("gama09_hsc", 135.0, 1.0, 1.5),
    ]
    stars: list[dict[str, Any]] = []
    session = requests.Session()
    for tag, ra0, dec0, rad_deg in fields:
        q = (
            "SELECT TOP 30 source_id, ra, dec, phot_g_mean_mag, bp_rp "
            "FROM gaiadr3.gaia_source "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra0}, {dec0}, {rad_deg})) "
            "AND phot_g_mean_mag BETWEEN 7.2 AND 14.2 "
            "AND bp_rp IS NOT NULL "
            "ORDER BY random_index ASC"
        )
        try:
            r = session.get(
                ESA_GAIA_TAP_URL,
                params={"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": q},
                timeout=12,
            )
            if r.status_code == 200:
                rows = r.json().get("data", [])
                for row in rows:
                    stars.append(
                        {
                            "field": tag,
                            "gaia_source_id": str(row[0]),
                            "ra": float(row[1]),
                            "dec": float(row[2]),
                            "gaia_g_mag": round(float(row[3]), 4),
                            "gaia_bp_rp": round(float(row[4]), 4),
                        }
                    )
        except Exception:
            continue
    return stars


# Curated astronomical reference targets with coordinates & literature provenance.
CANONICAL_EDGE_ON = [
    ("ngc891", 35.6392, 42.3491, 0.18, "HOLDOUT", 0),
    ("ngc4565", 189.0866, 25.9877, 0.22, "DEV", None),
    ("ngc5907", 228.9740, 56.3288, 0.18, "HOLDOUT", 1),
    ("m104_sombrero", 189.9976, -11.6231, 0.14, "HOLDOUT", 2),
    ("ngc4244", 184.3736, 37.8071, 0.20, "DEV", None),
    ("ngc4631_whale", 190.5334, 32.5415, 0.20, "HOLDOUT", 0),
    ("ngc5746", 221.2330, 1.9550, 0.12, "HOLDOUT", 1),
    ("ngc4013", 179.6307, 43.9466, 0.10, "HOLDOUT", 2),
]

ARP_MERGERS = [
    ("arp244_antennae", 180.4711, -18.8768, 0.08, "DEV", None),
    ("arp242_mice", 191.5424, 30.7316, 0.05, "HOLDOUT", 0),
    ("arp273_rose", 35.3799, 39.3764, 0.04, "HOLDOUT", 1),
    ("arp240", 204.9830, 0.8400, 0.04, "HOLDOUT", 2),
    ("arp256", 4.7120, -10.3610, 0.035, "DEV", None),
    ("arp271", 210.8540, -6.0690, 0.05, "HOLDOUT", 0),
    ("arp283", 141.9390, 49.2480, 0.045, "HOLDOUT", 1),
    ("arp295", 355.3710, -3.6670, 0.05, "HOLDOUT", 2),
    ("arp299_ngc3690", 172.1340, 58.5620, 0.04, "DEV", None),
    ("arp82_ngc2535", 122.8210, 25.2060, 0.05, "HOLDOUT", 0),
]

MATLAS_LSB_SHELLS = [
    ("ngc474_shells", 20.0279, 3.4153, 0.14, "DEV", None),
    ("ngc3923_shells", 177.7571, -28.8060, 0.14, "HOLDOUT", 0),
    ("ngc7600_shells", 349.7152, -7.5805, 0.10, "HOLDOUT", 1),
    ("ngc3640_shells", 170.2786, 3.2348, 0.12, "HOLDOUT", 2),
    ("ngc5557_lsb", 214.6071, 36.4936, 0.12, "DEV", None),
    ("ngc1216_shells", 46.8482, -9.6132, 0.08, "HOLDOUT", 0),
    ("ngc2865_shells", 140.8756, -23.1616, 0.10, "HOLDOUT", 1),
    ("ngc3032_lsb", 148.0341, 29.2363, 0.09, "HOLDOUT", 2),
    ("ngc3619_shells", 169.8400, 57.7578, 0.10, "DEV", None),
    ("ngc4636_lsb", 190.7078, 2.6878, 0.14, "HOLDOUT", 0),
    ("ngc5322_shells", 207.3133, 60.1904, 0.12, "HOLDOUT", 1),
    ("ngc4382_m85_shells", 186.3502, 18.1911, 0.14, "HOLDOUT", 2),
]

CONFIRMED_STRONG_LENSES = [
    ("slacs_j0946+1006", 146.7033, 10.1118, 0.018, "DEV", None),
    ("slacs_j1430+4105", 217.5076, 41.0932, 0.018, "HOLDOUT", 0),
    ("slacs_j1205+4910", 181.4185, 49.1748, 0.018, "HOLDOUT", 1),
    ("slacs_j0252+0039", 43.1887, 0.6662, 0.018, "HOLDOUT", 2),
    ("slacs_j0029-0055", 7.2825, -0.9311, 0.018, "DEV", None),
    ("slacs_j0728+3835", 112.0204, 38.5905, 0.018, "HOLDOUT", 0),
    ("slacs_j0959+0410", 149.9337, 4.1767, 0.018, "HOLDOUT", 1),
    ("slacs_j1627-0053", 246.9442, -0.8994, 0.018, "HOLDOUT", 2),
    ("cheshire_cat_lens", 159.6806, 48.8211, 0.035, "DEV", None),
    ("horseshoe_j1148+1930", 177.1369, 19.5009, 0.022, "HOLDOUT", 0),
    ("desi_lens_j0145-0455", 26.4404, -4.9312, 0.020, "HOLDOUT", 1),
    ("desi_lens_j0909+1833", 137.4190, 18.5580, 0.020, "HOLDOUT", 2),
    ("sugohi_cosmos_j1000+0212", 150.0525, 2.2072, 0.016, "HOLDOUT", 0),
    ("euclid_ngc6505_ring", 267.0238, 65.5346, 0.016, "HOLDOUT", 1),
]

MODE_A_NEARBY_GALAXIES = [
    # (name, ra, dec, sub_offsets_deg, split, holdout_slice)
    ("m51_whirlpool", 202.4696, 47.1953, [(0.0, 0.0), (0.022, 0.015), (-0.020, -0.018), (0.018, -0.022), (-0.018, 0.022)], "DEV", None),
    ("m74_ngc628_phangs", 24.1739, 15.7836, [(0.0, 0.0), (0.018, 0.012), (-0.016, 0.014), (0.012, -0.018), (-0.015, -0.015), (0.024, 0.0)], "HOLDOUT", 0),
    ("ngc1365_phangs", 53.4015, -36.1404, [(0.0, 0.0), (0.025, 0.018), (-0.024, -0.016), (0.020, -0.018)], "DEV", None),
    ("ngc1566_phangs", 65.0017, -54.9378, [(0.0, 0.0), (0.018, 0.014), (-0.018, -0.012), (0.016, -0.015), (-0.016, 0.015)], "HOLDOUT", 0),
    ("m101_pinwheel", 210.8023, 54.3489, [(0.0, 0.0), (0.035, 0.020), (-0.030, -0.022), (0.022, -0.030), (-0.025, 0.028), (0.042, -0.010), (-0.040, 0.010)], "HOLDOUT", 1),
    ("m83_southern_pinwheel", 204.2538, -29.8658, [(0.0, 0.0), (0.022, 0.016), (-0.020, -0.015), (0.018, -0.018), (-0.018, 0.018), (0.028, 0.0)], "HOLDOUT", 0),
    ("m81_bode", 148.8882, 69.0653, [(0.0, 0.0), (0.028, -0.022), (-0.025, 0.024), (0.020, 0.020)], "DEV", None),
    ("m82_cigar", 148.9685, 69.6797, [(0.0, 0.0), (0.015, 0.008), (-0.015, -0.008), (0.025, 0.012)], "HOLDOUT", 1),
    ("ngc4321_m100_phangs", 185.7289, 15.8223, [(0.0, 0.0), (0.018, 0.014), (-0.016, -0.014), (0.015, -0.015), (-0.015, 0.015)], "HOLDOUT", 0),
    ("ngc4254_m99_phangs", 184.7068, 14.4165, [(0.0, 0.0), (0.015, 0.012), (-0.014, -0.010), (0.014, -0.012), (-0.014, 0.012)], "HOLDOUT", 1),
    ("ngc3627_m66_phangs", 170.0625, 12.9915, [(0.0, 0.0), (0.016, -0.015), (-0.015, 0.016)], "DEV", None),
    ("ngc3351_m95_phangs", 160.9906, 11.7037, [(0.0, 0.0), (0.014, 0.012), (-0.014, -0.012), (0.014, -0.012)], "HOLDOUT", 0),
    ("ngc1300_barred", 49.9212, -19.4114, [(0.0, 0.0), (0.020, 0.008), (-0.020, -0.008), (0.012, 0.014), (-0.012, -0.014)], "HOLDOUT", 1),
    ("ngc1433_phangs", 55.5065, -47.2219, [(0.0, 0.0), (0.016, 0.012), (-0.016, -0.012), (0.015, -0.012)], "HOLDOUT", 0),
    ("ngc7496_phangs", 347.4470, -43.4278, [(0.0, 0.0), (0.010, -0.010), (-0.010, 0.010)], "HOLDOUT", 1),
    ("ic5332_phangs", 353.6145, -36.1011, [(0.0, 0.0), (0.014, 0.012), (-0.014, -0.012)], "DEV", None),
    ("m31_phat_brick1", 11.0950, 41.5200, [(0.0, 0.0), (0.030, 0.025), (0.060, 0.050), (0.090, 0.075), (0.120, 0.100), (0.045, 0.015), (0.015, 0.045), (0.075, 0.030)], "HOLDOUT", 0),
    ("m31_phat_brick2", 11.4200, 41.8800, [(0.0, 0.0), (0.030, 0.025), (0.060, 0.050), (0.090, 0.075), (0.120, 0.100), (0.045, 0.015), (0.015, 0.045), (0.075, 0.030)], "HOLDOUT", 1),
    ("m31_phat_brick3", 11.7200, 42.1500, [(0.0, 0.0), (0.028, 0.022), (-0.028, -0.022), (0.055, 0.044), (-0.055, -0.044), (0.030, -0.020)], "HOLDOUT", 1),
    ("m31_phat_dev", 10.8200, 41.3100, [(0.0, 0.0), (0.035, 0.028), (0.070, 0.056)], "DEV", None),
    ("ngc5055_sunflower", 198.9555, 42.0293, [(0.0, 0.0), (0.020, 0.012), (-0.020, -0.012), (0.015, -0.015)], "HOLDOUT", 0),
    ("ngc4826_blackeye", 194.1821, 21.6827, [(0.0, 0.0), (0.016, 0.010), (-0.016, -0.010)], "HOLDOUT", 1),
    ("ngc4736_m94", 192.7215, 41.1202, [(0.0, 0.0), (0.016, 0.014), (-0.016, -0.014), (0.014, -0.014)], "HOLDOUT", 0),
    ("ngc6946_fireworks", 308.7180, 60.1539, [(0.0, 0.0), (0.022, 0.018), (-0.022, -0.018), (0.018, -0.022)], "HOLDOUT", 1),
    ("ngc2997_spiral", 146.4116, -31.1911, [(0.0, 0.0), (0.018, 0.014), (-0.018, -0.014)], "HOLDOUT", 1),
]

S5_NEBULA_CLOSEUPS = [
    ("orion_m42", 83.8221, -5.3911, [(0.0, 0.0), (0.03, 0.02), (-0.02, -0.03)], "DEV", None),
    ("carina_ngc3372", 161.2650, -59.8667, [(0.0, 0.0), (0.04, 0.02), (-0.04, -0.02)], "HOLDOUT", 0),
    ("eagle_pillars_m16", 274.7007, -13.8072, [(0.0, 0.0), (0.02, 0.015)], "HOLDOUT", 1),
    ("ngc3603_starburst", 168.7779, -61.2606, [(0.0, 0.0), (0.015, -0.012)], "HOLDOUT", 0),
    ("30_doradus_tarantula", 84.6762, -69.1009, [(0.0, 0.0), (0.03, 0.02), (-0.025, -0.02)], "HOLDOUT", 1),
    ("lagoon_m8", 270.9210, -24.3870, [(0.0, 0.0), (0.03, -0.02)], "DEV", None),
    ("omega_m17", 275.1960, -16.1720, [(0.0, 0.0), (0.025, 0.02)], "HOLDOUT", 0),
    ("trifid_m20", 270.6580, -23.0300, [(0.0, 0.0)], "HOLDOUT", 1),
]


def build_sdss_selections(
    df: pd.DataFrame,
    reg: CoordinateRegistry,
) -> tuple[list[dict[str, Any]], dict[str, tuple[float, float, str, int | None]]]:
    """Select clean, provenance-verified local SDSS DR17 cutouts with 3 HOLDOUT slices of >=50 each."""
    # Sort deterministically by object_id hash so selection is reproducible and stratified.
    df = df.copy()
    df["obj_str"] = df["object_id"].astype(str)
    df["det_rank"] = df["obj_str"].apply(lambda s: int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16))
    df = df.sort_values("det_rank").reset_index(drop=True)

    category_Specs = [
        (
            "spirals",
            (df["t04_spiral_a08_spiral_fraction"] >= 0.85)
            & (df["t03_bar_a07_no_bar_fraction"] >= 0.70)
            & (df["t02_edgeon_a05_no_fraction"] >= 0.80)
            & (df["t11_arms_number_a32_2_fraction"] >= 0.55)
            & (df["petroRad_r"] >= 10.0),
            25,
            150,
        ),
        (
            "flocculent",
            (df["t04_spiral_a08_spiral_fraction"] >= 0.65)
            & (df["t02_edgeon_a05_no_fraction"] >= 0.75)
            & ((df["t11_arms_number_a36_more_than_4_fraction"] + df["t11_arms_number_a37_cant_tell_fraction"]) >= 0.65)
            & (df["petroRad_r"] >= 10.0),
            25,
            150,
        ),
        (
            "barred",
            (df["t03_bar_a06_bar_fraction"] >= 0.85)
            & (df["t02_edgeon_a05_no_fraction"] >= 0.80)
            & (df["petroRad_r"] >= 10.0),
            25,
            150,
        ),
        (
            "ringed",
            (df["t06_odd_a14_yes_fraction"] >= 0.45)
            & (df["t08_odd_feature_a19_ring_fraction"] >= 0.60)
            & (df["t08_odd_feature_a19_ring_count"] >= 10)
            & (df["petroRad_r"] >= 9.0),
            25,
            150,
        ),
        (
            "edge_on",
            (df["t02_edgeon_a04_yes_fraction"] >= 0.90) & (df["petroRad_r"] >= 11.0),
            25,
            150,
        ),
        (
            "ellipticals",
            (df["t01_smooth_or_features_a01_smooth_fraction"] >= 0.90)
            & (df["t06_odd_a15_no_fraction"] >= 0.85)
            & (df["petroRad_r"] >= 9.0),
            25,
            150,
        ),
        (
            "irregulars",
            (df["t06_odd_a14_yes_fraction"] >= 0.45)
            & (df["t08_odd_feature_a22_irregular_fraction"] >= 0.45)
            & (df["t08_odd_feature_a22_irregular_count"] >= 8),
            25,
            150,
        ),
        (
            "mergers",
            (df["t06_odd_a14_yes_fraction"] >= 0.50)
            & (df["t08_odd_feature_a24_merger_fraction"] >= 0.60)
            & (df["t08_odd_feature_a24_merger_count"] >= 10),
            22,
            150,
        ),
        (
            "shells_streams",
            (df["t06_odd_a14_yes_fraction"] >= 0.40)
            & (df["t08_odd_feature_a21_disturbed_fraction"] >= 0.45)
            & (df["t01_smooth_or_features_a01_smooth_fraction"] >= 0.35),
            22,
            147,
        ),
        (
            "lenses",
            (df["t08_odd_feature_a20_lens_or_arc_count"] >= 5)
            & (df["t08_odd_feature_a20_lens_or_arc_fraction"] >= 0.25),
            20,
            144,
        ),
        (
            "bright_stars",
            (df["t01_smooth_or_features_a03_star_or_artifact_fraction"] >= 0.42),
            20,
            114,
        ),
    ]

    used_obj_ids: set[str] = set()
    entries: list[dict[str, Any]] = []
    # Keep track of selected objects so DECaLS / GALEX multi-band follow-ups share the exact same split!
    shared_targets: dict[str, tuple[float, float, str, int | None]] = {}

    for cat, mask, n_dev, n_hold in category_Specs:
        sub = df[mask]
        got_dev = 0
        got_hold = 0
        for _, row in sub.iterrows():
            if got_dev >= n_dev and got_hold >= n_hold:
                break
            oid = str(row["obj_str"])
            if oid in used_obj_ids:
                continue
            ra = float(row["ra"])
            dec = float(row["dec"])
            want_split = "DEV" if got_dev < n_dev else "HOLDOUT"
            if not reg.can_place(want_split, ra, dec):
                continue
            fits_path = PROBE_V2_ROOT / f"{oid}.fits"
            uid = f"sdss_{cat}_{oid}"
            saved = save_or_reuse_cutout(uid, lambda p=fits_path: load_local_sdss_fits(p))
            if saved is None:
                continue
            rel_path, shape = saved
            used_obj_ids.add(oid)
            reg.register(want_split, ra, dec)
            h_slice: int | None = None
            if want_split == "DEV":
                got_dev += 1
            else:
                h_slice = got_hold % 3
                got_hold += 1
            entry = {
                "uid": uid,
                "object_id": oid,
                "category": cat,
                "mode": "mode_b",
                "survey": "sdss_dr17",
                "bands": ["sdss.g", "sdss.r", "sdss.i"],
                "flux_units": "nanomaggies",
                "pixel_scale_arcsec": 0.396,
                "cutout_px": shape[1],
                "fov_deg": round(shape[1] * 0.396 / 3600.0, 6),
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "specz": round(float(row["specz"]), 6) if pd.notna(row.get("specz")) else None,
                "petroRad_r": round(float(row["petroRad_r"]), 4) if pd.notna(row.get("petroRad_r")) else None,
                "modelMag_r": round(float(row["modelMag_r"]), 4) if pd.notna(row.get("modelMag_r")) else None,
                "gz2_raw_votes": clean_gz2_votes(row),
                "source_catalogue": "SDSS DR17 PhotoObjAll x GZ2 zoo2MainSpecz (raw votes only)",
                "licence": "CC-BY-4.0 (SDSS-IV / Galaxy Zoo 2)",
                "split": want_split,
                "holdout_slice": h_slice,
                "npy_path": rel_path,
            }
            entries.append(entry)
            if cat in ("spirals", "barred", "ellipticals", "edge_on", "ringed", "flocculent") and len(shared_targets) < 520:
                shared_targets[f"{cat}_{oid}"] = (ra, dec, want_split, h_slice)
        print(f"[SDSS] {cat:16s}: DEV={got_dev:3d} HOLDOUT={got_hold:3d}")

    return entries, shared_targets


def build_remote_jobs(
    reg: CoordinateRegistry,
    shared_targets: dict[str, tuple[float, float, str, int | None]],
) -> list[dict[str, Any]]:
    """Assemble deterministic remote CDS hips2fits + ESA Gaia DR3 cutout jobs."""
    jobs: list[dict[str, Any]] = []

    def add_job(
        uid: str,
        cat: str,
        mode: str,
        survey: str,
        hips_list: list[str],
        bands: list[str],
        flux_units: str,
        ra: float,
        dec: float,
        fov_deg: float,
        px: int,
        split: str,
        h_slice: int | None,
        source_cat: str,
        licence: str,
        extra: dict[str, Any] | None = None,
        scale_factor: float = 1.0,
        wide_fov: bool = False,
        already_registered: bool = False,
    ) -> None:
        if not wide_fov and not already_registered:
            if not reg.can_place(split, ra, dec):
                return
            reg.register(split, ra, dec)
        job = {
            "uid": uid,
            "category": cat,
            "mode": mode,
            "survey": survey,
            "hips_list": hips_list,
            "bands": bands,
            "flux_units": flux_units,
            "ra": round(float(ra), 6),
            "dec": round(float(dec), 6),
            "fov_deg": round(float(fov_deg), 6),
            "px": px,
            "pixel_scale_arcsec": round(float(fov_deg) * 3600.0 / px, 4),
            "split": split,
            "holdout_slice": h_slice,
            "source_catalogue": source_cat,
            "licence": licence,
            "scale_factor": scale_factor,
            "wide_fov": wide_fov,
            "extra": extra or {},
        }
        jobs.append(job)

    # 1. Co-registered DECaLS DR10 (g, r, z) + GALEX GR6/7 (FUV, NUV) + 2MASS/unWISE on shared SDSS galaxies
    shared_items = list(shared_targets.items())
    decals_dev, decals_hold = 0, 0
    galex_dev, galex_hold = 0, 0
    for key, (ra, dec, split, h_slice) in shared_items:
        base_cat, oid = key.split("_", 1)
        need_decals = (split == "DEV" and decals_dev < 30) or (split == "HOLDOUT" and decals_hold < 195)
        if need_decals:
            add_job(
                uid=f"decals_multiband_{base_cat}_{oid}",
                cat="multiband_decals",
                mode="mode_b",
                survey="decals_dr10",
                hips_list=[
                    "CDS/P/DESI-Legacy-Surveys/DR10/g",
                    "CDS/P/DESI-Legacy-Surveys/DR10/r",
                    "CDS/P/DESI-Legacy-Surveys/DR10/z",
                ],
                bands=["decals.g", "decals.r", "decals.z"],
                flux_units="nanomaggies",
                ra=ra,
                dec=dec,
                fov_deg=256 * 0.262 / 3600.0,
                px=256,
                split=split,
                h_slice=h_slice,
                source_cat="DESI Legacy Imaging Surveys DR10 x GZ2 co-registered",
                licence="CC-BY-4.0 (Legacy Surveys DR10)",
                extra={"paired_object_id": oid, "paired_morphology": base_cat},
                already_registered=True,
            )
            if split == "DEV":
                decals_dev += 1
            else:
                decals_hold += 1

        need_galex = (split == "DEV" and galex_dev < 24) or (split == "HOLDOUT" and galex_hold < 135)
        if need_galex and base_cat in ("spirals", "barred", "ellipticals", "ringed", "flocculent"):
            add_job(
                uid=f"galex_uv_{base_cat}_{oid}",
                cat="multiband_galex_uv",
                mode="mode_b",
                survey="galex_gr6_7",
                hips_list=["CDS/P/GALEXGR6_7/FUV", "CDS/P/GALEXGR6_7/NUV"],
                bands=["galex.FUV", "galex.NUV"],
                flux_units="counts_per_sec",
                ra=ra,
                dec=dec,
                fov_deg=128 * 1.5 / 3600.0,
                px=128,
                split=split,
                h_slice=(h_slice % 2 if h_slice is not None else None),
                source_cat="GALEX GR6/7 AIS/MIS co-registered with SDSS/GZ2",
                licence="Public Domain (NASA/STScI/CDS GALEX GR6/7)",
                extra={"paired_object_id": oid, "paired_morphology": base_cat},
                already_registered=True,
            )
            if split == "DEV":
                galex_dev += 1
            else:
                galex_hold += 1

    # 2. Euclid Q1 / ERO (VIS + NISP.Y + NISP.J) and HSC DR2 (g, r, i) in multiband_decals & galaxy categories
    euclid_targets = [
        ("ic342_core", 56.7021, 68.0961, 0.035, "CDS/P/Euclid/ERO", "DEV", None),
        ("ic342_arm_n", 56.7450, 68.1350, 0.030, "CDS/P/Euclid/ERO", "DEV", None),
        ("ngc2403_core", 114.2142, 65.6026, 0.035, "CDS/P/Euclid/ERO", "HOLDOUT", 0),
        ("ngc2403_arm_w", 114.1650, 65.6180, 0.030, "CDS/P/Euclid/ERO", "HOLDOUT", 0),
        ("ngc6822_irreg", 296.2358, -14.7892, 0.035, "CDS/P/Euclid/ERO", "HOLDOUT", 1),
        ("perseus_ngc1275", 49.9507, 41.5117, 0.030, "CDS/P/Euclid/ERO", "HOLDOUT", 2),
        ("perseus_ngc1272", 49.8387, 41.4906, 0.025, "CDS/P/Euclid/ERO", "HOLDOUT", 2),
        ("edfn_field1", 269.7300, 66.0200, 0.022, "CDS/P/Euclid/Q1", "HOLDOUT", 0),
        ("edfn_field2", 269.4500, 65.8500, 0.022, "CDS/P/Euclid/Q1", "HOLDOUT", 1),
        ("edfn_field3", 270.0500, 66.1500, 0.022, "CDS/P/Euclid/Q1", "DEV", None),
    ]
    for name, ra, dec, fov, prefix, split, h_slice in euclid_targets:
        add_job(
            uid=f"euclid_{name}",
            cat="multiband_decals",
            mode="mode_b",
            survey="euclid_q1_ero",
            hips_list=[f"{prefix}/VIS", f"{prefix}/NISP.Y", f"{prefix}/NISP.H"],
            bands=["euclid.VIS", "euclid.Y", "euclid.H"],
            flux_units="calibrated_ADU",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="ESA Euclid Q1 / ERO Public Release (CDS HiPS)",
            licence="CC-BY-SA-3.0-IGO (ESA Euclid Consortium)",
        )

    hsc_targets = [
        ("cosmos_sp1", 150.1192, 2.2058, "DEV", None),
        ("cosmos_sp2", 150.0580, 2.3120, "HOLDOUT", 0),
        ("cosmos_sp3", 150.2450, 2.1150, "HOLDOUT", 1),
        ("cosmos_sp4", 149.9120, 2.0450, "HOLDOUT", 2),
        ("cosmos_sp5", 150.3350, 2.3850, "HOLDOUT", 0),
        ("cosmos_sp6", 149.8400, 2.2950, "HOLDOUT", 1),
        ("gama09_1", 135.1250, 1.1500, "HOLDOUT", 2),
        ("gama09_2", 135.4200, 1.3200, "DEV", None),
    ]
    for name, ra, dec, split, h_slice in hsc_targets:
        add_job(
            uid=f"hsc_dr2_{name}",
            cat="multiband_decals",
            mode="mode_b",
            survey="hsc_dr2",
            hips_list=["CDS/P/HSC/DR2/wide/g", "CDS/P/HSC/DR2/wide/r", "CDS/P/HSC/DR2/wide/i"],
            bands=["hsc.g", "hsc.r", "hsc.i"],
            flux_units="calibrated_flux",
            ra=ra,
            dec=dec,
            fov_deg=256 * 0.168 / 3600.0,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="Hyper Suprime-Cam Subaru Strategic Program DR2 Wide",
            licence="HSC-SSP Public Data Release Policy (NAOJ)",
        )

    # 3. Canonical Edge-On Galaxies (NGC 891, NGC 4565, NGC 5907, M104 + 4 peers) across NIR (2MASS) & MIR (unWISE) & Optical
    for name, ra, dec, fov, split, h_slice in CANONICAL_EDGE_ON:
        add_job(
            uid=f"edgeon_2mass_{name}",
            cat="edge_on",
            mode="mode_b",
            survey="twomass_jhk",
            hips_list=["CDS/P/2MASS/J", "CDS/P/2MASS/H", "CDS/P/2MASS/K"],
            bands=["2mass.J", "2mass.H", "2mass.K"],
            flux_units="DN",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="2MASS Extended Source Atlas (Canonical Edge-On Benchmark)",
            licence="Public Domain (NASA/IPAC 2MASS)",
            extra={"target_name": name},
        )
        # Same physical galaxy -> register under same split without failing self-distance
        jobs.append(
            {
                "uid": f"edgeon_unwise_{name}",
                "category": "edge_on",
                "mode": "mode_b",
                "survey": "unwise_w1w2",
                "hips_list": ["CDS/P/unWISE/W1", "CDS/P/unWISE/W2"],
                "bands": ["wise.W1", "wise.W2"],
                "flux_units": "Vega_nanomaggies",
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "fov_deg": round(fov, 6),
                "px": 256,
                "pixel_scale_arcsec": round(fov * 3600.0 / 256, 4),
                "split": split,
                "holdout_slice": h_slice,
                "source_catalogue": "unWISE Coadds (Lang 2014 / Meisner+19 Canonical Edge-On)",
                "licence": "Public Domain / CC-BY-4.0 (unWISE)",
                "scale_factor": 1.0,
                "wide_fov": False,
                "extra": {"target_name": name},
            }
        )

    # 4. Arp Atlas Mergers, MATLAS LSB Shells, and Confirmed Strong Lenses in DECaLS DR10
    for name, ra, dec, fov, split, h_slice in ARP_MERGERS:
        add_job(
            uid=f"decals_merger_{name}",
            cat="mergers",
            mode="mode_b",
            survey="decals_dr10",
            hips_list=[
                "CDS/P/DESI-Legacy-Surveys/DR10/g",
                "CDS/P/DESI-Legacy-Surveys/DR10/r",
                "CDS/P/DESI-Legacy-Surveys/DR10/z",
            ],
            bands=["decals.g", "decals.r", "decals.z"],
            flux_units="nanomaggies",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="Arp Atlas of Peculiar Galaxies in DESI Legacy Surveys DR10",
            licence="CC-BY-4.0 (Legacy Surveys DR10)",
            extra={"target_name": name},
        )

    for name, ra, dec, fov, split, h_slice in MATLAS_LSB_SHELLS:
        add_job(
            uid=f"decals_lsb_{name}",
            cat="shells_streams",
            mode="mode_b",
            survey="decals_dr10",
            hips_list=[
                "CDS/P/DESI-Legacy-Surveys/DR10/g",
                "CDS/P/DESI-Legacy-Surveys/DR10/r",
                "CDS/P/DESI-Legacy-Surveys/DR10/z",
            ],
            bands=["decals.g", "decals.r", "decals.z"],
            flux_units="nanomaggies",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="MATLAS / Duc et al. Deep LSB Tidal Shell Atlas in DECaLS DR10",
            licence="CC-BY-4.0 (Legacy Surveys DR10)",
            extra={"target_name": name},
        )

    for name, ra, dec, fov, split, h_slice in CONFIRMED_STRONG_LENSES:
        hips = (
            ["CDS/P/Euclid/ERO/VIS", "CDS/P/Euclid/ERO/NISP.Y", "CDS/P/Euclid/ERO/NISP.H"]
            if "euclid" in name
            else [
                "CDS/P/DESI-Legacy-Surveys/DR10/g",
                "CDS/P/DESI-Legacy-Surveys/DR10/r",
                "CDS/P/DESI-Legacy-Surveys/DR10/z",
            ]
        )
        bands = ["euclid.VIS", "euclid.Y", "euclid.H"] if "euclid" in name else ["decals.g", "decals.r", "decals.z"]
        survey = "euclid_q1_ero" if "euclid" in name else "decals_dr10"
        add_job(
            uid=f"lens_{name}",
            cat="lenses",
            mode="mode_b",
            survey=survey,
            hips_list=hips,
            bands=bands,
            flux_units="calibrated_flux",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=split,
            h_slice=h_slice,
            source_cat="SLACS / SuGOHI / DESI Strong Lens Literature Confirmed Systems",
            licence="CC-BY-4.0 (Legacy Surveys DR10 / ESA Euclid)",
            extra={"target_name": name},
        )

    # 5. Gaia DR3 Bright Foreground Stars across magnitudes G in [7.2, 14.2] in DECaLS DR10 & HSC DR2 & Euclid Q1
    gaia_stars = query_gaia_bright_stars()
    print(f"[Gaia DR3 TAP] Retrieved {len(gaia_stars)} bright stars across magnitude bins.")
    g_dev, g_hold = 0, 0
    for st in gaia_stars:
        ra = st["ra"]
        dec = st["dec"]
        want_split = "DEV" if g_dev < 14 else "HOLDOUT"
        if want_split == "HOLDOUT" and g_hold >= 60:
            continue
        if not reg.can_place(want_split, ra, dec):
            continue
        h_slice = None if want_split == "DEV" else (g_hold % 3)
        field = st["field"]
        if field == "euclid_edfn":
            survey, hips, bands, fov = (
                "euclid_q1_ero",
                ["CDS/P/Euclid/Q1/VIS", "CDS/P/Euclid/Q1/NISP.Y", "CDS/P/Euclid/Q1/NISP.H"],
                ["euclid.VIS", "euclid.Y", "euclid.H"],
                256 * 0.10 / 3600.0,
            )
        elif "hsc" in field and (g_hold + g_dev) % 2 == 1:
            survey, hips, bands, fov = (
                "hsc_dr2",
                ["CDS/P/HSC/DR2/wide/g", "CDS/P/HSC/DR2/wide/r", "CDS/P/HSC/DR2/wide/i"],
                ["hsc.g", "hsc.r", "hsc.i"],
                256 * 0.168 / 3600.0,
            )
        else:
            survey, hips, bands, fov = (
                "decals_dr10",
                [
                    "CDS/P/DESI-Legacy-Surveys/DR10/g",
                    "CDS/P/DESI-Legacy-Surveys/DR10/r",
                    "CDS/P/DESI-Legacy-Surveys/DR10/z",
                ],
                ["decals.g", "decals.r", "decals.z"],
                256 * 0.262 / 3600.0,
            )
        add_job(
            uid=f"gaia_star_{survey}_{st['gaia_source_id']}",
            cat="bright_stars",
            mode="mode_b",
            survey=survey,
            hips_list=hips,
            bands=bands,
            flux_units="calibrated_flux",
            ra=ra,
            dec=dec,
            fov_deg=fov,
            px=256,
            split=want_split,
            h_slice=h_slice,
            source_cat="ESA Gaia DR3 Bright Star Selection (phot_g_mean_mag 7.2-14.2)",
            licence="CC-BY-4.0 (ESA Gaia DR3 / Legacy Surveys / HSC / Euclid)",
            extra={
                "gaia_source_id": st["gaia_source_id"],
                "gaia_g_mag": st["gaia_g_mag"],
                "gaia_bp_rp": st["gaia_bp_rp"],
            },
        )
        if want_split == "DEV":
            g_dev += 1
        else:
            g_hold += 1

    # 6. Mode A Super-Resolution: PHANGS-HST, PHANGS-JWST NIRCam + MIRI, M31 PHAT, Archival HST
    for name, ra0, dec0, offsets, split, h_slice in MODE_A_NEARBY_GALAXIES:
        if not reg.can_place(split, ra0, dec0):
            continue
        reg.register(split, ra0, dec0)
        for idx, (dra, ddec) in enumerate(offsets):
            ra = ra0 + dra
            dec = dec0 + ddec
            if "m31_phat" in name:
                hips = ["CDS/P/HST/PHAT/F336W", "CDS/P/HST/PHAT/F475W", "CDS/P/HST/PHAT/F814W"]
                bands = ["hst.F336W", "hst.F475W", "hst.F814W"]
                survey = "hst_phat"
                fov = 256 * 0.05 / 3600.0
            else:
                hips = ["CDS/P/HST/B", "CDS/P/HST/V", "CDS/P/HST/I"]
                bands = ["hst.B", "hst.V", "hst.I"]
                survey = "hst_archival"
                fov = 256 * 0.05 / 3600.0
            jobs.append(
                {
                    "uid": f"modea_hst_{name}_p{idx}",
                    "category": "mode_a_hst_jwst",
                    "mode": "mode_a",
                    "survey": survey,
                    "hips_list": hips,
                    "bands": bands,
                    "flux_units": "electrons_per_sec",
                    "ra": round(ra, 6),
                    "dec": round(dec, 6),
                    "fov_deg": round(fov, 6),
                    "px": 256,
                    "pixel_scale_arcsec": round(fov * 3600.0 / 256, 4),
                    "split": split,
                    "holdout_slice": h_slice,
                    "source_catalogue": "MAST / PHANGS-HST / PHAT High-Resolution Nearby Galaxy Archive",
                    "licence": "Public Domain (NASA/STScI MAST)",
                    "scale_factor": 1.0,
                    "wide_fov": False,
                    "extra": {"target_name": name, "pointing": idx},
                }
            )
            if "phangs" in name and idx < 2:
                # Co-registered JWST NIRCam F200W + MIRI 7.7-21um
                jobs.append(
                    {
                        "uid": f"modea_jwst_{name}_p{idx}",
                        "category": "mode_a_hst_jwst",
                        "mode": "mode_a",
                        "survey": "jwst_phangs",
                        "hips_list": ["CDS/P/JWST/F200W", "ESAVO/P/JWST/P/MIRI_Imaging"],
                        "bands": ["jwst.F200W", "jwst.MIRI"],
                        "flux_units": "MJy_per_sr",
                        "ra": round(ra, 6),
                        "dec": round(dec, 6),
                        "fov_deg": round(256 * 0.063 / 3600.0, 6),
                        "px": 256,
                        "pixel_scale_arcsec": 0.063,
                        "split": split,
                        "holdout_slice": h_slice,
                        "source_catalogue": "PHANGS-JWST Treasury (Lee et al. 2023 NIRCam + MIRI)",
                        "licence": "Public Domain (NASA/ESA/CSA/STScI MAST)",
                        "scale_factor": 1.0,
                        "wide_fov": False,
                        "extra": {"target_name": name, "pointing": idx},
                    }
                )

    # 7. S5 Interior Milky Way Panoramas (Disjoint Galactic longitude sectors) + Close-Up Nebulae
    # DEV Galactic sectors: l in {30, 50, 210, 235}, b in {0, +5}
    # HOLDOUT Galactic sectors: strictly disjoint longitudes >= 25 deg from DEV sectors
    mw_sectors = [
        (30.0, 0.0, "DEV", None),
        (50.0, 0.0, "DEV", None),
        (210.0, 0.0, "DEV", None),
        (235.0, 5.0, "DEV", None),
        (0.0, 0.0, "HOLDOUT", 0),
        (350.0, 0.0, "HOLDOUT", 0),
        (80.0, 0.0, "HOLDOUT", 0),
        (95.0, 0.0, "HOLDOUT", 0),
        (110.0, 2.0, "HOLDOUT", 0),
        (130.0, -4.0, "HOLDOUT", 0),
        (145.0, 0.0, "HOLDOUT", 0),
        (160.0, -3.0, "HOLDOUT", 0),
        (175.0, 0.0, "HOLDOUT", 1),
        (265.0, 0.0, "HOLDOUT", 1),
        (275.0, 0.0, "HOLDOUT", 1),
        (290.0, -2.0, "HOLDOUT", 1),
        (305.0, 0.0, "HOLDOUT", 1),
        (315.0, 2.0, "HOLDOUT", 1),
        (325.0, 4.0, "HOLDOUT", 1),
        (338.0, -2.0, "HOLDOUT", 1),
        (0.0, 14.0, "HOLDOUT", 0),
        (350.0, -14.0, "HOLDOUT", 1),
        (95.0, 15.0, "HOLDOUT", 0),
        (290.0, -15.0, "HOLDOUT", 1),
        (130.0, 16.0, "HOLDOUT", 0),
        (325.0, -16.0, "HOLDOUT", 1),
    ]
    mw_modalities = [
        (
            "gaia_dr3_flux",
            [
                "CDS/P/DM/flux-Bp/I/355/gaiadr3",
                "CDS/P/DM/flux-G/I/355/gaiadr3",
                "CDS/P/DM/flux-Rp/I/355/gaiadr3",
            ],
            ["gaia.Bp", "gaia.G", "gaia.Rp"],
            "e_per_s_arcmin2",
            1.0e-5,
            10.0,
            128,
            "ESA Gaia DR3 All-Sky Calibrated Photometric Flux Map",
            "CC-BY-4.0 (ESA Gaia Consortium / CDS)",
        ),
        (
            "planck_hfi_dust",
            ["CDS/P/PLANCK/R3/HFI353", "CDS/P/PLANCK/R3/HFI545", "CDS/P/PLANCK/R3/HFI857"],
            ["planck.353GHz", "planck.545GHz", "planck.857GHz"],
            "MJy_per_sr",
            1.0,
            12.0,
            128,
            "ESA Planck PR3 HFI Thermal Dust Emission Maps",
            "ESA Planck Legacy Archive Open Licence",
        ),
        (
            "ism_hi_co_halpha",
            ["CDS/P/HI4PI/NHI", "CDS/P/PlanckRevised/CO10", "CDS/P/Finkbeiner"],
            ["hi4pi.NHI_1e20", "planck.CO10", "wham_shassa.Halpha"],
            "mixed_1e20cm2_Kkms_R",
            1.0e-20,  # Note: applied per-plane below via special handler so only NHI > 1e15 is scaled
            12.0,
            128,
            "HI4PI Collaboration + Planck CO(1-0) + Finkbeiner (WHAM/SHASSA/VTSS) H-alpha",
            "CC-BY-4.0 / Public Archive (CDS)",
        ),
        (
            "twomass_mw_plane",
            ["CDS/P/2MASS/J", "CDS/P/2MASS/H", "CDS/P/2MASS/K"],
            ["2mass.J", "2mass.H", "2mass.K"],
            "DN",
            1.0,
            0.35,
            256,
            "2MASS Galactic Plane Resolved Star & Dust Rift Cutouts",
            "Public Domain (NASA/IPAC 2MASS)",
        ),
    ]
    for glon, glat, split, h_slice in mw_sectors:
        sc = SkyCoord(l=glon * u.deg, b=glat * u.deg, frame="galactic").icrs
        ra = float(sc.ra.deg)
        dec = float(sc.dec.deg)
        tag = f"l{int(round(glon)):03d}_b{int(round(glat)):+03d}".replace("+", "p").replace("-", "m")
        for mod_name, hips, bands, units, sfac, fov, px, scat, lic in mw_modalities:
            add_job(
                uid=f"s5_mw_{mod_name}_{tag}",
                cat="s5_interior_mw",
                mode="mode_a",
                survey=mod_name,
                hips_list=hips,
                bands=bands,
                flux_units=units,
                ra=ra,
                dec=dec,
                fov_deg=fov,
                px=px,
                split=split,
                h_slice=h_slice,
                source_cat=scat,
                licence=lic,
                scale_factor=sfac,
                wide_fov=(fov >= 2.0),
                extra={"gal_l_deg": glon, "gal_b_deg": glat},
            )

    # Close-up Galactic/LMC H II nebulae (Orion, Carina, Eagle/Pillars, NGC 3603, 30 Dor, Lagoon, Omega, Trifid)
    for name, ra0, dec0, offsets, split, h_slice in S5_NEBULA_CLOSEUPS:
        if not reg.can_place(split, ra0, dec0):
            continue
        reg.register(split, ra0, dec0)
        for idx, (dra, ddec) in enumerate(offsets):
            ra = ra0 + dra
            dec = dec0 + ddec
            jobs.append(
                {
                    "uid": f"s5_nebula_2mass_{name}_p{idx}",
                    "category": "s5_interior_mw",
                    "mode": "mode_a",
                    "survey": "twomass_nebula",
                    "hips_list": ["CDS/P/2MASS/J", "CDS/P/2MASS/H", "CDS/P/2MASS/K"],
                    "bands": ["2mass.J", "2mass.H", "2mass.K"],
                    "flux_units": "DN",
                    "ra": round(ra, 6),
                    "dec": round(dec, 6),
                    "fov_deg": 0.14,
                    "px": 256,
                    "pixel_scale_arcsec": round(0.14 * 3600.0 / 256, 4),
                    "split": split,
                    "holdout_slice": h_slice,
                    "source_catalogue": "2MASS / Galactic & LMC H II Region Close-Up Benchmark",
                    "licence": "Public Domain (NASA/IPAC 2MASS)",
                    "scale_factor": 1.0,
                    "wide_fov": False,
                    "extra": {"target_name": name, "pointing": idx},
                }
            )
            jobs.append(
                {
                    "uid": f"s5_nebula_hst_{name}_p{idx}",
                    "category": "s5_interior_mw",
                    "mode": "mode_a",
                    "survey": "hst_archival",
                    "hips_list": ["CDS/P/HST/V", "CDS/P/HST/I"],
                    "bands": ["hst.V", "hst.I"],
                    "flux_units": "electrons_per_sec",
                    "ra": round(ra, 6),
                    "dec": round(dec, 6),
                    "fov_deg": 256 * 0.08 / 3600.0,
                    "px": 256,
                    "pixel_scale_arcsec": 0.08,
                    "split": split,
                    "holdout_slice": h_slice,
                    "source_catalogue": "MAST HST Archival H II Nebula Close-Up (Orion/Carina/Eagle/NGC3603/30Dor)",
                    "licence": "Public Domain (NASA/STScI MAST)",
                    "scale_factor": 1.0,
                    "wide_fov": False,
                    "extra": {"target_name": name, "pointing": idx},
                }
            )

    return jobs


def execute_remote_job(job: dict[str, Any]) -> dict[str, Any] | None:
    """Worker function for threaded remote HiPS cutout fetching with per-band scaling."""
    session = requests.Session()
    uid = job["uid"]

    def _loader() -> np.ndarray | None:
        if job["survey"] == "ism_hi_co_halpha":
            p0 = fetch_hips_stack(session, ["CDS/P/HI4PI/NHI"], job["ra"], job["dec"], job["fov_deg"], job["px"], scale_factor=1.0e-20)
            p1 = fetch_hips_stack(session, ["CDS/P/PlanckRevised/CO10"], job["ra"], job["dec"], job["fov_deg"], job["px"], scale_factor=1.0)
            p2 = fetch_hips_stack(session, ["CDS/P/Finkbeiner"], job["ra"], job["dec"], job["fov_deg"], job["px"], scale_factor=1.0)
            if p0 is None or p1 is None or p2 is None:
                return None
            return np.concatenate([p0, p1, p2], axis=0)
        return fetch_hips_stack(
            session,
            job["hips_list"],
            job["ra"],
            job["dec"],
            job["fov_deg"],
            job["px"],
            scale_factor=job["scale_factor"],
        )

    saved = save_or_reuse_cutout(uid, _loader)
    if saved is None:
        return None
    rel_path, shape = saved
    entry = {
        "uid": uid,
        "object_id": job["extra"].get("paired_object_id") or job["extra"].get("gaia_source_id") or job["extra"].get("target_name") or uid,
        "category": job["category"],
        "mode": job["mode"],
        "survey": job["survey"],
        "bands": job["bands"],
        "flux_units": job["flux_units"],
        "pixel_scale_arcsec": job["pixel_scale_arcsec"],
        "cutout_px": shape[1],
        "fov_deg": job["fov_deg"],
        "ra": job["ra"],
        "dec": job["dec"],
        "source_catalogue": job["source_catalogue"],
        "licence": job["licence"],
        "split": job["split"],
        "holdout_slice": job["holdout_slice"],
        "wide_fov": job["wide_fov"],
        "extra": job["extra"],
        "npy_path": rel_path,
    }
    return entry


def compute_holdout_sha256(entries: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 over all HOLDOUT cutout files and split assignments."""
    h = hashlib.sha256()
    hold_entries = sorted((e for e in entries if e["split"] == "HOLDOUT"), key=lambda x: x["uid"])
    for e in hold_entries:
        meta_line = f"{e['uid']}|{e['category']}|{e['survey']}|{e.get('holdout_slice')}|{e['npy_path']}\n"
        h.update(meta_line.encode("utf-8"))
        arr_bytes = (BENCH_DIR / e["npy_path"]).read_bytes()
        h.update(hashlib.sha256(arr_bytes).digest())
    return h.hexdigest()


def verify_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Verify file integrity, non-NaN pixels, DEV-vs-HOLDOUT sky isolation, and HOLDOUT SHA-256."""
    entries = manifest["entries"]
    dev_pts = []
    hold_pts = []
    for e in entries:
        p = BENCH_DIR / e["npy_path"]
        if not p.is_file():
            raise RuntimeError(f"Missing cutout file: {p}")
        if not e.get("wide_fov", False):
            if e["split"] == "DEV":
                dev_pts.append((float(e["ra"]), float(e["dec"]), e["uid"]))
            else:
                hold_pts.append((float(e["ra"]), float(e["dec"]), e["uid"]))

    min_sep = float("inf")
    if dev_pts and hold_pts:
        hold_arr = np.asarray([(x[0], x[1]) for x in hold_pts], dtype=np.float64)
        for ra, dec, uid in dev_pts:
            seps = angular_sep_arcsec(ra, dec, hold_arr[:, 0], hold_arr[:, 1])
            m = float(np.min(seps))
            if m < min_sep:
                min_sep = m
            if m <= MIN_DEV_HOLDOUT_SEP_ARCSEC:
                bad_idx = int(np.argmin(seps))
                raise RuntimeError(
                    f"Coordinate leakage detected: DEV {uid} within {m:.2f}\" of HOLDOUT {hold_pts[bad_idx][2]}"
                )

    actual_sha = compute_holdout_sha256(entries)
    if actual_sha != manifest["holdout_sha256"]:
        raise RuntimeError(f"HOLDOUT SHA-256 mismatch: expected {manifest['holdout_sha256']}, got {actual_sha}")

    return {
        "verified": True,
        "total_cutouts": len(entries),
        "min_dev_holdout_sep_arcsec": round(min_sep, 2),
        "holdout_sha256": actual_sha,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build or verify the calibrated multi-survey reference library.")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing manifest and HOLDOUT SHA-256 lock.")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent remote hips2fits download workers.")
    args = ap.parse_args()

    if args.verify_only:
        manifest = json.loads(MANIFEST_PATH.read_text())
        res = verify_manifest(manifest)
        print(json.dumps(res, indent=2))
        return 0

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    CUTOUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading local SDSS DR17 x GZ2 metadata from {PROBE_V2_ROOT / 'metadata.csv'}...")
    df = pd.read_csv(PROBE_V2_ROOT / "metadata.csv")
    reg = CoordinateRegistry()

    sdss_entries, shared_targets = build_sdss_selections(df, reg)
    remote_jobs = build_remote_jobs(reg, shared_targets)
    print(f"Queued {len(remote_jobs)} remote multi-survey cutout jobs across {args.workers} workers...")

    remote_entries: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(execute_remote_job, j) for j in remote_jobs]
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            if res is not None:
                remote_entries.append(res)
            if done % 50 == 0 or done == len(remote_jobs):
                print(f"  Remote progress: {done}/{len(remote_jobs)} (valid={len(remote_entries)})")

    all_entries = sorted(sdss_entries + remote_entries, key=lambda x: (x["category"], x["split"], x["uid"]))

    cat_counts: dict[str, dict[str, Any]] = {}
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in all_entries:
        by_cat[e["category"]].append(e)

    for cat in sorted(by_cat):
        items = by_cat[cat]
        hold_items = [x for x in items if x["split"] == "HOLDOUT"]
        # Ensure balanced >=50 rotation slices (3 slices when HOLDOUT >= 150, else 2 slices when >= 100, else 1)
        n_slices = 3 if len(hold_items) >= 150 else (2 if len(hold_items) >= 100 else 1)
        for idx, x in enumerate(hold_items):
            x["holdout_slice"] = idx % n_slices
        n_dev = sum(1 for x in items if x["split"] == "DEV")
        n_hold = len(hold_items)
        slice_counts = Counter(str(x["holdout_slice"]) for x in hold_items)
        surveys = Counter(x["survey"] for x in items)
        cat_counts[cat] = {
            "DEV": n_dev,
            "HOLDOUT": n_hold,
            "holdout_slices": dict(sorted(slice_counts.items())),
            "surveys": dict(sorted(surveys.items())),
        }

    holdout_sha = compute_holdout_sha256(all_entries)
    manifest = {
        "protocol_version": "splat_realism_bench_v2_frozen",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "min_dev_holdout_separation_arcsec": MIN_DEV_HOLDOUT_SEP_ARCSEC,
        "holdout_rotation_policy": "Rotate holdout_slice (0 -> 1 -> 2) after every 3 milestone uses.",
        "holdout_sha256": holdout_sha,
        "total_cutouts": len(all_entries),
        "category_split_counts": cat_counts,
        "entries": all_entries,
    }

    verify_res = verify_manifest(manifest)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    HOLDOUT_SHA_PATH.write_text(holdout_sha + "\n")

    summary = {
        "protocol_version": manifest["protocol_version"],
        "generated_at_utc": manifest["generated_at_utc"],
        "total_cutouts": manifest["total_cutouts"],
        "min_dev_holdout_sep_arcsec_measured": verify_res["min_dev_holdout_sep_arcsec"],
        "holdout_rotation_policy": manifest["holdout_rotation_policy"],
        "holdout_sha256": holdout_sha,
        "survey_counts": dict(sorted(Counter(e["survey"] for e in all_entries).items())),
        "category_split_counts": cat_counts,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("Reference library build & verification complete:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
