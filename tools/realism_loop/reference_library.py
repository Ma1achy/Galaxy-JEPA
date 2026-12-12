#!/usr/bin/env python3
"""Curated library of real survey and telescope images the realism critic compares renders to.

    reference_library.py build                      # fetch whatever is missing, write manifest
    reference_library.py build --only hst jwst      # restrict to some source families
    reference_library.py contact-sheet              # per-instrument sheets of what is on disk
    reference_library.py coverage                   # instrument x element / morphology tables

Everything comes from the official public archives, programmatically: the Legacy Surveys
cutout service (DR10 grz and unWISE W1/W2, plus each layer's own JPEG composite), MAST (HAP
multi-visit mosaics for HST, PHANGS-JWST HLSP mosaics and pipeline i2d products for JWST,
GALEX tiles), and IRSA for Euclid Q1 MER mosaics. SDSS is not fetched: DEV stamps already in
the bench are referenced in place.

The big HST/JWST mosaics are never downloaded whole. Their SCI extension is uncompressed, so a
cutout is read with HTTP multi-range requests, one byte range per image row (MAST and the HLSP
server both answer multipart/byteranges). A 1024^2 float32 box costs 4 MB instead of the
1-3 GB file.

No target may come near a bench HOLDOUT object, in any instrument: a cutout's footprint plus the
HOLDOUT stamp's footprint plus 120" (the bench's own DEV/HOLDOUT separation) must not overlap.
Several obvious showcase galaxies (M101, M82, NGC 628, NGC 1300, NGC 891, most PHANGS-JWST
targets already in the bench) are HOLDOUT and are therefore absent here on purpose.

Arrays are float32 (C, H, W) in the archive's own linear units and FITS row order (row 0 is
the bottom row, south for north-up mosaics); bands run blue to red.

Building is idempotent and resumable: each entry's sidecar record under ``records/`` marks it
done (``ok`` or ``rejected`` by the quality gate); a failure leaves a ``failed`` record and is
retried next run. ``manifest.json`` has exactly the documented shape; everything else
(per-band headers, zero points, sha256, rejection reasons) lives in the sidecar records.
Element tags are curated by eye from the contact sheets and live in the target table, so a
rebuild is deterministic.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
BENCH_MANIFEST = BENCH_DIR / "manifest.json"
OUT_DIR = BENCH_DIR / "references_hires"

USER_AGENT = "galaxy-realism-reference-builder/0.1 (python-requests)"
#: Seconds between two requests to the same host.
MIN_INTERVAL_S = 1.0
#: The bench's DEV/HOLDOUT isolation radius, applied on top of both footprints.
HOLDOUT_MARGIN_ARCSEC = 120.0
#: Byte ranges per multi-range request; keeps the Range header near 4 kB.
RANGES_PER_REQUEST = 150
MAX_HEADER_BYTES = 48 * 2**20
#: A whole-file GET is refused above this unless the fetcher asks for more (GALEX tiles).
DEFAULT_MAX_BYTES = 64 * 2**20
#: Quality gate: a cutout with more than this fraction of NaN or exactly-zero pixels is dropped.
#: Above this an entry is an edge gap / partial-coverage cutout, not a reference; HST chip gaps
#: of a few per cent are kept (they are what the instrument delivers).
MAX_BAD_FRACTION = 0.03

ELEMENTS = (
    "hii_regions",
    "dust_lanes",
    "diffraction_spikes",
    "field_stars",
    "nucleus",
    "bar",
    "spiral_arms",
    "tidal_features",
    "sky_noise",
    "artefacts",
    "edge_on",
    "outer_disc",
)
MORPHOLOGIES = (
    "grand_design_spiral",
    "flocculent_spiral",
    "barred_spiral",
    "elliptical",
    "lenticular",
    "irregular",
    "edge_on",
    "merger",
    "star_field",
    "blank_field",
    "nebula",
)
#: Row order of the coverage tables (the task's instrument matrix).
INSTRUMENTS = (
    "sdss",
    "legacy_dr10",
    "legacy_dr9_north",
    "unwise",
    "galex",
    "hst_acs",
    "hst_wfc3_uvis",
    "jwst_nircam",
    "jwst_miri",
    "euclid_vis",
    "euclid_nisp",
)

LEGACY_URL = "https://www.legacysurvey.org/viewer"
MAST_DOWNLOAD = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
PHANGS_JWST_URL = "https://archive.stsci.edu/hlsps/phangs-jwst/v1p1"
IRSA_SIA_URL = "https://irsa.ipac.caltech.edu/SIA"

#: Terms as read from each archive's own policy page (2026-12-11).
LICENCES: dict[str, dict[str, str]] = {
    "sdss": {
        "licence": "CC BY 4.0, as recorded by the bench manifest (SDSS-IV DR17)",
        "credit": "SDSS-IV DR17 (Abdurro'uf et al. 2022); acknowledge per sdss.org/collaboration",
    },
    "legacy": {
        "licence": "CC BY 4.0 (legacysurvey.org/acknowledgment)",
        "credit": "Legacy Surveys / D. Lang (Perimeter Institute)",
    },
    "unwise": {
        "licence": "CC BY 4.0 (legacysurvey.org/acknowledgment)",
        "credit": "unWISE / NASA/JPL-Caltech / D. Lang (Perimeter Institute)",
    },
    "mast": {
        "licence": "Public domain (CC0) per MAST data use policy; acknowledgement expected",
        "credit": "NASA/ESA/CSA; data from MAST at STScI (archive.stsci.edu/publishing/data-use)",
    },
    "galex": {
        "licence": "Public domain (CC0) per MAST data use policy; acknowledgement expected",
        "credit": "NASA GALEX; data from MAST at STScI",
    },
    "phangs_jwst": {
        "licence": "CC BY 4.0 (MAST HLSP policy); cite HLSP DOI 10.17909/ew88-jt15",
        "credit": "PHANGS-JWST team (Lee et al. 2023) and MAST; NASA/ESA/CSA JWST",
    },
    "euclid": {
        # cosmos.esa.int/web/euclid/q1-data-credits: NON-COMMERCIAL use only.
        "licence": "CC BY-NC 3.0 IGO (ESA Euclid Q1); cite DOI 10.57780/esa-2853f3b + Q1 papers",
        "credit": "ESA Euclid/Euclid Consortium/NASA/Q1-2025 (served by IRSA)",
    },
}


# --------------------------------------------------------------------------- target table


@dataclass(frozen=True)
class Spec:
    """One reference image: where it comes from, what it shows, and how it is cut."""

    id: str
    source: str  # key of FETCHERS
    instrument: str  # key of INSTRUMENTS
    target: str
    ra: float
    dec: float
    morphology: str
    elements: tuple[str, ...]
    size_px: int
    #: Native pixel scale of the reference band; for Legacy it is the requested resampling.
    pixel_scale: float
    bands: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict, hash=False, compare=False)

    @property
    def half_diagonal_arcsec(self) -> float:
        return self.size_px * self.pixel_scale * math.sqrt(2.0) / 2.0


# Legacy DR10: grz FITS in nanomaggies + the survey's own JPEG. pixscale > 0.262 is the
# service's own resampling, chosen so the whole galaxy fits; 0.262 entries are native texture.
_LEGACY = [
    ("m51_ls", "M51 + NGC 5195", 202.4842, 47.2306, "grand_design_spiral", 1.0),
    ("m51_arm_ls_native", "M51 south-west arm", 202.4550, 47.1750, "grand_design_spiral", 0.262),
    ("ngc4565_ls", "NGC 4565", 189.0866, 25.9877, "edge_on", 1.5),
    ("ngc5866_ls", "NGC 5866", 226.6229, 55.7633, "lenticular", 0.5),
    ("m87_ls", "M87", 187.7059, 12.3911, "elliptical", 1.0),
    ("ngc4472_ls", "M49 / NGC 4472", 187.4450, 8.0004, "elliptical", 1.0),
    ("ngc1316_ls", "Fornax A / NGC 1316", 50.6738, -37.2082, "elliptical", 1.0),
    ("ngc3115_ls", "NGC 3115 Spindle", 151.3083, -7.7186, "lenticular", 0.6),
    ("antennae_ls", "Antennae NGC 4038/9", 180.4710, -18.8770, "merger", 0.6),
    # Stephan's Quintet, NGC 2207 and Arp 273 sit outside the DR10 footprint (all-zero or
    # HTTP 500 from the service), so the mergers here are ones it covers.
    ("arp220_ls", "Arp 220", 233.7384, 23.5032, "merger", 0.3),
    ("cartwheel_ls", "Cartwheel ESO 350-40", 9.4213, -33.7161, "merger", 0.262),
    ("arp87_ls", "Arp 87 / NGC 3808", 175.1854, 22.4299, "merger", 0.3),
    ("tadpole_arp188_ls", "Tadpole / Arp 188", 241.5163, 55.4256, "merger", 0.4),
    ("ngc4303_ls", "M61 / NGC 4303", 185.4789, 4.4737, "barred_spiral", 0.5),
    ("ngc1672_ls", "NGC 1672", 71.4270, -59.2473, "barred_spiral", 0.6),
    ("ngc1512_ls", "NGC 1512", 60.9758, -43.3488, "barred_spiral", 0.8),
    ("ngc1365_ls", "NGC 1365", 53.4015, -36.1404, "barred_spiral", 1.0),
    ("ngc4254_ls", "M99 / NGC 4254", 184.7068, 14.4164, "grand_design_spiral", 0.5),
    ("ngc4414_ls", "NGC 4414", 186.6129, 31.2235, "flocculent_spiral", 0.4),
    ("ngc2841_ls", "NGC 2841", 140.5110, 50.9765, "flocculent_spiral", 0.6),
    ("ngc5068_ls", "NGC 5068", 199.7281, -21.0388, "flocculent_spiral", 0.8),
    ("ngc3628_ls", "NGC 3628", 170.0709, 13.5895, "edge_on", 1.2),
    ("ngc4449_ls", "NGC 4449", 187.0463, 44.0936, "irregular", 0.5),
    ("ngc4214_ls", "NGC 4214", 183.9132, 36.3269, "irregular", 0.5),
    ("star_g7_ls", "Gaia DR3 3962352147991444992 (G=7.2)", 189.2215, 27.0654, "star_field", 0.262),
    ("blank_sky_ls_native", "blank field near M51", 202.9000, 46.8000, "blank_field", 0.262),
]

_UNWISE = [
    ("m51_unwise", "M51", 202.4842, 47.2306, "grand_design_spiral"),
    ("ngc4565_unwise", "NGC 4565", 189.0866, 25.9877, "edge_on"),
    ("m87_unwise", "M87", 187.7059, 12.3911, "elliptical"),
    ("antennae_unwise", "Antennae", 180.4710, -18.8770, "merger"),
    ("ngc1512_unwise", "NGC 1512", 60.9758, -43.3488, "barred_spiral"),
]

_GALEX = [
    ("m51_galex", "M51", 202.4842, 47.2306, "grand_design_spiral"),
    ("ngc1512_galex", "NGC 1512", 60.9758, -43.3488, "barred_spiral"),
    ("antennae_galex", "Antennae", 180.4710, -18.8770, "merger"),
]

# HST HAP multi-visit mosaics (0.04"/px). detector preference order, then filter preference.
_HST = [
    ("m51_nucleus_hst", "M51 nucleus", 202.4696, 47.1952, "grand_design_spiral", "acs_wfc"),
    ("m51_arm_hst", "M51 inner arm", 202.4830, 47.1840, "grand_design_spiral", "acs_wfc"),
    ("ngc4303_hst", "M61 / NGC 4303 centre", 185.4789, 4.4737, "barred_spiral", "wfc3_uvis"),
    ("ngc1672_hst", "NGC 1672 centre", 71.4270, -59.2473, "barred_spiral", "wfc3_uvis"),
    ("antennae_hst", "Antennae overlap", 180.4733, -18.8800, "merger", "acs_wfc"),
    ("stephans_quintet_hst", "NGC 7319", 339.0148, 33.9758, "merger", "wfc3_uvis"),
    # NGC 4565, the Cartwheel and GOODS-N have no HAP multi-visit mosaic (MAST, 2026-12);
    # NGC 4762, NGC 1316 and stars in other mosaics stand in for them.
    ("ngc4762_hst", "NGC 4762", 193.2333, 11.2306, "edge_on", "acs_wfc", 768),
    ("ngc1316_hst", "Fornax A / NGC 1316 dust", 50.6738, -37.2082, "elliptical", "acs_wfc", 512),
    ("ngc3115_hst", "NGC 3115", 151.3083, -7.7186, "lenticular", "acs_wfc"),
    ("ngc5866_hst", "NGC 5866 dust lane", 226.6229, 55.7633, "lenticular", "acs_wfc", 320),
    ("m87_hst", "M87 core and jet", 187.7059, 12.3911, "elliptical", "wfc3_uvis", 512),
    ("ngc4414_hst", "NGC 4414", 186.6129, 31.2235, "flocculent_spiral", "wfc3_uvis"),
    ("ngc4449_hst", "NGC 4449", 187.0463, 44.0936, "irregular", "acs_wfc"),
    (
        "ngc4303_star_hst",
        "Gaia DR3 star G=13.9 by NGC 4303",
        185.4596,
        4.4688,
        "star_field",
        "wfc3_uvis",
        768,
    ),
    (
        "ngc5866_star_hst",
        "Gaia DR3 star G=12.0 by NGC 5866",
        226.5891,
        55.7477,
        "star_field",
        "acs_wfc",
        400,
    ),
]
#: Blue-to-red filter preference per detector; the first available of each slot is taken.
HST_FILTER_SLOTS = {
    "acs_wfc": (("f435w", "f475w", "f438w"), ("f555w", "f606w"), ("f814w", "f775w", "f850lp")),
    "wfc3_uvis": (("f438w", "f475w", "f435w", "f336w"), ("f555w", "f606w"), ("f814w",)),
}

_PHANGS = [  # galaxy, entry centre, morphology
    ("ngc1672", 71.4270, -59.2473, "barred_spiral"),
    ("ngc4303", 185.4789, 4.4737, "barred_spiral"),
    ("ngc1512", 60.9758, -43.3488, "barred_spiral"),
    ("ngc5068", 199.7281, -21.0388, "flocculent_spiral"),
    ("ngc4254", 184.7068, 14.4164, "grand_design_spiral"),
    ("ic5332", 353.6146, -36.1012, "flocculent_spiral"),
    ("ngc1365", 53.4015, -36.1404, "barred_spiral"),
]
PHANGS_NIRCAM = ("f200w", "f300m", "f335m")
PHANGS_MIRI = ("f770w", "f1130w", "f2100w")

# JWST pipeline level-3 mosaics from MAST (ERO programmes).
_JWST_MAST = [
    (
        "stephans_quintet_nircam",
        "Stephan's Quintet (NGC 7319/7318)",
        339.0080,
        33.9700,
        "merger",
        "jwst_nircam",
        0.031,
        "jw02732-o001_t001_nircam_clear",
        ("f090w", "f150w", "f200w"),
    ),
    (
        "stephans_quintet_star_nircam",
        "Gaia DR3 1901638384244752768 (G=14.5) in SQ field",
        339.0054,
        33.9913,
        "star_field",
        "jwst_nircam",
        0.031,
        "jw02732-o001_t001_nircam_clear",
        ("f090w", "f150w", "f200w"),
    ),
    (
        "stephans_quintet_miri",
        "Stephan's Quintet",
        339.0080,
        33.9700,
        "merger",
        "jwst_miri",
        0.11,
        "jw02732-o002_t001_miri",
        ("f770w", "f1000w", "f1500w"),
    ),
    (
        "cartwheel_nircam",
        "Cartwheel ESO 350-40",
        9.4213,
        -33.7161,
        "merger",
        "jwst_nircam",
        0.031,
        "jw02727-o002_t062_nircam_clear",
        ("f090w", "f150w", "f200w"),
    ),
    (
        "cartwheel_miri",
        "Cartwheel ESO 350-40",
        9.4213,
        -33.7161,
        "merger",
        "jwst_miri",
        0.11,
        "jw02727-o007_t062_miri",
        ("f770w", "f1000w", "f1800w"),
    ),
]

_EUCLID = [
    ("catseye", "Cat's Eye NGC 6543", 269.6391, 66.6331, "nebula"),
    ("ngc6552", "NGC 6552", 270.0304, 66.6151, "barred_spiral"),
    ("edfn_star", "Gaia DR3 2257788960896254976 (G=8.8)", 270.8124, 66.3413, "star_field"),
    ("edff_field", "EDF-Fornax deep field", 52.9300, -28.0800, "blank_field"),
    ("edfs_field", "EDF-South field", 61.2400, -48.4200, "blank_field"),
    ("ldn1641", "LDN 1641 dark cloud", 85.3900, -8.1000, "nebula"),
]

#: SDSS DEV stamps referenced in place: two per relevant bench category.
SDSS_CATEGORIES = {
    "spirals": "grand_design_spiral",
    "flocculent": "flocculent_spiral",
    "barred": "barred_spiral",
    "edge_on": "edge_on",
    "ellipticals": "elliptical",
    "irregulars": "irregular",
    "mergers": "merger",
    "bright_stars": "star_field",
}
SDSS_PER_CATEGORY = 2

#: Curated by eye from the contact sheets (2026-12-12): only what is visible at the cutout's
#: own scale. Entries missing here fall back to DEFAULT_ELEMENTS until they are looked at.
ELEMENT_TAGS: dict[str, tuple[str, ...]] = {
    "sdss_spirals_1237648705671201105": (
        "spiral_arms",
        "nucleus",
        "field_stars",
        "sky_noise",
        "artefacts",
    ),
    "sdss_spirals_1237651190816768384": ("spiral_arms", "nucleus", "field_stars", "sky_noise"),
    "sdss_flocculent_1237650762393518241": (
        "spiral_arms",
        "nucleus",
        "hii_regions",
        "field_stars",
        "sky_noise",
    ),
    "sdss_flocculent_1237653587408060429": (
        "spiral_arms",
        "nucleus",
        "outer_disc",
        "field_stars",
        "diffraction_spikes",
        "artefacts",
    ),
    "sdss_barred_1237651226780041322": (
        "bar",
        "spiral_arms",
        "field_stars",
        "diffraction_spikes",
        "artefacts",
    ),
    "sdss_barred_1237651298188460063": ("nucleus", "field_stars", "sky_noise"),
    "sdss_edge_on_1237654604799475888": ("edge_on", "field_stars", "diffraction_spikes"),
    "sdss_edge_on_1237654953206808794": ("edge_on", "field_stars", "sky_noise"),
    "sdss_ellipticals_1237648704595492963": ("nucleus", "field_stars", "sky_noise", "artefacts"),
    "sdss_ellipticals_1237650762388865138": ("nucleus", "field_stars", "sky_noise"),
    "sdss_irregulars_1237651190824960243": ("hii_regions", "field_stars", "sky_noise"),
    "sdss_irregulars_1237654948915773622": ("hii_regions", "field_stars", "sky_noise"),
    "sdss_mergers_1237651714265645380": ("tidal_features", "field_stars", "sky_noise"),
    "sdss_mergers_1237654880728383714": ("nucleus", "field_stars", "sky_noise"),
    "sdss_bright_stars_1237651192430395528": ("field_stars", "sky_noise"),
    "sdss_bright_stars_1237651822719795301": (
        "diffraction_spikes",
        "field_stars",
        "artefacts",
        "sky_noise",
    ),
    "m51_ls": (
        "spiral_arms",
        "hii_regions",
        "dust_lanes",
        "nucleus",
        "tidal_features",
        "field_stars",
    ),
    "m51_arm_ls_native": ("spiral_arms", "hii_regions", "dust_lanes", "nucleus", "artefacts"),
    "ngc4565_ls": ("edge_on", "dust_lanes", "nucleus", "field_stars"),
    "ngc5866_ls": (
        "edge_on",
        "dust_lanes",
        "nucleus",
        "field_stars",
        "diffraction_spikes",
        "artefacts",
    ),
    "m87_ls": ("nucleus", "field_stars"),
    "ngc4472_ls": ("nucleus", "field_stars"),
    "ngc1316_ls": ("nucleus", "field_stars"),
    "ngc3115_ls": ("edge_on", "nucleus", "field_stars"),
    "antennae_ls": ("tidal_features", "hii_regions", "dust_lanes", "field_stars"),
    "cartwheel_ls": ("hii_regions", "nucleus", "field_stars", "sky_noise"),
    "ngc4303_ls": ("bar", "spiral_arms", "hii_regions", "dust_lanes", "nucleus", "field_stars"),
    "ngc1672_ls": (
        "bar",
        "spiral_arms",
        "hii_regions",
        "dust_lanes",
        "nucleus",
        "field_stars",
        "artefacts",
    ),
    "ngc1512_ls": ("bar", "spiral_arms", "nucleus", "outer_disc", "field_stars"),
    "ngc1365_ls": ("bar", "spiral_arms", "dust_lanes", "nucleus", "field_stars"),
    "ngc4254_ls": ("spiral_arms", "hii_regions", "dust_lanes", "nucleus", "field_stars"),
    "ngc4414_ls": ("spiral_arms", "dust_lanes", "nucleus"),
    "ngc2841_ls": ("spiral_arms", "dust_lanes", "nucleus", "diffraction_spikes", "artefacts"),
    "ngc5068_ls": ("spiral_arms", "hii_regions", "nucleus", "field_stars"),
    "ngc3628_ls": ("edge_on", "dust_lanes", "field_stars"),
    "ngc4449_ls": ("hii_regions", "field_stars", "artefacts"),
    "ngc4214_ls": ("hii_regions", "field_stars"),
    "star_g7_ls": ("diffraction_spikes", "artefacts", "field_stars"),
    "blank_sky_ls_native": ("sky_noise", "field_stars"),
    "m51_unwise": ("spiral_arms", "nucleus", "tidal_features", "field_stars"),
    "ngc4565_unwise": ("edge_on", "nucleus", "field_stars"),
    "m87_unwise": ("nucleus", "field_stars", "diffraction_spikes"),
    "antennae_unwise": ("tidal_features", "hii_regions", "field_stars", "diffraction_spikes"),
    "ngc1512_unwise": ("bar", "spiral_arms", "nucleus", "field_stars"),
    "m51_galex": ("spiral_arms", "hii_regions", "nucleus", "sky_noise"),
    "ngc1512_galex": ("spiral_arms", "hii_regions", "nucleus", "outer_disc", "field_stars"),
    "antennae_galex": ("hii_regions", "tidal_features", "field_stars"),
    "arp220_ls": ("tidal_features", "dust_lanes", "nucleus", "field_stars"),
    "arp87_ls": ("tidal_features", "spiral_arms", "dust_lanes", "nucleus", "field_stars"),
    "tadpole_arp188_ls": ("tidal_features", "spiral_arms", "hii_regions", "field_stars"),
    "m51_nucleus_hst": ("nucleus", "spiral_arms", "dust_lanes", "hii_regions"),
    "m51_arm_hst": ("spiral_arms", "hii_regions", "dust_lanes"),
    "ngc4762_hst": ("edge_on", "nucleus"),
    "ngc1316_hst": ("dust_lanes", "nucleus"),
    "ngc3115_hst": ("edge_on", "nucleus"),
    "ngc5866_hst": ("edge_on", "dust_lanes"),
    "ngc5866_star_hst": ("diffraction_spikes", "artefacts", "field_stars"),
    "m87_hst": ("nucleus", "artefacts"),
    "ngc4414_hst": ("spiral_arms", "dust_lanes", "nucleus", "field_stars"),
    "ngc4303_star_hst": (
        "diffraction_spikes",
        "spiral_arms",
        "dust_lanes",
        "hii_regions",
        "field_stars",
    ),
    "ngc4303_hst": ("nucleus", "spiral_arms", "dust_lanes"),
    "ngc1672_hst": ("nucleus", "spiral_arms", "dust_lanes", "hii_regions"),
    "antennae_hst": ("hii_regions", "dust_lanes", "nucleus"),
    "stephans_quintet_hst": (
        "nucleus",
        "spiral_arms",
        "dust_lanes",
        "diffraction_spikes",
        "field_stars",
    ),
    "ngc4449_hst": ("hii_regions", "dust_lanes", "field_stars"),
    "ngc1672_phangs_nircam": ("nucleus", "hii_regions", "spiral_arms", "dust_lanes"),
    "ngc4303_phangs_nircam": ("nucleus",),
    "ngc1512_phangs_nircam": ("nucleus", "hii_regions"),
    "ngc5068_phangs_nircam": ("hii_regions", "field_stars"),
    "ngc4254_phangs_nircam": ("nucleus", "hii_regions", "spiral_arms", "dust_lanes"),
    "ic5332_phangs_nircam": ("hii_regions", "field_stars"),
    "ngc1365_phangs_nircam": ("nucleus", "hii_regions", "spiral_arms", "dust_lanes", "artefacts"),
    "stephans_quintet_nircam": ("tidal_features", "diffraction_spikes", "field_stars", "sky_noise"),
    "stephans_quintet_star_nircam": ("diffraction_spikes", "field_stars", "sky_noise"),
    "cartwheel_nircam": ("nucleus", "field_stars", "sky_noise"),
    "ngc1672_phangs_miri": ("nucleus", "spiral_arms", "hii_regions"),
    "ngc4303_phangs_miri": ("nucleus", "spiral_arms", "hii_regions"),
    "ngc1512_phangs_miri": ("nucleus", "spiral_arms", "hii_regions"),
    "ngc5068_phangs_miri": ("hii_regions",),
    "ngc4254_phangs_miri": ("nucleus", "spiral_arms", "hii_regions"),
    "ic5332_phangs_miri": ("spiral_arms", "hii_regions"),
    "ngc1365_phangs_miri": ("nucleus", "spiral_arms", "hii_regions", "artefacts"),
    # The spiked source is the NGC 7319 AGN (no Gaia star brighter than G=15 in the field).
    "stephans_quintet_miri": ("nucleus", "tidal_features", "diffraction_spikes", "sky_noise"),
    "cartwheel_miri": (
        "nucleus",
        "spiral_arms",
        "hii_regions",
        "diffraction_spikes",
        "field_stars",
    ),
    "catseye_euclid_vis": ("diffraction_spikes", "artefacts", "field_stars"),
    "catseye_euclid_nisp": ("diffraction_spikes", "artefacts", "field_stars"),
    "ngc6552_euclid_vis": ("bar", "spiral_arms", "nucleus", "field_stars"),
    "ngc6552_euclid_nisp": ("bar", "spiral_arms", "nucleus", "field_stars"),
    "edfn_star_euclid_vis": ("diffraction_spikes", "artefacts", "field_stars"),
    "edfn_star_euclid_nisp": ("diffraction_spikes", "artefacts", "field_stars"),
    "edff_field_euclid_vis": ("sky_noise", "field_stars", "artefacts"),
    "edff_field_euclid_nisp": ("sky_noise", "field_stars"),
    "edfs_field_euclid_vis": ("diffraction_spikes", "field_stars", "sky_noise"),
    "edfs_field_euclid_nisp": ("diffraction_spikes", "field_stars", "sky_noise"),
    "ldn1641_euclid_vis": ("dust_lanes", "artefacts", "sky_noise"),
    "ldn1641_euclid_nisp": ("dust_lanes", "artefacts", "field_stars"),
}
DEFAULT_ELEMENTS: dict[str, tuple[str, ...]] = {
    "grand_design_spiral": ("spiral_arms", "nucleus"),
    "flocculent_spiral": ("spiral_arms",),
    "barred_spiral": ("bar", "spiral_arms"),
    "elliptical": ("nucleus",),
    "lenticular": ("nucleus",),
    "irregular": ("hii_regions",),
    "edge_on": ("edge_on",),
    "merger": ("tidal_features",),
    "star_field": ("field_stars",),
    "blank_field": ("sky_noise",),
    "nebula": (),
}


def _tags(entry_id: str, morphology: str) -> tuple[str, ...]:
    return ELEMENT_TAGS.get(entry_id, DEFAULT_ELEMENTS[morphology])


def legacy_instrument(ra: float, dec: float) -> str:
    """The ls-dr10 layer serves DR9 BASS+MzLS pixels north of Dec 32.375 in the north galactic
    cap (verified on M51: identical values to ls-dr9-north), so those are labelled apart."""
    from astropy.coordinates import SkyCoord

    b = SkyCoord(ra, dec, unit="deg").galactic.b.deg
    return "legacy_dr9_north" if dec >= 32.375 and b > 0 else "legacy_dr10"


def build_specs() -> list[Spec]:
    specs: list[Spec] = []
    for eid, name, ra, dec, morph, scale in _LEGACY:
        specs.append(
            Spec(
                eid,
                "legacy",
                legacy_instrument(ra, dec),
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                512,
                scale,
                ("g", "r", "z"),
            )
        )
    for eid, name, ra, dec, morph in _UNWISE:
        specs.append(
            Spec(
                eid,
                "unwise",
                "unwise",
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                256,
                2.75,
                ("W1", "W2"),
            )
        )
    for eid, name, ra, dec, morph in _GALEX:
        specs.append(
            Spec(
                eid,
                "galex",
                "galex",
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                400,
                1.5,
                ("FUV", "NUV"),
            )
        )
    for eid, name, ra, dec, morph, det, *size in _HST:
        inst = "hst_acs" if det == "acs_wfc" else "hst_wfc3_uvis"
        specs.append(
            Spec(
                eid,
                "hst",
                inst,
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                size[0] if size else 1024,
                0.04,
                params={"detector": det},
            )
        )
    for gal, ra, dec, morph in _PHANGS:
        eid = f"{gal}_phangs_nircam"
        specs.append(
            Spec(
                eid,
                "jwst_phangs",
                "jwst_nircam",
                gal.upper(),
                ra,
                dec,
                morph,
                _tags(eid, morph),
                1024,
                0.031,
                tuple(b.upper() for b in PHANGS_NIRCAM),
                params={"galaxy": gal, "camera": "nircam", "filters": PHANGS_NIRCAM},
            )
        )
        eid = f"{gal}_phangs_miri"
        specs.append(
            Spec(
                eid,
                "jwst_phangs",
                "jwst_miri",
                gal.upper(),
                ra,
                dec,
                morph,
                _tags(eid, morph),
                512,
                0.11,
                tuple(b.upper() for b in PHANGS_MIRI),
                params={"galaxy": gal, "camera": "miri", "filters": PHANGS_MIRI},
            )
        )
    for eid, name, ra, dec, morph, inst, scale, stem, filters in _JWST_MAST:
        size = 1024 if inst == "jwst_nircam" else 512
        specs.append(
            Spec(
                eid,
                "jwst_mast",
                inst,
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                size,
                scale,
                tuple(f.upper() for f in filters),
                params={"stem": stem, "filters": filters},
            )
        )
    for key, name, ra, dec, morph in _EUCLID:
        eid = f"{key}_euclid_vis"
        specs.append(
            Spec(
                eid,
                "euclid",
                "euclid_vis",
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                1024,
                0.1,
                ("VIS",),
                params={"bands": ("VIS",)},
            )
        )
        eid = f"{key}_euclid_nisp"
        specs.append(
            Spec(
                eid,
                "euclid",
                "euclid_nisp",
                name,
                ra,
                dec,
                morph,
                _tags(eid, morph),
                1024,
                0.1,
                ("Y", "J", "H"),
                params={"bands": ("Y", "J", "H")},
            )
        )
    ids = [s.id for s in specs]
    dupes = [i for i, n in Counter(ids).items() if n > 1]
    if dupes:
        raise ValueError(f"Duplicate reference ids: {dupes}")
    return specs


# --------------------------------------------------------------------------- holdout guard


def _sep_arcsec(ra1: float, dec1: float, ra2: np.ndarray, dec2: np.ndarray) -> np.ndarray:
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    a = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))) * 3600.0


@dataclass
class HoldoutGuard:
    """Footprint-aware exclusion around every bench HOLDOUT entry, in every survey."""

    uid: list[str]
    ra: np.ndarray
    dec: np.ndarray
    half_diag_arcsec: np.ndarray

    @classmethod
    def from_manifest(cls, path: Path = BENCH_MANIFEST) -> HoldoutGuard:
        entries = json.loads(path.read_text())["entries"]
        rows = []
        for e in entries:
            if e.get("split") != "HOLDOUT" or e.get("ra") is None or e.get("dec") is None:
                continue
            fov = e.get("fov_deg")
            if fov is None and e.get("cutout_px") and e.get("pixel_scale_arcsec"):
                fov = e["cutout_px"] * e["pixel_scale_arcsec"] / 3600.0
            rows.append((e["uid"], float(e["ra"]), float(e["dec"]), float(fov or 0.0)))
        if not rows:
            raise ValueError(f"No HOLDOUT coordinates in {path}; the guard would be empty")
        uid, ra, dec, fov = zip(*rows, strict=True)
        half = np.asarray(fov) * 3600.0 * math.sqrt(2.0) / 2.0
        return cls(list(uid), np.asarray(ra), np.asarray(dec), half)

    def conflicts(self, spec: Spec) -> list[str]:
        sep = _sep_arcsec(spec.ra, spec.dec, self.ra, self.dec)
        limit = spec.half_diagonal_arcsec + self.half_diag_arcsec + HOLDOUT_MARGIN_ARCSEC
        return [self.uid[i] for i in np.nonzero(sep < limit)[0]]


# --------------------------------------------------------------------------- HTTP


class FetchError(RuntimeError):
    pass


@dataclass
class Response:
    status: int
    headers: dict[str, str]
    content: bytes


class Http:
    """requests wrapper: generic User-Agent, per-host spacing, retries, and a size cap."""

    def __init__(self, min_interval_s: float = MIN_INTERVAL_S, timeout_s: float = 300.0):
        import requests

        self._session = requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._last: dict[str, float] = {}
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s
        self.bytes_in = 0

    def _wait(self, url: str) -> None:
        host = urlparse(url).netloc
        dt = time.monotonic() - self._last.get(host, -1e9)
        if dt < self.min_interval_s:
            time.sleep(self.min_interval_s - dt)
        self._last[host] = time.monotonic()

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        max_bytes: int = DEFAULT_MAX_BYTES,
        retries: int = 3,
    ) -> Response:
        last_err: Exception | None = None
        for attempt in range(retries):
            self._wait(url)
            try:
                with self._session.get(
                    url, headers=headers, params=params, stream=True, timeout=self.timeout_s
                ) as r:
                    if r.status_code >= 500 or r.status_code == 429:
                        raise FetchError(f"HTTP {r.status_code} from {url}")
                    if r.status_code >= 400:
                        raise FetchError(f"HTTP {r.status_code} from {url} (not retried)")
                    n = int(r.headers.get("Content-Length") or 0)
                    if n > max_bytes:
                        raise FetchError(f"{url} would send {n} bytes (> {max_bytes}); refused")
                    buf = io.BytesIO()
                    for chunk in r.iter_content(1 << 16):
                        buf.write(chunk)
                        if buf.tell() > max_bytes:
                            raise FetchError(f"{url} exceeded {max_bytes} bytes; aborted")
                    self.bytes_in += buf.tell()
                    return Response(r.status_code, dict(r.headers), buf.getvalue())
            except FetchError as err:
                if "not retried" in str(err) or "refused" in str(err) or "aborted" in str(err):
                    raise
                last_err = err
            except Exception as err:  # network errors from requests
                last_err = err
            time.sleep(2.0 * (attempt + 1))
        raise FetchError(f"GET {url} failed after {retries} attempts: {last_err}")


# --------------------------------------------------------------------------- remote FITS


def parse_byteranges(resp: Response) -> list[tuple[int, bytes]]:
    """(start offset, bytes) segments of a 206 reply, multipart or single-range."""
    if resp.status != 206:
        raise FetchError(f"Server ignored the Range header (HTTP {resp.status})")
    ctype = next((v for k, v in resp.headers.items() if k.lower() == "content-type"), "")
    if not ctype.startswith("multipart/byteranges"):
        crange = next(v for k, v in resp.headers.items() if k.lower() == "content-range")
        start = int(crange.split()[1].split("-")[0])
        return [(start, resp.content)]
    body = resp.content
    segments: list[tuple[int, bytes]] = []
    pos = 0
    while True:
        hdr_end = body.find(b"\r\n\r\n", pos)
        if hdr_end < 0:
            break
        head = body[pos:hdr_end].decode("latin-1")
        crange = [ln for ln in head.split("\r\n") if ln.lower().startswith("content-range")]
        if not crange:
            break
        a, b = crange[0].split()[-1].split("/")[0].split("-")
        start, end = int(a), int(b)
        data_start = hdr_end + 4
        segments.append((start, body[data_start : data_start + end - start + 1]))
        pos = data_start + end - start + 1
    if not segments:
        raise FetchError("Empty multipart/byteranges reply")
    return segments


def _read_span(segments: Sequence[tuple[int, bytes]], start: int, length: int) -> bytes:
    for seg_start, data in segments:
        if seg_start <= start and start + length <= seg_start + len(data):
            off = start - seg_start
            return data[off : off + length]
    raise FetchError(f"Byte span {start}+{length} missing from the reply")


def _header_from(http: Http, url: str, offset: int) -> tuple[Any, int]:
    """Header starting at ``offset`` and the offset just past it."""
    from astropy.io import fits

    raw = b""
    block = 2880 * 4
    scanned = 0
    while True:
        start = offset + len(raw)
        r = http.get(url, headers={"Range": f"bytes={start}-{start + block - 1}"})
        chunk = b"".join(d for _, d in parse_byteranges(r))
        if not chunk:
            raise FetchError(f"Ran off the end of {url} looking for a header")
        raw += chunk
        for i in range(scanned, len(raw) - 79, 80):
            if raw[i : i + 8] == b"END     ":
                end = (i // 2880 + 1) * 2880
                return fits.Header.fromstring(raw[:end].decode("ascii")), offset + end
        scanned = len(raw) // 80 * 80
        # HAP mosaics of much-visited fields carry megabytes of HISTORY/CONTINUE cards.
        block = min(block * 2, 2880 * 1400)
        if len(raw) > MAX_HEADER_BYTES:
            raise FetchError(f"No END card in the first {len(raw)} bytes of {url} at {offset}")


def _data_bytes(h: Any) -> int:
    naxis = int(h.get("NAXIS", 0))
    if naxis == 0:
        return 0
    n = abs(int(h["BITPIX"])) // 8
    for i in range(1, naxis + 1):
        n *= int(h[f"NAXIS{i}"])
    n = (n + int(h.get("PCOUNT", 0))) * int(h.get("GCOUNT", 1))
    return -(-n // 2880) * 2880


def remote_image_hdu(http: Http, url: str, extname: str | None = "SCI") -> tuple[Any, int]:
    """Header and data offset of the named (or first 2-D) image HDU of a remote FITS file."""
    offset = 0
    for _ in range(12):
        h, data_start = _header_from(http, url, offset)
        if h.get("ZIMAGE"):
            raise FetchError(f"{url}: tile-compressed HDU; range cutouts not supported")
        is_image = int(h.get("NAXIS", 0)) == 2
        name = str(h.get("EXTNAME", "")).strip().upper()
        if is_image and (extname is None or name == extname.upper()):
            return h, data_start
        offset = data_start + _data_bytes(h)
    raise FetchError(f"{url}: no image HDU named {extname!r}")


def read_remote_box(
    http: Http, url: str, header: Any, data_start: int, x0: int, x1: int, y0: int, y1: int
) -> np.ndarray:
    """Pixels [y0:y1, x0:x1] of a remote 2-D image HDU, NaN outside the image."""
    nx, ny = int(header["NAXIS1"]), int(header["NAXIS2"])
    bitpix = int(header["BITPIX"])
    dtype = {-32: ">f4", -64: ">f8", 16: ">i2", 32: ">i4", 8: "u1"}[bitpix]
    nb = abs(bitpix) // 8
    out = np.full((y1 - y0, x1 - x0), np.nan, dtype=np.float32)
    cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
    if cx0 >= cx1 or cy0 >= cy1:
        return out
    rows = list(range(cy0, cy1))
    width = (cx1 - cx0) * nb
    spans = [(data_start + (row * nx + cx0) * nb, width) for row in rows]
    for i in range(0, len(spans), RANGES_PER_REQUEST):
        chunk = spans[i : i + RANGES_PER_REQUEST]
        rng = ",".join(f"{s}-{s + n - 1}" for s, n in chunk)
        segments = parse_byteranges(http.get(url, headers={"Range": f"bytes={rng}"}))
        for (s, n), row in zip(chunk, rows[i : i + RANGES_PER_REQUEST], strict=True):
            vals = np.frombuffer(_read_span(segments, s, n), dtype=dtype).astype(np.float32)
            out[row - y0, cx0 - x0 : cx1 - x0] = vals
    scale, zero = float(header.get("BSCALE", 1.0)), float(header.get("BZERO", 0.0))
    if scale != 1.0 or zero != 0.0:
        out = out * scale + zero
    return out


# --------------------------------------------------------------------------- grids


def _wcs(header: Any) -> Any:
    import warnings

    from astropy.wcs import WCS, FITSFixedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header, naxis=2)


def _pix_area_arcsec2(wcs: Any) -> float:
    from astropy.wcs.utils import proj_plane_pixel_area

    return float(proj_plane_pixel_area(wcs)) * 3600.0**2


def box_around(header: Any, ra: float, dec: float, size: int) -> tuple[int, int, int, int]:
    x, y = _wcs(header).world_to_pixel_values(ra, dec)
    x0, y0 = int(round(float(x))) - size // 2, int(round(float(y))) - size // 2
    return x0, x0 + size, y0, y0 + size


def box_header(header: Any, x0: int, y0: int, nx: int, ny: int) -> Any:
    h = header.copy()
    h["CRPIX1"] = float(header["CRPIX1"]) - x0
    h["CRPIX2"] = float(header["CRPIX2"]) - y0
    h["NAXIS1"], h["NAXIS2"] = nx, ny
    return h


def footprint_box(src_header: Any, ref_header: Any, shape: tuple[int, int], pad: int = 3):
    """Pixel box of ``src_header`` covering the reference grid's footprint."""
    ref = _wcs(ref_header)
    ny, nx = shape
    xs = np.array([0, nx - 1, 0, nx - 1, nx / 2])
    ys = np.array([0, 0, ny - 1, ny - 1, ny / 2])
    ra, dec = ref.pixel_to_world_values(xs, ys)
    px, py = _wcs(src_header).world_to_pixel_values(ra, dec)
    return (
        int(math.floor(px.min())) - pad,
        int(math.ceil(px.max())) + pad + 1,
        int(math.floor(py.min())) - pad,
        int(math.ceil(py.max())) + pad + 1,
    )


def resample_to(
    data: np.ndarray, header: Any, ref_header: Any, shape: tuple[int, int], per_pixel: bool
) -> np.ndarray:
    """Bilinear resample of ``data`` onto the reference grid; flux-per-pixel scales by area."""
    from scipy.ndimage import map_coordinates

    ref, src = _wcs(ref_header), _wcs(header)
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = ref.pixel_to_world_values(xx.ravel(), yy.ravel())
    px, py = src.world_to_pixel_values(ra, dec)
    out = map_coordinates(
        np.asarray(data, dtype=np.float64), [py, px], order=1, cval=np.nan, mode="constant"
    ).reshape(shape)
    if per_pixel:
        out *= _pix_area_arcsec2(ref) / _pix_area_arcsec2(src)
    return out.astype(np.float32)


def _per_pixel(unit: str) -> bool:
    u = unit.lower().replace(" ", "")
    return not ("/sr" in u or "arcsec" in u or "sb" in u)


def stack_on_first(bands: list[tuple[np.ndarray, Any]], unit: str) -> tuple[np.ndarray, Any]:
    """CHW stack on the first band's own grid (that band is never resampled)."""
    ref_data, ref_header = bands[0]
    shape = ref_data.shape
    chans = [ref_data.astype(np.float32)]
    for data, header in bands[1:]:
        if data.shape == shape and _wcs(header).wcs.compare(_wcs(ref_header).wcs, tolerance=1e-9):
            chans.append(data.astype(np.float32))
        else:
            chans.append(resample_to(data, header, ref_header, shape, _per_pixel(unit)))
    return np.stack(chans), ref_header


def remote_band_on_grid(
    http: Http, url: str, ref_header: Any, shape: tuple[int, int], unit: str, extname="SCI"
) -> np.ndarray:
    h, start = remote_image_hdu(http, url, extname)
    x0, x1, y0, y1 = footprint_box(h, ref_header, shape)
    box = read_remote_box(http, url, h, start, x0, x1, y0, y1)
    return resample_to(
        box, box_header(h, x0, y0, x1 - x0, y1 - y0), ref_header, shape, _per_pixel(unit)
    )


def remote_reference_band(
    http: Http, url: str, ra: float, dec: float, size: int, extname="SCI"
) -> tuple[np.ndarray, Any]:
    h, start = remote_image_hdu(http, url, extname)
    x0, x1, y0, y1 = box_around(h, ra, dec, size)
    data = read_remote_box(http, url, h, start, x0, x1, y0, y1)
    return data, box_header(h, x0, y0, size, size)


# --------------------------------------------------------------------------- fetchers


@dataclass
class Fetched:
    data: np.ndarray  # (C, H, W) float32, linear
    bands: tuple[str, ...]
    pixel_scale: float
    flux_unit: str
    source_url: str
    licence_key: str
    composite: bytes | None = None
    composite_ext: str = ".jpg"
    meta: dict[str, Any] = field(default_factory=dict)


def _hdr_summary(h: Any) -> dict[str, Any]:
    keys = (
        "BUNIT",
        "PHOTFLAM",
        "PHOTPLAM",
        "PHOTMJSR",
        "PHOTUJA2",
        "MAGZERO",
        "ZP",
        "EXPTIME",
        "FILTER",
        "INSTRUME",
        "DETECTOR",
        "TELESCOP",
    )
    return {k: (h[k] if isinstance(h[k], int | float | str) else str(h[k])) for k in keys if k in h}


LEGACY_NATIVE_SCALE = 0.262


def legacy_unit(pixscale: float) -> str:
    """The service resamples surface brightness, not flux: checked on M51, where the median
    pixel of a 1.0"/px cutout equals the native 0.262"/px one to 0.5% over the same sky."""
    if abs(pixscale - LEGACY_NATIVE_SCALE) <= 1e-6:
        return "nanomaggies per pixel (AB, 22.5 mag zeropoint)"
    return (
        f'nanomaggies per native 0.262" pixel (AB, ZP 22.5), resampled to {pixscale}"/px; '
        f"multiply by {(pixscale / LEGACY_NATIVE_SCALE) ** 2:.3f} for flux per output pixel"
    )


def fetch_legacy(spec: Spec, http: Http, *, layer: str = "ls-dr10", bands: str = "grz") -> Fetched:
    from astropy.io import fits

    q = {
        "ra": spec.ra,
        "dec": spec.dec,
        "layer": layer,
        "pixscale": spec.pixel_scale,
        "size": spec.size_px,
    }
    r = http.get(f"{LEGACY_URL}/fits-cutout", params={**q, "bands": bands})
    with fits.open(io.BytesIO(r.content)) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        h = hdul[0].header
    if data.ndim == 2:
        data = data[None]
    jpg = http.get(f"{LEGACY_URL}/jpeg-cutout", params=q).content
    url = f"{LEGACY_URL}/fits-cutout?" + "&".join(
        f"{k}={v}" for k, v in {**q, "bands": bands}.items()
    )
    meta = {"header": _hdr_summary(h), "layer": layer}
    if layer.startswith("unwise"):
        unit = "Vega nanomaggies per pixel (unWISE)"
    else:
        unit = legacy_unit(spec.pixel_scale)
        meta["resampled_by_service"] = abs(spec.pixel_scale - LEGACY_NATIVE_SCALE) > 1e-6
    return Fetched(
        data,
        spec.bands,
        spec.pixel_scale,
        unit,
        url,
        "unwise" if layer.startswith("unwise") else "legacy",
        jpg,
        ".jpg",
        meta,
    )


def fetch_unwise(spec: Spec, http: Http) -> Fetched:
    return fetch_legacy(spec, http, layer="unwise-neo7", bands="12")


def _mast_query(**criteria: Any) -> Any:
    from astroquery.mast import Observations

    return Observations.query_criteria(**criteria)


def fetch_hst(spec: Spec, http: Http) -> Fetched:
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    det = spec.params["detector"]
    t = _mast_query(
        coordinates=SkyCoord(spec.ra, spec.dec, unit="deg"),
        radius=2 * u.arcsec,
        obs_collection="HST",
        obs_id="hst_skycell*",
    )
    by_filter: dict[str, list[Any]] = {}
    for row in t:
        oid = str(row["obs_id"])
        if f"_{det}_" in oid and str(row["dataURL"]).endswith("_drc.fits"):
            by_filter.setdefault(str(row["filters"]).lower(), []).append(row)
    chosen = []
    for slot in HST_FILTER_SLOTS[det]:
        hit = next((f for f in slot if f in by_filter), None)
        if hit:
            # Deepest product when the position sits in more than one skycell.
            chosen.append((hit, max(by_filter[hit], key=lambda r: float(r["t_exptime"]))))
    if len(chosen) < 2:
        raise FetchError(f"{spec.id}: HAP MVM has {sorted(by_filter)} for {det}; need >=2 slots")
    urls = [MAST_DOWNLOAD + str(row["dataURL"]) for _, row in chosen]
    data0, ref = remote_reference_band(http, urls[0], spec.ra, spec.dec, spec.size_px)
    unit = str(ref.get("BUNIT", "electrons/s")).strip()
    bands = [(data0, ref)]
    for url in urls[1:]:
        bands.append((remote_band_on_grid(http, url, ref, data0.shape, unit), ref))
    stack, _ = stack_on_first(bands, unit)
    meta = {
        "header": _hdr_summary(ref),
        "products": urls,
        "exptime_s": [float(row["t_exptime"]) for _, row in chosen],
    }
    return Fetched(
        stack,
        tuple(f.upper() for f, _ in chosen),
        _scale(ref),
        f"{unit} per pixel",
        urls[-1],
        "mast",
        None,
        ".jpg",
        meta,
    )


def _scale(header: Any) -> float:
    return round(math.sqrt(_pix_area_arcsec2(_wcs(header))), 4)


def _jwst_stack(spec: Spec, http: Http, urls: list[str], licence: str) -> Fetched:
    data0, ref = remote_reference_band(http, urls[0], spec.ra, spec.dec, spec.size_px)
    unit = str(ref.get("BUNIT", "MJy/sr")).strip()
    chans = [data0] + [remote_band_on_grid(http, u, ref, data0.shape, unit) for u in urls[1:]]
    meta = {"header": _hdr_summary(ref), "products": urls}
    return Fetched(
        np.stack(chans), spec.bands, _scale(ref), unit, urls[0], licence, None, ".jpg", meta
    )


def fetch_jwst_phangs(spec: Spec, http: Http) -> Fetched:
    gal, cam = spec.params["galaxy"], spec.params["camera"]
    urls = [
        f"{PHANGS_JWST_URL}/{gal}/hlsp_phangs-jwst_jwst_{cam}_{gal}_{f}_v1p1_img.fits"
        for f in spec.params["filters"]
    ]
    return _jwst_stack(spec, http, urls, "phangs_jwst")


def fetch_jwst_mast(spec: Spec, http: Http) -> Fetched:
    stem = spec.params["stem"]
    urls = [f"{MAST_DOWNLOAD}mast:JWST/product/{stem}-{f}_i2d.fits" for f in spec.params["filters"]]
    if "miri" in stem:
        urls = [
            f"{MAST_DOWNLOAD}mast:JWST/product/{stem}_{f}_i2d.fits" for f in spec.params["filters"]
        ]
    return _jwst_stack(spec, http, urls, "mast")


def fetch_galex(spec: Spec, http: Http) -> Fetched:
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astroquery.mast import Observations

    t = _mast_query(
        coordinates=SkyCoord(spec.ra, spec.dec, unit="deg"),
        radius=0.02 * u.deg,
        obs_collection="GALEX",
        dataproduct_type="image",
    )
    if len(t) == 0:
        raise FetchError(f"{spec.id}: no GALEX observations")
    sep = _sep_arcsec(
        spec.ra, spec.dec, np.asarray(t["s_ra"], float), np.asarray(t["s_dec"], float)
    )
    best = None
    for i in np.argsort(sep):
        if sep[i] > 0.45 * 3600:
            break
        prods = Observations.get_product_list(t[i])
        names = [str(p) for p in prods["productFilename"]]
        nd = [n for n in names if n.endswith("-nd-intbgsub.fits.gz")]
        fd = [n for n in names if n.endswith("-fd-intbgsub.fits.gz")]
        if nd and fd:
            uri = {str(p["productFilename"]): str(p["dataURI"]) for p in prods}
            best = (uri[fd[0]], uri[nd[0]], float(t[i]["t_exptime"]))
            break
    if best is None:
        raise FetchError(f"{spec.id}: no GALEX tile with both FUV and NUV within 0.45 deg")
    bands = []
    for data_uri in best[:2]:
        raw = gzip.decompress(http.get(MAST_DOWNLOAD + data_uri, max_bytes=120 * 2**20).content)
        with fits.open(io.BytesIO(raw)) as hdul:
            h = hdul[0].header
            x0, x1, y0, y1 = box_around(h, spec.ra, spec.dec, spec.size_px)
            full = np.asarray(hdul[0].data, dtype=np.float32)
        box = np.full((spec.size_px, spec.size_px), np.nan, np.float32)
        ny, nx = full.shape
        cx0, cx1, cy0, cy1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
        box[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] = full[cy0:cy1, cx0:cx1]
        bands.append((box, box_header(h, x0, y0, spec.size_px, spec.size_px)))
    stack, ref = stack_on_first(bands, "counts/s")
    meta = {
        "header": _hdr_summary(ref),
        "products": [MAST_DOWNLOAD + u_ for u_ in best[:2]],
        "nuv_exptime": best[2],
    }
    return Fetched(
        stack,
        ("FUV", "NUV"),
        1.5,
        "counts/s per pixel (background-subtracted)",
        MAST_DOWNLOAD + best[1],
        "galex",
        None,
        ".jpg",
        meta,
    )


def _euclid_tiles(http: Http, ra: float, dec: float) -> dict[str, list[dict[str, str]]]:
    import csv

    r = http.get(
        IRSA_SIA_URL,
        params={
            "COLLECTION": "euclid_DpdMerBksMosaic",
            "POS": f"CIRCLE {ra} {dec} 0.002",
            "RESPONSEFORMAT": "CSV",
        },
    )
    out: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(r.content.decode())):
        if row["dataproduct_subtype"] == "science" and row["facility_name"] == "Euclid":
            out.setdefault(row["energy_bandpassname"].upper(), []).append(row)
    return out


def fetch_euclid(spec: Spec, http: Http) -> Fetched:
    from astropy.io import fits

    tiles = _euclid_tiles(http, spec.ra, spec.dec)
    bands = []
    urls = []
    zps = []
    size_arcsec = spec.size_px * spec.pixel_scale
    for band in spec.params["bands"]:
        rows = tiles.get(band)
        if not rows:
            raise FetchError(f"{spec.id}: no Euclid Q1 {band} MER tile here")
        row = min(
            rows,
            key=lambda r: float(
                _sep_arcsec(
                    spec.ra, spec.dec, np.array([float(r["s_ra"])]), np.array([float(r["s_dec"])])
                )[0]
            ),
        )
        # The SIA access_url points at irsacloud, which serves whole files only; the IBE
        # cutout parameters are answered by the same path on irsa.ipac.caltech.edu.
        base = row["access_url"].replace(
            "://irsacloud.ipac.caltech.edu/", "://irsa.ipac.caltech.edu/"
        )
        url = f"{base}?center={spec.ra},{spec.dec}&size={size_arcsec:.1f}arcsec"
        raw = http.get(url).content
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        with fits.open(io.BytesIO(raw)) as hdul:
            bands.append((np.asarray(hdul[0].data, dtype=np.float32), hdul[0].header.copy()))
            zps.append(hdul[0].header.get("MAGZERO"))
        urls.append(url)
    # MER mosaics share one 0.1" grid per tile, so this is a pure crop unless tiles differ.
    stack, ref = stack_on_first(bands, "adu")
    zp_txt = ", ".join(f"{b}={z}" for b, z in zip(spec.params["bands"], zps, strict=True))
    unit = f"MER mosaic counts per pixel; AB mag = MAGZERO - 2.5 log10(value) ({zp_txt})"
    return Fetched(
        stack,
        spec.bands,
        _scale(ref),
        unit,
        urls[0],
        "euclid",
        None,
        ".jpg",
        {"header": _hdr_summary(ref), "products": urls, "magzero": zps},
    )


FETCHERS: dict[str, Callable[[Spec, Http], Fetched]] = {
    "legacy": fetch_legacy,
    "unwise": fetch_unwise,
    "hst": fetch_hst,
    "jwst_phangs": fetch_jwst_phangs,
    "jwst_mast": fetch_jwst_mast,
    "galex": fetch_galex,
    "euclid": fetch_euclid,
}
#: Family names accepted by --only.
FAMILIES = {
    "legacy": {"legacy"},
    "unwise": {"unwise"},
    "hst": {"hst"},
    "jwst": {"jwst_phangs", "jwst_mast"},
    "galex": {"galex"},
    "euclid": {"euclid"},
}


# --------------------------------------------------------------------------- quality gate


def quality(data: np.ndarray) -> dict[str, Any]:
    """Fractions of unusable pixels per band; the worst band decides."""
    flat = data.reshape(data.shape[0], -1)
    nan = (~np.isfinite(flat)).mean(axis=1)
    zero = (flat == 0).mean(axis=1)
    bad = np.maximum(nan, zero)
    ok = bool(bad.max() <= MAX_BAD_FRACTION)
    return {
        "ok": ok,
        "nan_fraction": [round(float(v), 4) for v in nan],
        "zero_fraction": [round(float(v), 4) for v in zero],
        "reason": None if ok else f"band {int(bad.argmax())} is {bad.max():.0%} NaN/zero",
    }


# --------------------------------------------------------------------------- build


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr.astype(np.float32), allow_pickle=False)
    return buf.getvalue()


def record_path(out: Path, entry_id: str) -> Path:
    return out / "records" / f"{entry_id}.json"


def load_record(out: Path, entry_id: str) -> dict[str, Any] | None:
    p = record_path(out, entry_id)
    return json.loads(p.read_text()) if p.exists() else None


def build_one(spec: Spec, http: Http, out: Path, fetchers=None) -> dict[str, Any]:
    fetchers = fetchers or FETCHERS
    t0 = time.time()
    try:
        got = fetchers[spec.source](spec, http)
    except Exception as err:  # recorded and retried on the next build
        rec = {
            "id": spec.id,
            "status": "failed",
            "error": f"{type(err).__name__}: {err}",
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write(record_path(out, spec.id), json.dumps(rec, indent=1).encode())
        return rec
    data = np.asarray(got.data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"{spec.id}: fetcher returned shape {data.shape}, want (C, H, W)")
    q = quality(data)
    rec: dict[str, Any] = {
        "id": spec.id,
        "status": "ok" if q["ok"] else "rejected",
        "quality": q,
        "shape": list(data.shape),
        "bands": list(got.bands),
        "pixel_scale_arcsec": got.pixel_scale,
        "flux_unit": got.flux_unit,
        "source_url": got.source_url,
        "licence_key": got.licence_key,
        "meta": got.meta,
        "seconds": round(time.time() - t0, 1),
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if q["ok"]:
        payload = _npy_bytes(data)
        _atomic_write(out / "data" / f"{spec.id}.npy", payload)
        rec["path"] = f"data/{spec.id}.npy"
        rec["sha256"] = hashlib.sha256(payload).hexdigest()
        if got.composite:
            cpath = f"composites/{spec.id}{got.composite_ext}"
            _atomic_write(out / cpath, got.composite)
            rec["composite_path"] = cpath
    _atomic_write(record_path(out, spec.id), json.dumps(rec, indent=1, default=str).encode())
    return rec


def sdss_entries(out: Path, guard: HoldoutGuard) -> list[dict[str, Any]]:
    """Manifest rows for in-place SDSS DEV stamps; never touches the network."""
    sys.path[:0] = [
        p for p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "tools")) if p not in sys.path
    ]
    from realism_loop.judge import holdout_ids

    holdout = holdout_ids(BENCH_MANIFEST)
    entries = json.loads(BENCH_MANIFEST.read_text())["entries"]
    rows = []
    for category, morph in SDSS_CATEGORIES.items():
        picks = [
            e
            for e in entries
            if e["split"] == "DEV"
            and e["survey"] == "sdss_dr17"
            and e["category"] == category
            and (BENCH_DIR / e["npy_path"]).exists()
        ]
        picks.sort(key=lambda e: e["uid"])
        for e in picks[:SDSS_PER_CATEGORY]:
            if int(e["object_id"]) in holdout:
                raise ValueError(f"{e['uid']} is a HOLDOUT object")
            eid = f"sdss_{category}_{e['object_id']}"
            spec = Spec(
                eid,
                "sdss",
                "sdss",
                f"SDSS {e['object_id']}",
                e["ra"],
                e["dec"],
                morph,
                _tags(eid, morph),
                int(e.get("cutout_px", 256)),
                e["pixel_scale_arcsec"],
            )
            if guard.conflicts(spec):
                continue
            lic = LICENCES["sdss"]
            rows.append(
                {
                    "id": eid,
                    "path": os.path.relpath(BENCH_DIR / e["npy_path"], out),
                    "composite_path": None,
                    "instrument": "sdss",
                    "bands": [b.split(".")[-1] for b in e["bands"]],
                    "elements": list(spec.elements),
                    "morphology": morph,
                    "target": spec.target,
                    "ra": e["ra"],
                    "dec": e["dec"],
                    "pixel_scale_arcsec": e["pixel_scale_arcsec"],
                    "flux_unit": f"{e['flux_units']} per pixel",
                    "licence": lic["licence"],
                    "credit": lic["credit"],
                    "source_url": f"local:{e['npy_path']} (SDSS DR17 via bench DEV)",
                }
            )
    return rows


MANIFEST_KEYS = (
    "id",
    "path",
    "composite_path",
    "instrument",
    "bands",
    "elements",
    "morphology",
    "target",
    "ra",
    "dec",
    "pixel_scale_arcsec",
    "flux_unit",
    "licence",
    "credit",
    "source_url",
)


def manifest_row(spec: Spec, rec: dict[str, Any]) -> dict[str, Any]:
    lic = LICENCES[rec["licence_key"]]
    return {
        "id": spec.id,
        "path": rec["path"],
        "composite_path": rec.get("composite_path"),
        "instrument": spec.instrument,
        "bands": rec["bands"],
        "elements": list(spec.elements),
        "morphology": spec.morphology,
        "target": spec.target,
        "ra": spec.ra,
        "dec": spec.dec,
        "pixel_scale_arcsec": rec["pixel_scale_arcsec"],
        "flux_unit": rec["flux_unit"],
        "licence": lic["licence"],
        "credit": lic["credit"],
        "source_url": rec["source_url"],
    }


def write_manifest(specs: Sequence[Spec], out: Path, extra_rows: Iterable[dict] = ()) -> dict:
    images = list(extra_rows)
    for spec in specs:
        rec = load_record(out, spec.id)
        if rec and rec.get("status") == "ok" and (out / rec["path"]).exists():
            images.append(manifest_row(spec, rec))
    for row in images:
        if tuple(row) != MANIFEST_KEYS:
            raise ValueError(f"{row.get('id')}: manifest keys {tuple(row)} != {MANIFEST_KEYS}")
        bad = set(row["elements"]) - set(ELEMENTS)
        if bad or row["morphology"] not in MORPHOLOGIES:
            raise ValueError(f"{row['id']}: unknown tags {bad or row['morphology']}")
    manifest = {"images": images}
    _atomic_write(out / "manifest.json", json.dumps(manifest, indent=1).encode())
    return manifest


def build(
    out: Path = OUT_DIR,
    *,
    families: Sequence[str] | None = None,
    http: Http | None = None,
    specs: Sequence[Spec] | None = None,
    guard: HoldoutGuard | None = None,
    fetchers: dict[str, Callable[[Spec, Http], Fetched]] | None = None,
    include_sdss: bool = True,
    retry_rejected: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    specs = list(specs if specs is not None else build_specs())
    guard = guard or HoldoutGuard.from_manifest()
    blocked = {s.id: guard.conflicts(s) for s in specs}
    for sid, hits in blocked.items():
        if hits:
            log(f"BLOCKED {sid}: footprint overlaps HOLDOUT {hits[:3]}")
    sources = set().union(*(FAMILIES[f] for f in families)) if families else None
    todo = [s for s in specs if not blocked[s.id] and (sources is None or s.source in sources)]
    http = http or Http()
    status = Counter()
    for spec in todo:
        rec = load_record(out, spec.id)
        done = rec and (
            rec["status"] == "ok"
            and (out / rec.get("path", "")).exists()
            or rec["status"] == "rejected"
            and not retry_rejected
        )
        if done:
            status[f"cached_{rec['status']}"] += 1
            continue
        rec = build_one(spec, http, out, fetchers)
        status[rec["status"]] += 1
        extra = rec.get("error") or (rec.get("quality") or {}).get("reason") or ""
        mb = getattr(http, "bytes_in", 0) / 2**20
        log(f"{rec['status']:8s} {spec.id} {extra} [{mb:.1f} MB so far]")
    rows = sdss_entries(out, guard) if include_sdss else []
    manifest = write_manifest([s for s in specs if not blocked[s.id]], out, rows)
    log(f"build: {dict(status)}; manifest has {len(manifest['images'])} images")
    return {
        "status": dict(status),
        "blocked": {k: v for k, v in blocked.items() if v},
        "manifest": manifest,
    }


# --------------------------------------------------------------------------- previews


def stretch_rgb(chw: np.ndarray) -> np.ndarray:
    """Per-band asinh preview: blue = first band, red = last (grey for one band)."""
    arr = np.asarray(chw, dtype=np.float64)
    chans = []
    for band in arr:
        finite = band[np.isfinite(band)]
        if finite.size == 0:
            chans.append(np.zeros_like(band))
            continue
        lo, med, hi = np.percentile(finite, [1.0, 50.0, 99.7])
        sky_sigma = 1.4826 * np.median(np.abs(finite - med)) or (hi - lo) * 1e-3 or 1.0
        x = np.arcsinh(np.clip(band - med, 0, None) / (3 * sky_sigma))
        top = np.arcsinh(max(hi - med, 1e-12) / (3 * sky_sigma)) or 1.0
        chans.append(np.nan_to_num(np.clip(x / top, 0, 1)))
    if len(chans) == 1:
        rgb = [chans[0]] * 3
    elif len(chans) == 2:
        rgb = [chans[1], 0.5 * (chans[0] + chans[1]), chans[0]]
    else:
        rgb = [chans[-1], chans[len(chans) // 2], chans[0]]
    return (np.stack(rgb, axis=-1) * 255).astype(np.uint8)


def contact_sheet(out: Path = OUT_DIR, thumb: int = 256, per_row: int = 6) -> list[Path]:
    from PIL import Image, ImageDraw

    manifest = json.loads((out / "manifest.json").read_text())
    groups: dict[str, list[dict]] = {}
    for row in manifest["images"]:
        groups.setdefault(row["instrument"], []).append(row)
    written = []
    for inst, rows in sorted(groups.items()):
        cells = []
        for row in rows:
            data = np.load(out / row["path"])
            # Arrays keep FITS row order (row 0 = south); flip so north is up beside the JPEGs.
            rgb = np.ascontiguousarray(stretch_rgb(data)[::-1])
            img = Image.fromarray(rgb).resize((thumb, thumb), Image.LANCZOS)
            tiles = [img]
            if row["composite_path"]:
                comp = Image.open(out / row["composite_path"]).convert("RGB")
                tiles.append(comp.resize((thumb, thumb), Image.LANCZOS))
            cell = Image.new("RGB", (thumb * len(tiles), thumb + 30), "black")
            for i, t in enumerate(tiles):
                cell.paste(t, (i * thumb, 0))
            d = ImageDraw.Draw(cell)
            d.text((3, thumb + 2), row["id"], fill="white")
            d.text(
                (3, thumb + 15),
                f'{"/".join(row["bands"])} {data.shape[1]}px {row["pixel_scale_arcsec"]}"/px',
                fill=(180, 180, 180),
            )
            cells.append(cell)
        cw = max(c.width for c in cells)
        ncol = max(1, min(per_row, (per_row * thumb) // cw or 1))
        nrow = -(-len(cells) // ncol)
        sheet = Image.new("RGB", (ncol * cw, nrow * (thumb + 30)), (20, 20, 20))
        for i, c in enumerate(cells):
            sheet.paste(c, ((i % ncol) * cw, (i // ncol) * (thumb + 30)))
        path = out / "contact_sheets" / f"{inst}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
        written.append(path)
    return written


# --------------------------------------------------------------------------- coverage


def coverage_tables(manifest: dict[str, Any]) -> str:
    images = manifest["images"]

    def table(axis: Sequence[str], key: str) -> str:
        counts = Counter()
        for row in images:
            vals = row[key] if isinstance(row[key], list) else [row[key]]
            for v in vals:
                counts[(row["instrument"], v)] += 1
        head = "| instrument | " + " | ".join(axis) + " |"
        sep = "|---" * (len(axis) + 1) + "|"
        lines = [head, sep]
        for inst in INSTRUMENTS:
            cells = [str(counts[(inst, a)]) if counts[(inst, a)] else "." for a in axis]
            lines.append(f"| {inst} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    per_inst = Counter(r["instrument"] for r in images)
    per_band = Counter(f"{r['instrument']}:{b}" for r in images for b in r["bands"])
    lines = [
        f"{len(images)} images",
        "per instrument: " + ", ".join(f"{k}={per_inst[k]}" for k in INSTRUMENTS),
        "per band: " + ", ".join(f"{k}={v}" for k, v in sorted(per_band.items())),
        "",
        "instrument x element ('.' = empty cell)",
        table(ELEMENTS, "elements"),
        "",
        "instrument x morphology",
        table(MORPHOLOGIES, "morphology"),
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--only", nargs="*", choices=sorted(FAMILIES))
    b.add_argument("--retry-rejected", action="store_true")
    b.add_argument("--no-sdss", action="store_true")
    sub.add_parser("contact-sheet")
    sub.add_parser("coverage")
    args = p.parse_args(argv)
    if args.cmd == "build":
        build(
            args.out,
            families=args.only,
            include_sdss=not args.no_sdss,
            retry_rejected=args.retry_rejected,
        )
    elif args.cmd == "contact-sheet":
        for path in contact_sheet(args.out):
            print(path)
    elif args.cmd == "coverage":
        text = coverage_tables(json.loads((args.out / "manifest.json").read_text()))
        _atomic_write(args.out / "coverage.txt", text.encode())
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
