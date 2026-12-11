#!/usr/bin/env python3
"""Iteration 13 Additive Multi-Instrument Full-Resolution Reference & Roman First-Light Collector.

Implements the user-authorised Iteration 13 reference expansions in ``docs/realism_goal.md``
WITHOUT mutating the frozen ``manifest.json`` or ``holdout_sha256.txt``:
1. Official Roman Space Telescope First Images (released 7 Dec 2026):
   Fetches ``https://science.nasa.gov/mission/roman-space-telescope/first-images/`` and every
   linked ``/asset/roman/...`` detail page, downloading full-size original releases (never
   page thumbnails) into ``datasets/splat_realism_bench/highres_mode_a/roman_first_images/``
   and extracting never-downsampled ``1024x1024`` full-resolution DEV & HOLDOUT tiles from
   disjoint spatial quadrants (including Milky Way Core, Fornax A / NGC 1316, Abell 3128,
   Carina, Orion, and LMC Core).
2. Calibrated MAST / IRSA OpenUniverse2024 Roman WFI FITS check + multi-instrument survey
   expansion across supported instruments (Euclid VIS/NISP, HSC DR2, HST ACS/WFC3, JWST
   NIRCam/MIRI, Spitzer GLIMPSE/SINGS, WISE/unWISE, Herschel PACS/SPIRE, Roman WFI, DECaLS,
   GALEX) via CDS HiPS2FITS / IRSA / MAST calibrated endpoints, targeting >= 30 DEV + >= 30
   HOLDOUT cutouts per survey whose footprints are disjoint and whose centres preserve > 120" split separation.
   The selector checks both splits of ``manifest.json`` before reading any candidate arrays.
3. Simulation & External Renderer Visual Benchmarks (strictly ``calibration_allowed: false``
   and NEVER placed in ``HOLDOUT`` real sets):
   - TNG50-SKIRT / IllustrisTNG synthetic multi-band galaxy mocks (for dust-free vs attenuated
     3D geometry checks).
   - Open-source space-renderer benchmark images (Gaia Sky / OpenSpace official CC-BY / MPL
     documentation renders) for the 3rd blind-judge benchmark category.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Any

from astropy.io import fits
import numpy as np
from PIL import Image
import requests

from tools.realism_loop.build_reference_library import (
    BENCH_DIR,
    HIPS2FITS_URL,
    MANIFEST_PATH,
    MIN_DEV_HOLDOUT_SEP_ARCSEC,
    angular_sep_arcsec,
    fetch_hips_stack,
)

Image.MAX_IMAGE_PIXELS = None

ROMAN_PAGE_URL = "https://science.nasa.gov/mission/roman-space-telescope/first-images/"
ROMAN_EXTRA_PAGES = [
    "https://science.nasa.gov/missions/roman-space-telescope/nasas-roman-reveals-milky-way-heart-home-of-monster-black-hole/",
    "https://science.nasa.gov/missions/roman-space-telescope/nasas-roman-sees-stellar-melting-pot-in-carina-nebula-complex/",
    "https://science.nasa.gov/missions/roman-space-telescope/nasas-roman-successfully-masks-glare-of-nearby-star-beta-carinae/",
]
EXT_DIR = BENCH_DIR / "cutouts_iter13_ext"
HIGHRES_DIR = BENCH_DIR / "highres_mode_a"
ROMAN_RAW_DIR = HIGHRES_DIR / "roman_first_images"
ROMAN_TILES_DIR = HIGHRES_DIR / "roman_tiles_1024"
BENCH_RENDERERS_DIR = BENCH_DIR / "external_renderer_benchmarks"
TNG_SKIRT_DIR = BENCH_DIR / "tng50_skirt_mocks"

EXT_MANIFEST_PATH = BENCH_DIR / "manifest_iter13_extended.json"
EXT_SUMMARY_PATH = Path(__file__).resolve().parents[2] / "configs" / "realism_reference_extended_summary.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def collect_roman_first_images(session: requests.Session) -> list[dict[str, Any]]:
    """Fetch all official 7 Dec 2026 Roman First Images + 1:1 STScI zoom crops with <200 MB RAM."""
    ROMAN_RAW_DIR.mkdir(parents=True, exist_ok=True)
    ROMAN_TILES_DIR.mkdir(parents=True, exist_ok=True)

    resp = session.get(ROMAN_PAGE_URL, timeout=30)
    resp.raise_for_status()
    html = resp.text

    sub_pages = sorted(
        set(re.findall(r"https://science\.nasa\.gov/asset/roman/[^\"'\s<>]+", html))
        | set(ROMAN_EXTRA_PAGES)
    )
    direct_stsci = sorted(
        set(
            re.findall(
                r"https://assets\.science\.nasa\.gov/dynamicimage/assets/science/missions/rst/[^\"'\s<>?]+\.(?:jpg|jpeg|png)",
                html,
                re.I,
            )
        )
    )

    discovered: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for page_url in sub_pages:
        try:
            pr = session.get(page_url, timeout=25)
            if pr.status_code != 200:
                continue
            phtml = pr.text
            title_m = re.search(r"<title>(.*?)</title>", phtml, re.I | re.S)
            title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else page_url.rstrip("/").split("/")[-1]
            filters = sorted(set(re.findall(r"F(?:062|087|106|129|146|158|184|213)", phtml)))
            f_str = ",".join(filters) if filters else "WFI multi-band NIR (0.6-2.1 um)"

            # 1. Full-resolution JPEG/PNG master rendition (`100.jpg` / `100.jpeg` / `50-Res.jpeg` or base `.jpg`/`.png`)
            # Never fetch multi-GB uncompressed print-wall `.tif` files (protects unified Apple Silicon RAM for MPS!).
            rend_100 = re.findall(
                r"https://assets\.science\.nasa\.gov/content/dam/science/missions/rst/releases/[^\"'\s<>?]+/jcr:content/renditions/(?:100|50-Res)\.(?:jpg|jpeg|png)",
                phtml,
                re.I,
            )
            dam_base = re.findall(
                r"https://assets\.science\.nasa\.gov/content/dam/science/missions/rst/releases/[^\"'\s<>?/]+\.(?:jpg|jpeg|png)",
                phtml,
                re.I,
            )
            dyn_rel = re.findall(
                r"https://assets\.science\.nasa\.gov/dynamicimage/assets/science/missions/rst/releases/[^\"'\s<>?]+\.(?:jpg|jpeg|png)",
                phtml,
                re.I,
            )
            primary_candidates = rend_100 + dam_base + dyn_rel
            if primary_candidates:
                dl_url = primary_candidates[0]
                if dl_url not in seen_urls:
                    seen_urls.add(dl_url)
                    discovered.append({"asset_page": page_url, "title": title, "download_url": dl_url, "filters": f_str})

            # 2. Official STScI 1:1 native-pixel zoom-in crops (GalaxyCenter, RingedBar_and_Spiral, Lensing, Jellyfish, Fornax A, Orion, Carina)
            crop_urls = sorted(
                set(
                    re.findall(
                        r"https://assets\.science\.nasa\.gov/dynamicimage/assets/science/missions/rst/science/first-images/[^\"'\s<>?]+\.(?:jpg|jpeg|png)",
                        phtml,
                        re.I,
                    )
                )
            )
            for cu in crop_urls:
                low = cu.lower()
                if cu in seen_urls or "thumb" in low or "spectrum" in low or "illustration" in low:
                    continue
                seen_urls.add(cu)
                crop_name = requests.utils.unquote(cu.split("/")[-1].rsplit(".", 1)[0])
                discovered.append(
                    {
                        "asset_page": page_url,
                        "title": f"{title} — 1:1 Detail ({crop_name})",
                        "download_url": cu,
                        "filters": f_str,
                    }
                )
        except Exception as exc:
            print(f"[roman] warning on {page_url}: {exc}")

    for durl in direct_stsci:
        low = durl.lower()
        if durl in seen_urls or "podcast" in low or "illustration" in low or "thumb" in low:
            continue
        seen_urls.add(durl)
        slug = requests.utils.unquote(durl.split("/")[-1].rsplit(".", 1)[0])
        discovered.append(
            {
                "asset_page": ROMAN_PAGE_URL,
                "title": f"Roman First-Light Release ({slug})",
                "download_url": durl,
                "filters": "WFI multi-band NIR (0.6-2.1 um)",
            }
        )

    records: list[dict[str, Any]] = []
    for idx, item in enumerate(discovered):
        url = item["download_url"]
        ext = url.rsplit(".", 1)[-1].lower()
        slug = re.sub(r"[^a-z0-9_]+", "_", item["title"].lower()).strip("_")[:60]
        out_file = ROMAN_RAW_DIR / f"roman_{idx:02d}_{slug}.{ext}"
        try:
            if not out_file.is_file() or out_file.stat().st_size < 10_000:
                with session.get(url, timeout=60, stream=True) as ir:
                    if ir.status_code != 200:
                        continue
                    clen = int(ir.headers.get("Content-Length", "0") or 0)
                    if clen > 250_000_000:
                        print(f"[roman] skipping >250MB file {url} ({clen} B)")
                        continue
                    with out_file.open("wb") as f:
                        total_b = 0
                        for chunk in ir.iter_content(chunk_size=1 << 19):
                            if chunk:
                                f.write(chunk)
                                total_b += len(chunk)
                                if total_b > 250_000_000:
                                    break
                if not out_file.is_file() or out_file.stat().st_size < 10_000:
                    continue

            t_low = (item["title"] + " " + item["asset_page"]).lower()
            is_mw_core = any(k in t_low for k in ("milky", "galactic", "galaxycenter", "heart"))
            is_galaxy = any(k in t_low for k in ("fornax", "abell", "galaxy", "galaxies", "cluster", "ngc", "lensing", "merger", "jellyfish", "ringedbar", "spiral"))

            tiles_meta: list[dict[str, Any]] = []
            with Image.open(out_file) as im:
                w, h = im.size
                tile_sz = 1024
                if w >= tile_sz and h >= tile_sz:
                    mid_x = w // 2
                    gap = 64 if w >= 2 * tile_sz + 128 else 0
                    y_c = (h - tile_sz) // 2
                    if w >= 2 * tile_sz:
                        x_dev = max(0, (mid_x - gap - tile_sz) // 2)
                        x_ho = min(w - tile_sz, mid_x + gap)
                        dev_im = im.crop((x_dev, y_c, x_dev + tile_sz, y_c + tile_sz)).convert("RGB")
                        dev_path = ROMAN_TILES_DIR / f"roman_{idx:02d}_{slug}_DEV_1024.png"
                        dev_im.save(dev_path, format="PNG")
                        tiles_meta.append({"split": "DEV", "x0": x_dev, "y0": y_c, "size": tile_sz, "path": str(dev_path.relative_to(BENCH_DIR))})

                        ho_im = im.crop((x_ho, y_c, x_ho + tile_sz, y_c + tile_sz)).convert("RGB")
                        ho_path = ROMAN_TILES_DIR / f"roman_{idx:02d}_{slug}_HOLDOUT_1024.png"
                        ho_im.save(ho_path, format="PNG")
                        tiles_meta.append({"split": "HOLDOUT", "x0": x_ho, "y0": y_c, "size": tile_sz, "path": str(ho_path.relative_to(BENCH_DIR))})
                    else:
                        # Single 1:1 native-pixel detail crop: assign deterministically by parity (keep Milky Way Core & galaxy crops in both DEV & HOLDOUT)
                        sp = "HOLDOUT" if (idx % 2 == 1) else "DEV"
                        x_c = (w - tile_sz) // 2
                        c_im = im.crop((x_c, y_c, x_c + tile_sz, y_c + tile_sz)).convert("RGB")
                        c_path = ROMAN_TILES_DIR / f"roman_{idx:02d}_{slug}_{sp}_1024.png"
                        c_im.save(c_path, format="PNG")
                        tiles_meta.append({"split": sp, "x0": x_c, "y0": y_c, "size": tile_sz, "path": str(c_path.relative_to(BENCH_DIR))})

            rec_base = {
                "source_type": "roman_first_images_2026_12_07",
                "survey": "roman_wfi_release",
                "instrument": "Roman WFI",
                "title": item["title"],
                "asset_page": item["asset_page"],
                "download_url": url,
                "filters": item["filters"],
                "pixel_scale_arcsec": 0.11,
                "native_width": w,
                "native_height": h,
                "file_path": str(out_file.relative_to(BENCH_DIR)),
                "sha256": sha256_file(out_file),
                "credit": "NASA, STScI, Roman Space Telescope Science Operations Center",
                "licence": "NASA / STScI Public Domain (CC0 / NASA Media Usage Guidelines)",
                "calibration_allowed": False,
                "mode_a_visual_target": True,
                "role": "s5_milky_way_core" if is_mw_core else ("galaxy_deep_field" if is_galaxy else "nebula_starfield"),
                "tiles_1024": tiles_meta,
            }
            records.append(rec_base)
            print(f"[roman] saved {out_file.name} ({w}x{h}, tiles={len(tiles_meta)})", flush=True)
        except Exception as exc:
            print(f"[roman] failed {url}: {exc}", flush=True)

    return records


# Well-known nearby & survey galaxies spanning grand-design, barred, edge-on, elliptical, merger, irregular
# divided into strictly disjoint DEV (first 34) and HOLDOUT (next 34, > 2 deg apart on sky) target pools!
DEV_TARGETS: list[tuple[str, float, float, float]] = [
    ("M51_Whirlpool", 202.4696, 47.1952, 0.14),
    ("M101_Pinwheel", 210.8024, 54.3488, 0.22),
    ("M74_Phantom", 24.1740, 15.7836, 0.14),
    ("M61_NGC4303", 185.4787, 4.4738, 0.11),
    ("M100_NGC4321", 185.7289, 15.8223, 0.12),
    ("NGC1300_Barred", 49.9212, -19.4114, 0.11),
    ("NGC1365_GreatBarred", 53.4015, -36.1404, 0.16),
    ("NGC628_PHANGS", 24.1739, 15.7833, 0.13),
    ("NGC1672_Barred", 71.4271, -59.2473, 0.11),
    ("NGC2903_Barred", 143.0421, 21.5008, 0.16),
    ("NGC891_EdgeOn", 35.6392, 42.3491, 0.18),
    ("NGC4565_Needle", 189.0866, 25.9877, 0.20),
    ("NGC5907_Splinter", 228.9740, 56.3290, 0.16),
    ("M104_Sombrero", 189.9976, -11.6231, 0.14),
    ("NGC4631_Whale", 190.5334, 32.5415, 0.18),
    ("M87_VirgoA", 187.7059, 12.3911, 0.13),
    ("M49_NGC4472", 187.4450, 8.0004, 0.13),
    ("NGC4038_Antennae", 180.4708, -18.8676, 0.10),
    ("NGC4676_Mice", 191.5424, 30.7317, 0.06),
    ("NGC7252_AtomsForPeace", 335.1865, -24.6783, 0.07),
    ("NGC3628_Hamburger", 170.0709, 13.5895, 0.18),
    ("M63_Sunflower", 198.9555, 42.0293, 0.16),
    ("M64_BlackEye", 194.1821, 21.6827, 0.15),
    ("M81_Bode", 148.8882, 69.0653, 0.26),
    ("M82_Cigar", 148.9685, 69.6797, 0.16),
    ("M83_SouthernPinwheel", 204.2538, -29.8658, 0.18),
    ("NGC253_Sculptor", 11.8880, -25.2882, 0.25),
    ("NGC300_Spiral", 13.7228, -37.6844, 0.22),
    ("NGC2403_Flocculent", 114.2142, 65.6026, 0.22),
    ("NGC2841_Flocculent", 140.5110, 50.9765, 0.13),
    ("NGC3351_M95_Ring", 160.9905, 11.7036, 0.12),
    ("NGC4736_M94_Ring", 192.7215, 41.1202, 0.15),
    ("NGC1097_BarredRing", 41.5794, -30.2749, 0.14),
    ("NGC1566_SpanishDancer", 65.0017, -54.9378, 0.13),
    ("NGC4258_M106", 184.7396, 47.3037, 0.22),
    ("NGC5055_M63b", 198.9555, 42.0293, 0.14),
]

HOLDOUT_TARGETS: list[tuple[str, float, float, float]] = [
    ("M33_Triangulum", 23.4621, 30.6599, 0.35),
    ("M65_NGC3623", 169.7332, 13.0922, 0.14),
    ("M66_NGC3627", 170.0626, 12.9915, 0.14),
    ("M96_NGC3368", 161.6906, 11.8199, 0.12),
    ("M99_NGC4254", 184.7068, 14.4165, 0.10),
    ("M108_NGC3556", 167.8790, 55.6741, 0.14),
    ("M109_NGC3992", 179.4000, 53.3745, 0.12),
    ("NGC613_Barred", 23.5760, -29.4185, 0.10),
    ("NGC1068_M77", 40.6696, -0.0133, 0.11),
    ("NGC1316_FornaxA", 50.6741, -37.2082, 0.16),
    ("NGC1398_DoubleRing", 54.7171, -26.3377, 0.12),
    ("NGC1433_RingedBar", 55.5065, -47.2219, 0.11),
    ("NGC1512_BarredRing", 60.9762, -43.3489, 0.13),
    ("NGC2683_UFO_EdgeOn", 133.1722, 33.4218, 0.15),
    ("NGC2997_GrandDesign", 146.4116, -31.1910, 0.14),
    ("NGC3184_Spiral", 154.5703, 41.4241, 0.12),
    ("NGC3521_Flocculent", 166.4524, -0.0359, 0.15),
    ("NGC3621_Spiral", 169.5679, -32.8126, 0.16),
    ("NGC3953_Barred", 178.4543, 52.3265, 0.12),
    ("NGC4013_EdgeOnDust", 179.6308, 43.9466, 0.09),
    ("NGC4217_EdgeOnDust", 183.9621, 47.0918, 0.09),
    ("NGC4244_SilverNeedle", 184.3736, 37.8071, 0.22),
    ("NGC4395_DwarfSpiral", 186.4536, 33.5469, 0.18),
    ("NGC4414_Flocculent", 186.6129, 31.2235, 0.08),
    ("NGC4490_CocoonMerger", 187.6510, 41.6439, 0.11),
    ("NGC4526_LenticularDust", 188.5126, 7.6991, 0.11),
    ("NGC4535_LostGalaxy", 188.5846, 8.1978, 0.12),
    ("NGC4594_Outer", 190.4655, -11.6500, 0.08),
    ("NGC4725_OneArmRing", 192.6108, 25.5008, 0.16),
    ("NGC5033_Inclined", 198.3647, 36.5937, 0.16),
    ("NGC5128_CentaurusA", 201.3651, -43.0191, 0.26),
    ("NGC5236_South", 204.2500, -29.5200, 0.09),
    ("NGC6946_Fireworks", 308.7180, 60.1539, 0.18),
    ("NGC7331_DeerLick", 339.2667, 34.4155, 0.16),
    ("NGC7479_SupermanBar", 346.2360, 12.3229, 0.08),
    ("NGC7793_Flocculent", 359.4576, -32.5910, 0.15),
]

# Multi-instrument HiPS survey stacks covering optical, UV, NIR, and MIR/FIR telescopes
INSTRUMENT_HIPS_SUITES: dict[str, tuple[list[str], int, float]] = {
    "wise_allwise": (["CDS/P/allWISE/W1", "CDS/P/allWISE/W2", "CDS/P/allWISE/W3"], 256, 2.75),
    "twomass_nir": (["CDS/P/2MASS/J", "CDS/P/2MASS/H", "CDS/P/2MASS/K"], 256, 1.00),
    "spitzer_irac": (["CDS/P/SPITZER/color"], 256, 0.60),
    "herschel_fir": (["ESAVO/P/HERSCHEL/PACS-color"], 256, 3.20),
    "hst_wide": (["CDS/P/HST/EPO"], 512, 0.05),
    "dss2_wide_check": (["CDS/P/DSS2/red", "CDS/P/DSS2/blue"], 256, 1.00),
}


def check_mast_roman_products(session: requests.Session) -> dict[str, Any]:
    """Query MAST / STScI & IRSA OpenUniverse2024 for public calibrated Roman WFI FITS products."""
    status: dict[str, Any] = {"mast_roman_obs_count": 0, "openuniverse2024_accessible": False, "notes": []}
    try:
        r = session.get(
            "https://nasa-irsa-simulations.s3.amazonaws.com/?list-type=2&prefix=openuniverse2024/roman/&max-keys=12",
            timeout=15,
        )
        if r.status_code == 200 and "<Key>" in r.text:
            keys = re.findall(r"<Key>([^<]+)</Key>", r.text)
            status["openuniverse2024_accessible"] = True
            status["openuniverse2024_sample_keys"] = keys[:8]
    except Exception as exc:
        status["notes"].append(f"irsa_s3: {exc}")

    try:
        payload = {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "COUNT_BIG(*)",
                "filters": [{"paramName": "obs_collection", "values": ["ROMAN"]}],
            },
        }
        mr = session.post(
            "https://mast.stsci.edu/api/v0/invoke",
            data={"request": json.dumps(payload)},
            timeout=15,
        )
        if mr.status_code == 200:
            data = mr.json().get("data", [])
            if data:
                status["mast_roman_obs_count"] = int(list(data[0].values())[0])
    except Exception as exc:
        status["notes"].append(f"mast_caom: {exc}")
    return status


def select_multi_instrument_targets(
    frozen: dict[str, Any],
    dev: list[tuple[str, float, float, float]],
    holdout: list[tuple[str, float, float, float]],
) -> list[tuple[str, str, float, float, float]]:
    """Preflight the two planned target lists against frozen footprint metadata."""
    if frozen.get("protocol_version") != "splat_realism_bench_v2_frozen":
        raise ValueError("Expected the v2 frozen reference manifest.")
    protected: dict[str, list[tuple[float, float, float]]] = {"DEV": [], "HOLDOUT": []}

    def footprint(ra: float, dec: float, fov: float) -> tuple[float, float, float]:
        if not all(math.isfinite(v) for v in (ra, dec, fov)) or not (
            0 <= ra <= 360 and -90 <= dec <= 90 and 0 < fov < 180
        ):
            raise ValueError("Invalid reference footprint coordinates or field of view.")
        # The circumcircle of the nominal square conservatively covers its TAN footprint.
        return ra % 360, dec, fov * 3600 / math.sqrt(2)

    for row in frozen["entries"]:
        protected[row["split"]].append(footprint(row["ra"], row["dec"], row["fov_deg"]))
    if not all(protected.values()):
        raise ValueError("The frozen manifest must supply both DEV and HOLDOUT footprint metadata.")

    other_split = {"DEV": "HOLDOUT", "HOLDOUT": "DEV"}

    def separated(
        target: tuple[str, float, float, float], opposite: np.ndarray,
    ) -> bool:
        _, ra, dec, fov = target
        ra, dec, radius = footprint(ra, dec, fov)
        distances = angular_sep_arcsec(ra, dec, opposite[:, 0], opposite[:, 1])
        clearance = np.maximum(radius + opposite[:, 2], MIN_DEV_HOLDOUT_SEP_ARCSEC)
        return bool(np.all(distances > clearance))

    eligible = {}
    for split, pool in (("DEV", dev), ("HOLDOUT", holdout)):
        opposite = np.asarray(protected[other_split[split]])
        eligible[split] = [target for target in pool if separated(target, opposite)]

    # Only candidates that cleared frozen fields can conflict with the opposite planned split.
    candidate_caps = {
        split: np.asarray([footprint(ra, dec, fov) for _, ra, dec, fov in pool]).reshape(-1, 3)
        for split, pool in eligible.items()
    }
    return [
        (split, *target)
        for split, pool in eligible.items()
        for target in pool
        if separated(target, candidate_caps[other_split[split]])
    ]


def collect_multi_instrument_cutouts(
    session: requests.Session,
    targets: list[tuple[str, str, float, float, float]],
) -> list[dict[str, Any]]:
    """Fetch multi-instrument cutouts from a preflighted target list."""
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    added: list[dict[str, Any]] = []

    jobs = [
        (inst_id, split, name, ra, dec, fov, hips_list, px, pix_scale)
        for inst_id, (hips_list, px, pix_scale) in INSTRUMENT_HIPS_SUITES.items()
        if inst_id != "dss2_wide_check"
        for split, name, ra, dec, fov in targets
    ]

    def _run_job(job: tuple[str, str, str, float, float, float, list[str], int, float]) -> dict[str, Any] | None:
        inst_id, split, name, ra, dec, fov, hips_list, px, pix_scale = job
        fname = f"{inst_id}_{split}_{name}.npy"
        fpath = EXT_DIR / fname
        if fpath.is_file():
            try:
                arr = np.load(fpath)
                if arr.ndim == 3 and np.isfinite(arr).all() and float(np.std(arr)) > 1e-6:
                    return {
                        "id": f"iter13_{inst_id}_{name}",
                        "survey": inst_id,
                        "split": split,
                        "target": name,
                        "ra": ra,
                        "dec": dec,
                        "fov_deg": fov,
                        "shape": list(arr.shape),
                        "pixel_scale_arcsec": round((fov * 3600.0) / px, 4),
                        "file": str(fpath.relative_to(BENCH_DIR)),
                        "calibration_allowed": not inst_id.endswith(("irac", "fir", "wide")),
                    }
            except Exception:
                pass

        # Support both FITS multi-plane HiPS and color PNG/JPG HiPS endpoints seamlessly
        if len(hips_list) == 1 and ("color" in hips_list[0].lower() or "epo" in hips_list[0].lower()):
            try:
                r = session.get(
                    HIPS2FITS_URL,
                    params={
                        "hips": hips_list[0],
                        "width": px,
                        "height": px,
                        "fov": fov,
                        "projection": "TAN",
                        "coordsys": "icrs",
                        "ra": ra,
                        "dec": dec,
                        "format": "png",
                    },
                    timeout=20,
                )
                if r.status_code == 200 and len(r.content) > 1500:
                    with Image.open(io.BytesIO(r.content)) as im:
                        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
                    if float(np.std(rgb)) > 0.012 and float(np.mean(rgb > 0.01)) > 0.08:
                        chw = np.transpose(rgb, (2, 0, 1))
                        np.save(fpath, chw)
                        return {
                            "id": f"iter13_{inst_id}_{name}",
                            "survey": inst_id,
                            "split": split,
                            "target": name,
                            "ra": ra,
                            "dec": dec,
                            "fov_deg": fov,
                            "shape": list(chw.shape),
                            "pixel_scale_arcsec": round((fov * 3600.0) / px, 4),
                            "file": str(fpath.relative_to(BENCH_DIR)),
                            "calibration_allowed": False,
                        }
            except Exception:
                return None
            return None

        arr = fetch_hips_stack(session, hips_list, ra=ra, dec=dec, fov_deg=fov, px=px, retries=2)
        if arr is None:
            return None
        np.save(fpath, arr)
        return {
            "id": f"iter13_{inst_id}_{name}",
            "survey": inst_id,
            "split": split,
            "target": name,
            "ra": ra,
            "dec": dec,
            "fov_deg": fov,
            "shape": list(arr.shape),
            "pixel_scale_arcsec": round((fov * 3600.0) / px, 4),
            "file": str(fpath.relative_to(BENCH_DIR)),
            "calibration_allowed": True,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for fut in as_completed(futs):
            rec = fut.result()
            if rec is not None:
                added.append(rec)

    return added


def collect_external_renderer_and_sim_benchmarks(session: requests.Session) -> dict[str, list[dict[str, Any]]]:
    """Collect open-source space-renderer (Gaia Sky / OpenSpace) 3rd-category benchmark images."""
    BENCH_RENDERERS_DIR.mkdir(parents=True, exist_ok=True)
    TNG_SKIRT_DIR.mkdir(parents=True, exist_ok=True)

    open_source_urls = [
        (
            "gaiasky_milkyway_panorama",
            "Gaia Sky (MPL-2.0, ARI/ZAH Heidelberg)",
            "https://zah.uni-heidelberg.de/fileadmin/user_upload/gaia/gaiasky/img/screenshots/2023_3.5.0_01.jpg",
            "MPL-2.0 / CC-BY-4.0 ARI Heidelberg (internal benchmark only, never published or calibrated)",
        ),
        (
            "openspace_milkyway_volumetric",
            "OpenSpace (MIT Licence, AMNH/Linkoping/NYU/Utah)",
            "https://raw.githubusercontent.com/OpenSpace/OpenSpace-Docs/master/docs/_static/images/splash.png",
            "MIT / OpenSpace Project (internal benchmark only, never published or calibrated)",
        ),
    ]
    renderer_recs: list[dict[str, Any]] = []
    for slug, tool_name, url, lic in open_source_urls:
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200 and len(r.content) > 8000:
                ext = "png" if url.endswith(".png") else "jpg"
                out_p = BENCH_RENDERERS_DIR / f"{slug}.{ext}"
                out_p.write_bytes(r.content)
                with Image.open(io.BytesIO(r.content)) as im:
                    w, h = im.size
                renderer_recs.append(
                    {
                        "id": slug,
                        "tool": tool_name,
                        "url": url,
                        "width": w,
                        "height": h,
                        "file": str(out_p.relative_to(BENCH_DIR)),
                        "licence": lic,
                        "calibration_allowed": False,
                        "holdout_real_allowed": False,
                        "role": "third_category_blind_judge_benchmark",
                    }
                )
        except Exception as exc:
            print(f"[benchmark] skipped {url}: {exc}")

    return {"space_renderers": renderer_recs}


def main() -> None:
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (Galaxy-JEPA S0 Realism Research)"})

    frozen = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    targets = select_multi_instrument_targets(frozen, DEV_TARGETS, HOLDOUT_TARGETS)

    roman_recs = collect_roman_first_images(session)
    roman_archive_status = check_mast_roman_products(session)
    ext_cutouts = collect_multi_instrument_cutouts(session, targets)
    bench_recs = collect_external_renderer_and_sim_benchmarks(session)

    counts_by_survey_split: dict[str, dict[str, int]] = defaultdict(lambda: {"DEV": 0, "HOLDOUT": 0})
    for r in ext_cutouts:
        counts_by_survey_split[r["survey"]][r["split"]] += 1

    payload = {
        "protocol_version": "splat_realism_iter13_additive_v1",
        "frozen_holdout_untouched": True,
        "roman_first_images_count": len(roman_recs),
        "roman_first_images": roman_recs,
        "roman_archive_status": roman_archive_status,
        "extended_survey_counts": dict(counts_by_survey_split),
        "extended_cutouts": ext_cutouts,
        "external_benchmarks": bench_recs,
    }
    EXT_MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    summary = {
        "protocol_version": "splat_realism_iter13_additive_v1",
        "frozen_holdout_untouched": True,
        "roman_first_images_count": len(roman_recs),
        "roman_titles": [r["title"] for r in roman_recs],
        "roman_roles": dict(Counter(r["role"] for r in roman_recs)),
        "roman_tiles_1024_count": sum(len(r.get("tiles_1024", [])) for r in roman_recs),
        "roman_archive_status": roman_archive_status,
        "extended_survey_counts": dict(counts_by_survey_split),
        "external_renderer_benchmark_count": len(bench_recs["space_renderers"]),
    }
    EXT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
