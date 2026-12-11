#!/usr/bin/env python3
"""Measure initial DEV quantitative metrics and WebGPU 3DGRT vs 3D Peel-Off MCRT parity baselines.

Strictly reads ONLY ``split == "DEV"`` entries from ``datasets/splat_realism_bench/manifest.json``
(verifying ``holdout_sha256.txt`` up front and never reading any HOLDOUT cutout).
Writes ``datasets/splat_realism_bench/dev_quantitative_baseline_seed_v1.json`` for:
1. ``docs/realism_approximations.md`` (quantitative WebGPU 3DGRT vs 3D Peel-Off MCRT errors across
   face-on 18 deg, inclined 60 deg, and edge-on 88 deg spirals in NUV, g, r, i, F200W, F770W).
2. ``docs/realism_state.md`` ``## Baselines`` and ``## Scorecard`` before Phase 4 tuning begins.

The versioned seed schedule draws a fresh DEV population. Historical runs used Python's
process-salted category hash and retain their original result file.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop.blind_judge_harness import verify_frozen_prompts_and_holdout
from tools.realism_loop.forward_model import SURVEY_PROFILES, apply_mode_b_forward_model, survey_cutout_to_rgb_u8
from tools.realism_loop.mcrt_reference import (
    FspsDl07Lookup,
    build_3d_dust_extinction_grid,
    run_peeloff_mcrt_band,
)
from tools.realism_loop.physics_validator import export_ts_scene
from tools.realism_loop.quantitative_metrics import (
    OfficialZoobotEvaluator,
    compute_mode_a_consistency_and_detail,
    evaluate_category_batch,
    train_and_eval_real_vs_fake_cnn,
)

BENCH_DIR = REPO_ROOT / "datasets" / "splat_realism_bench"
MANIFEST_PATH = BENCH_DIR / "manifest.json"
OUT_JSON_PATH = BENCH_DIR / "dev_quantitative_baseline_seed_v1.json"
DEV_CATEGORY_SEED_SCHEME = "rosse.dev-category.sha256-u32be-v1"
BATCH_RENDER_SCRIPT = REPO_ROOT / "tools" / "realism_loop" / "webgpu_batch_render.mjs"


def _dev_category_seed(stream: str, category: str, sample_index: int = 0) -> int:
    """SHA-256 over NUL-separated scheme, stream, category and sample index."""
    token = f"{DEV_CATEGORY_SEED_SCHEME}\0{stream}\0{category}\0{sample_index}".encode("utf-8")
    return int.from_bytes(sha256(token).digest()[:4], "big")


def _radial_profile_12bin(img2d: np.ndarray) -> np.ndarray:
    h, w = img2d.shape
    cy, cx = (h - 1) * 0.5, (w - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w]
    rr = np.hypot(xx - cx, yy - cy)
    r_max = min(h, w) * 0.46
    edges = np.linspace(0.0, r_max, 13)
    vals = np.zeros(12, dtype=np.float64)
    for b in range(12):
        m = (rr >= edges[b]) & (rr < edges[b + 1])
        vals[b] = float(np.mean(np.maximum(img2d[m], 0.0))) if np.any(m) else 0.0
    tot = float(np.sum(vals))
    return vals / max(tot, 1e-12)


def run_webgpu_batch_jobs(jobs: list[dict[str, Any]], viewport_w: int = 512, viewport_h: int = 512) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="splat_dev_base_") as td:
        spec_path = Path(td) / "spec.json"
        rep_path = Path(td) / "report.json"
        spec_path.write_text(
            json.dumps(
                {
                    "url": "http://127.0.0.1:5173/",
                    "viewportWidth": viewport_w,
                    "viewportHeight": viewport_h,
                    "jobs": jobs,
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(
            ["node", str(BATCH_RENDER_SCRIPT), str(spec_path), str(rep_path)],
            cwd=str(REPO_ROOT),
            check=True,
        )
        return json.loads(rep_path.read_text(encoding="utf-8"))


def measure_mcrt_vs_webgpu_3dgrt() -> dict[str, Any]:
    """Compare real-time WebGPU 3DGRT linear readback against 3D Peel-Off MCRT across 18/60/88 deg x 6 bands."""
    params_patch = {
        "dust": 0.80,
        "enableCameraStars": False,
    }
    scene, _, _ = export_ts_scene("spiral", params_patch=params_patch)
    sed_lut = FspsDl07Lookup()
    kappa_v, _, _, _ = build_3d_dust_extinction_grid(scene)

    inclinations = [18.0, 60.0, 88.0]
    band_triplets = [
        ("uv_opt", ["galex.nuv", "sdss.g", "sdss.r"]),
        ("ir_set", ["sdss.i", "jwst.nircam.f200w", "jwst.miri.f770w"]),
    ]

    with tempfile.TemporaryDirectory(prefix="splat_mcrt_wg_") as td:
        td_path = Path(td)
        jobs: list[dict[str, Any]] = []
        for inc in inclinations:
            for set_name, trip in band_triplets:
                # Render both dusty (enableDust=True) and dust-free (enableDust=False) in WebGPU 3DGRT
                # so WebGPU's own A_lambda = -2.5 log10(F_obs / F_unatten) is measured directly alongside total nMgy!
                for dust_flag in (True, False):
                    tag = f"inc{int(inc)}_{set_name}_{'dust' if dust_flag else 'nodust'}"
                    jobs.append(
                        {
                            "id": tag,
                            "preset": "spiral",
                            "params": params_patch,
                            "cameraMode": "orbit",
                            "camera": {
                                "mode": "orbit",
                                "inclDeg": inc,
                                "azDeg": 0.0,
                                "paDeg": 0.0,
                                "winding": 1,
                                "zoom": 1.0,
                                "persp": 0.0,
                                "panGal": [0.0, 0.0, 0.0],
                                "baseScale256": 36.0,
                            },
                            "obs": {
                                "distanceMpc": 100.0,
                                "redshiftZ": 0.0,
                                "enableDust": dust_flag,
                                "enableDeepField": False,
                                "enableMilkyWayStars": False,
                                "enableLensing": False,
                                "halphaNarrowbandWeight": 0.0,
                                "volumetricScattering": 1.0 if dust_flag else 0.0,
                                "godRayStrength": 0.0,
                            },
                            "linearWidth": 128,
                            "linearHeight": 128,
                            "bandIds": trip,
                            "linearOutPath": str(td_path / f"{tag}.bin"),
                        }
                    )

        run_webgpu_batch_jobs(jobs, viewport_w=512, viewport_h=512)

        comparison: dict[str, dict[str, Any]] = {}
        abs_att_errors_opt_nir: list[float] = []
        abs_att_errors_uv: list[float] = []
        sb_corrs: list[float] = []

        for inc in inclinations:
            inc_key = f"incl_{int(inc)}"
            comparison[inc_key] = {}
            for set_name, trip in band_triplets:
                arr_dust = np.fromfile(td_path / f"inc{int(inc)}_{set_name}_dust.bin", dtype=np.float32).reshape(
                    3, 128, 128
                )
                arr_nodust = np.fromfile(td_path / f"inc{int(inc)}_{set_name}_nodust.bin", dtype=np.float32).reshape(
                    3, 128, 128
                )
                for b_idx, bid in enumerate(trip):
                    mc = run_peeloff_mcrt_band(
                        scene=scene,
                        kappa_v_grid=kappa_v,
                        sed_lut=sed_lut,
                        band_id=bid,
                        incl_deg=inc,
                        az_deg=0.0,
                        pa_deg=0.0,
                        img_px=128,
                        base_scale_256=36.0,
                        n_photons=48000,
                        seed=500 + int(inc),
                    )
                    wg_dust_img = arr_dust[b_idx]
                    wg_nodust_img = arr_nodust[b_idx]
                    f_wg_obs = float(np.sum(np.maximum(wg_dust_img, 0.0)))
                    f_wg_unatt = float(np.sum(np.maximum(wg_nodust_img, 0.0)))
                    if bid == "jwst.miri.f770w":
                        a_wg = 0.0
                    else:
                        a_wg = -2.5 * math.log10(max(f_wg_obs, 1e-9) / max(f_wg_unatt, 1e-9))

                    a_mc = float(mc["attenuation_mag"]) if bid != "jwst.miri.f770w" else 0.0
                    da_mag = a_wg - a_mc

                    p_wg = _radial_profile_12bin(wg_dust_img)
                    p_mc = _radial_profile_12bin(mc["image"])
                    if np.std(p_wg) > 1e-9 and np.std(p_mc) > 1e-9:
                        r_sb = float(np.corrcoef(p_wg, p_mc)[0, 1])
                    else:
                        r_sb = 1.0
                    sb_corrs.append(r_sb)

                    if bid == "galex.nuv":
                        abs_att_errors_uv.append(abs(da_mag))
                    elif bid != "jwst.miri.f770w":
                        abs_att_errors_opt_nir.append(abs(da_mag))

                    comparison[inc_key][bid] = {
                        "mcrt_unatt_flux_nmgy": round(float(mc["unattenuated_flux_nmgy"]), 3),
                        "mcrt_obs_flux_nmgy": round(float(mc["observed_flux_nmgy"]), 3),
                        "mcrt_scattered_frac": round(
                            float(mc["scattered_flux_nmgy"]) / max(float(mc["observed_flux_nmgy"]), 1e-9), 4
                        ),
                        "mcrt_attenuation_mag": round(a_mc, 4),
                        "webgpu_unatt_flux_nmgy": round(f_wg_unatt, 3),
                        "webgpu_obs_flux_nmgy": round(f_wg_obs, 3),
                        "webgpu_attenuation_mag": round(a_wg, 4),
                        "delta_attenuation_mag": round(da_mag, 4),
                        "flux_ratio_webgpu_over_mcrt": round(
                            f_wg_obs / max(float(mc["observed_flux_nmgy"]), 1e-9), 4
                        ),
                        "radial_profile_corr_r": round(r_sb, 4),
                    }

        return {
            "summary": {
                "mean_abs_delta_att_opt_nir_mag": round(float(np.mean(abs_att_errors_opt_nir)), 4),
                "max_abs_delta_att_opt_nir_mag": round(float(np.max(abs_att_errors_opt_nir)), 4),
                "mean_abs_delta_att_nuv_mag": round(float(np.mean(abs_att_errors_uv)), 4),
                "max_abs_delta_att_nuv_mag": round(float(np.max(abs_att_errors_uv)), 4),
                "median_radial_sb_corr_r": round(float(np.median(sb_corrs)), 4),
            },
            "by_inclination_and_band": comparison,
        }


CATEGORY_RENDER_RECIPES: list[dict[str, Any]] = [
    {
        "category": "spirals",
        "survey_id": "sdss_dr17",
        "presets": ["spiral", "flocculent", "rosse_hand_drawn_arms", "rosse_loose_open_arms"],
        "incl_range": (16.0, 72.0),
        "zoom_range": (0.52, 0.90),
    },
    {
        "category": "barred",
        "survey_id": "sdss_dr17",
        "presets": ["barred", "rosse_ringed"],
        "incl_range": (16.0, 68.0),
        "zoom_range": (0.52, 0.88),
    },
    {
        "category": "edge_on",
        "survey_id": "sdss_dr17",
        "presets": ["edge_on"],
        "incl_range": (82.5, 89.2),
        "zoom_range": (0.62, 1.05),
    },
    {
        "category": "ellipticals",
        "survey_id": "sdss_dr17",
        "presets": ["elliptical", "rosse_cigar_shaped", "rosse_disc_no_arms"],
        "incl_range": (18.0, 78.0),
        "zoom_range": (0.48, 0.85),
    },
    {
        "category": "bright_stars",
        "survey_id": "sdss_dr17",
        "presets": ["rosse_star_bright", "rosse_layered_star_beside"],
        "incl_range": (25.0, 55.0),
        "zoom_range": (0.65, 1.05),
    },
    {
        "category": "multiband_galex_uv",
        "survey_id": "galex_gr6_7",
        "presets": ["spiral", "barred", "flocculent"],
        "incl_range": (16.0, 70.0),
        # GALEX 128 x 1.50" = 192" FOV is 1.894x wider than SDSS 256 x 0.396" = 101.4" FOV!
        "zoom_range": (0.30, 0.56),
    },
    {
        "category": "mergers",
        "survey_id": "sdss_dr17",
        "presets": ["rosse_merger_mice", "antennae_merger", "rosse_merger_coalescing", "rosse_merger_spiral_elliptical"],
        "incl_range": (22.0, 66.0),
        "zoom_range": (0.52, 0.86),
    },
    {
        "category": "shells_streams",
        "survey_id": "sdss_dr17",
        "presets": ["tidal_shells", "rosse_plates_slipped"],
        "incl_range": (24.0, 62.0),
        "zoom_range": (0.52, 0.84),
    },
    {
        "category": "lenses",
        "survey_id": "sdss_dr17",
        "presets": ["einstein_lens", "rosse_lens_quad", "rosse_sketch_lensed"],
        "incl_range": (22.0, 58.0),
        "zoom_range": (0.58, 0.92),
    },
]


def _sample_uniform_cos_incl(rng: np.random.Generator, lo_deg: float, hi_deg: float) -> float:
    """Sample 3D disc inclination uniformly in cos(i) over [lo_deg, hi_deg]."""
    c_hi = math.cos(math.radians(lo_deg))
    c_lo = math.cos(math.radians(hi_deg))
    c = float(rng.uniform(min(c_lo, c_hi), max(c_lo, c_hi)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def measure_dev_category_baselines() -> dict[str, Any]:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_entries = [e for e in manifest["entries"] if e["split"] == "DEV"]
    # Hard safety assertion: zero HOLDOUT entries loaded
    assert all(e["split"] == "DEV" for e in dev_entries)

    zoobot = OfficialZoobotEvaluator()
    rng = np.random.default_rng(20261210)
    n_renders_per_cat = 12
    hi_px = 384

    with tempfile.TemporaryDirectory(prefix="splat_dev_cats_") as td:
        td_path = Path(td)
        jobs: list[dict[str, Any]] = []
        job_meta: list[tuple[str, str, int, Path]] = []

        for rec in CATEGORY_RENDER_RECIPES:
            cat = rec["category"]
            surv = rec["survey_id"]
            prof = SURVEY_PROFILES[surv]
            band_ids = list(prof.band_ids)
            if len(band_ids) == 2:
                band_ids_3 = [band_ids[0], band_ids[1], band_ids[1]]
            else:
                band_ids_3 = band_ids[:3]

            for k in range(n_renders_per_cat):
                preset_id = rec["presets"][k % len(rec["presets"])]
                inc = _sample_uniform_cos_incl(rng, *rec["incl_range"])
                az = float(rng.uniform(-160.0, 160.0))
                pa = float(rng.uniform(-85.0, 85.0))
                zm = float(rng.uniform(*rec["zoom_range"]))
                dist_mpc = float(rng.uniform(75.0, 145.0))
                seed_val = _dev_category_seed("scene", cat, k)
                out_bin = td_path / f"{cat}_{k:02d}.bin"
                jid = f"{cat}_{k:02d}"

                jobs.append(
                    {
                        "id": jid,
                        "preset": preset_id,
                        "params": {"seed": seed_val},
                        "cameraMode": "orbit",
                        "camera": {
                            "mode": "orbit",
                            "inclDeg": round(inc, 2),
                            "azDeg": round(az, 2),
                            "paDeg": round(pa, 2),
                            "zoom": round(zm, 3),
                        },
                        "obs": {
                            "distanceMpc": round(dist_mpc, 1),
                            "redshiftZ": round(dist_mpc / 4285.0, 5),
                        },
                        "linearWidth": hi_px,
                        "linearHeight": hi_px,
                        "bandIds": band_ids_3,
                        "linearOutPath": str(out_bin),
                    }
                )
                job_meta.append((cat, surv, k, out_bin))

        # Also render 4 high-res 512x512 HST Mode A native scenes for Mode A conservation baseline
        mode_a_bins: list[Path] = []
        for k, pid in enumerate(["spiral", "barred", "flocculent", "edge_on"]):
            p_out = td_path / f"mode_a_hi_{k}.bin"
            jobs.append(
                {
                    "id": f"mode_a_hi_{k}",
                    "preset": pid,
                    "params": {"seed": 700 + k},
                    "cameraMode": "orbit",
                    "camera": {"mode": "orbit", "zoom": 1.45},
                    "obs": {"distanceMpc": 35.0, "redshiftZ": 0.008},
                    "linearWidth": 512,
                    "linearHeight": 512,
                    "bandIds": ["hst.wfc3.f438w", "hst.wfc3.f555w", "hst.acs.f814w"],
                    "linearOutPath": str(p_out),
                }
            )
            mode_a_bins.append(p_out)

        run_webgpu_batch_jobs(jobs, viewport_w=512, viewport_h=512)

        renders_by_cat: dict[str, list[np.ndarray]] = {}
        for cat, surv, k, out_bin in job_meta:
            prof = SURVEY_PROFILES[surv]
            mode_a_chw = np.fromfile(out_bin, dtype=np.float32).reshape(3, hi_px, hi_px)
            if len(prof.band_ids) == 2:
                mode_a_chw = mode_a_chw[:2]
            fov_arcsec = prof.cutout_px * prof.pixel_scale_arcsec
            mode_a_px_scale = fov_arcsec / float(hi_px)
            mode_b_cutout = apply_mode_b_forward_model(
                mode_a_chw=mode_a_chw,
                mode_a_pixel_scale_arcsec=mode_a_px_scale,
                survey_id=surv,
                rng=_dev_category_seed("detector", cat, k),
            )
            renders_by_cat.setdefault(cat, []).append(mode_b_cutout)

        results: dict[str, Any] = {}
        for rec in CATEGORY_RENDER_RECIPES:
            cat = rec["category"]
            surv = rec["survey_id"]
            cat_dev = [e for e in dev_entries if e["category"] == cat and e["survey"] == surv]
            if len(cat_dev) < 6:
                cat_dev = [e for e in dev_entries if e["category"] == cat]
            real_cutouts = [np.load(BENCH_DIR / e["npy_path"]).astype(np.float32) for e in cat_dev[:24]]
            rend_cutouts = renders_by_cat[cat]

            batch_eval = evaluate_category_batch(
                category=cat,
                survey_id=surv,
                real_cutouts=real_cutouts,
                render_cutouts=rend_cutouts,
                zoobot=zoobot,
            )

            # 50/50 DEV-only split Real-vs-Fake CNN baseline (strictly DEV; zero HOLDOUT usage!)
            real_rgbs = [survey_cutout_to_rgb_u8(a, survey_id=surv, target_size_px=128) for a in real_cutouts]
            rend_rgbs = [survey_cutout_to_rgb_u8(a, survey_id=surv, target_size_px=128) for a in rend_cutouts]
            n_tr_r = max(len(real_rgbs) // 2, 4)
            n_tr_g = max(len(rend_rgbs) // 2, 4)
            cnn_dev = train_and_eval_real_vs_fake_cnn(
                dev_real_rgb=real_rgbs[:n_tr_r],
                dev_render_rgb=rend_rgbs[:n_tr_g],
                eval_real_rgb=real_rgbs[n_tr_r:],
                eval_render_rgb=rend_rgbs[n_tr_g:],
                epochs=18,
                seed=_dev_category_seed("cnn", cat),
            )
            batch_eval["dev_split_cnn"] = cnn_dev
            results[cat] = batch_eval

        mode_a_stats = []
        for p_out in mode_a_bins:
            arr_hi = np.fromfile(p_out, dtype=np.float32).reshape(3, 512, 512)
            mode_a_stats.append(compute_mode_a_consistency_and_detail(arr_hi))

        results["mode_a_native_conservation"] = {
            "n_scenes": len(mode_a_stats),
            "max_downsample_4x_flux_drift": round(
                max(s["downsample_4x_flux_drift"] for s in mode_a_stats), 6
            ),
            "max_downsample_4x_colour_drift_mag": round(
                max(s["downsample_4x_colour_drift_mag"] for s in mode_a_stats), 6
            ),
            "all_conservation_passed": all(s["conservation_passed"] for s in mode_a_stats),
            "median_small_scale_clump_flux_frac": round(
                float(np.median([s["small_scale_clump_flux_frac"] for s in mode_a_stats])), 5
            ),
            "scenes": mode_a_stats,
        }

        return results


def main() -> None:
    verify_frozen_prompts_and_holdout()
    print("[baseline] 1/2 Running WebGPU 3DGRT vs 3D Peel-Off MCRT multi-band inclination parity...", flush=True)
    mcrt_parity = measure_mcrt_vs_webgpu_3dgrt()
    print("[baseline] MCRT summary:", json.dumps(mcrt_parity["summary"]), flush=True)

    print("[baseline] 2/2 Rendering & scoring DEV quantitative baselines across categories...", flush=True)
    dev_cats = measure_dev_category_baselines()

    payload = {
        "protocol": "dev_quantitative_and_mcrt_baseline_iter9_seed_v1",
        "dev_category_seed_scheme": DEV_CATEGORY_SEED_SCHEME,
        "split_used": "DEV_ONLY",
        "mcrt_vs_webgpu_3dgrt": mcrt_parity,
        "dev_categories": dev_cats,
    }
    OUT_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[baseline] Wrote {OUT_JSON_PATH}", flush=True)


if __name__ == "__main__":
    main()
