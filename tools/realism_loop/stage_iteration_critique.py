#!/usr/bin/env python3
"""Stage DEV-only renders, labelled visual-critic panels, and blind DEV feedback-judge batches."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools.realism_loop.blind_judge_harness import (
    BlindImageInput,
    build_feedback_judge_workflow_script,
    prepare_feedback_judge_batch,
    verify_frozen_prompts_and_holdout,
)
from tools.realism_loop.forward_model import (
    SURVEY_PROFILES,
    apply_mode_b_forward_model,
    survey_cutout_to_clean_png_bytes,
)
from tools.realism_loop.run_dev_baseline import BENCH_DIR, MANIFEST_PATH, run_webgpu_batch_jobs


def stage_iter_batch(iter_num: int, categories: list[tuple[str, str, list[str]]]) -> dict[str, Any]:
    verify_frozen_prompts_and_holdout()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    dev_entries = [e for e in manifest["entries"] if e["split"] == "DEV"]
    assert all(e["split"] == "DEV" for e in dev_entries)

    crit_dir = Path(f"/tmp/splat_critique_iter{iter_num}")
    crit_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(10000 + iter_num)
    hi_px = 384
    jobs: list[dict[str, Any]] = []
    job_records: list[dict[str, Any]] = []

    for cat, surv, presets in categories:
        prof = SURVEY_PROFILES[surv]
        band_ids = list(prof.band_ids)
        band_ids_3 = [band_ids[0], band_ids[1], band_ids[1]] if len(band_ids) == 2 else band_ids[:3]

        for k in range(4):
            pid = presets[k % len(presets)]
            if cat == "edge_on":
                inc = float(rng.uniform(82.5, 89.0))
            else:
                c_hi = float(np.cos(np.radians(16.0)))
                c_lo = float(np.cos(np.radians(72.0)))
                inc = float(np.degrees(np.arccos(rng.uniform(c_lo, c_hi))))
            az = float(rng.uniform(-140.0, 140.0))
            pa = float(rng.uniform(-75.0, 75.0))
            fov_arcsec_ref = prof.cutout_px * prof.pixel_scale_arcsec
            fov_scale = 101.376 / max(fov_arcsec_ref, 12.0)
            zm = float(rng.uniform(0.54, 0.90) * min(max(fov_scale, 0.45), 1.45))
            dist_mpc = float(rng.uniform(80.0, 135.0))
            bin_path = crit_dir / f"raw_{cat}_{k:02d}.bin"
            png_mode_a = crit_dir / f"render_modeA_{cat}_{k:02d}.png"
            survey_preset_ui = "galex_uv" if surv == "galex_gr6_7" else "sdss_opt"
            jobs.append(
                {
                    "id": f"{cat}_{k:02d}",
                    "preset": pid,
                    "surveyPreset": survey_preset_ui,
                    "params": {"seed": int(4000 + iter_num * 37 + k * 19)},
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
                    "linearOutPath": str(bin_path),
                    "pngOutPath": str(png_mode_a) if k < 2 else None,
                }
            )
            job_records.append(
                {
                    "category": cat,
                    "survey_id": surv,
                    "k": k,
                    "preset": pid,
                    "bin_path": bin_path,
                    "mode_a_png": png_mode_a if k < 2 else None,
                }
            )

    run_webgpu_batch_jobs(jobs, viewport_w=768, viewport_h=768)

    visual_critic_manifest: dict[str, Any] = {"iter": iter_num, "categories": {}}
    fb_reals: list[BlindImageInput] = []
    fb_renders: list[BlindImageInput] = []

    for cat, surv, _ in categories:
        prof = SURVEY_PROFILES[surv]
        cat_dev = [e for e in dev_entries if e["category"] == cat and e["survey"] == surv][:4]
        real_png_paths: list[str] = []
        for idx, e in enumerate(cat_dev):
            arr_real = np.load(BENCH_DIR / e["npy_path"]).astype(np.float32)
            p_real = crit_dir / f"real_DEV_{cat}_{surv}_{idx:02d}.png"
            p_real.write_bytes(survey_cutout_to_clean_png_bytes(arr_real, survey_id=surv, target_size_px=256))
            real_png_paths.append(str(p_real))
            fb_reals.append(
                BlindImageInput(
                    item_id=e["uid"],
                    is_real=True,
                    split="DEV",
                    category=cat,
                    survey_id=surv,
                    mode="mode_b",
                    chw_f32=arr_real,
                )
            )

        render_mode_b_paths: list[str] = []
        render_mode_a_paths: list[str] = []
        for rec in [r for r in job_records if r["category"] == cat]:
            mode_a_chw = np.fromfile(rec["bin_path"], dtype=np.float32).reshape(3, hi_px, hi_px)
            if len(prof.band_ids) == 2:
                mode_a_chw = mode_a_chw[:2]
            fov_arcsec = prof.cutout_px * prof.pixel_scale_arcsec
            mode_b_chw = apply_mode_b_forward_model(
                mode_a_chw=mode_a_chw,
                mode_a_pixel_scale_arcsec=fov_arcsec / float(hi_px),
                survey_id=surv,
                rng=70000 + iter_num * 101 + rec["k"],
            )
            p_mb = crit_dir / f"render_modeB_{cat}_{surv}_{rec['k']:02d}.png"
            p_mb.write_bytes(survey_cutout_to_clean_png_bytes(mode_b_chw, survey_id=surv, target_size_px=256))
            render_mode_b_paths.append(str(p_mb))
            if rec["mode_a_png"] is not None and rec["mode_a_png"].exists():
                render_mode_a_paths.append(str(rec["mode_a_png"]))

            fb_renders.append(
                BlindImageInput(
                    item_id=f"iter{iter_num}_{cat}_{rec['k']:02d}",
                    is_real=False,
                    split="DEV",
                    category=cat,
                    survey_id=surv,
                    mode="mode_b",
                    chw_f32=mode_b_chw,
                )
            )

        visual_critic_manifest["categories"][cat] = {
            "survey_id": surv,
            "real_dev_pngs": real_png_paths,
            "render_mode_b_pngs": render_mode_b_paths,
            "render_mode_a_pngs": render_mode_a_paths,
        }

    # Also export 2 high-res DEV HST real references for Mode A visual check
    hst_dev = [e for e in dev_entries if e["category"] == "mode_a_hst_jwst"][:2]
    hst_pngs: list[str] = []
    for idx, e in enumerate(hst_dev):
        arr_hst = np.load(BENCH_DIR / e["npy_path"]).astype(np.float32)
        p_hst = crit_dir / f"real_DEV_modeA_hst_{idx:02d}.png"
        p_hst.write_bytes(survey_cutout_to_clean_png_bytes(arr_hst, survey_id=e["survey"], target_size_px=512))
        hst_pngs.append(str(p_hst))
    visual_critic_manifest["real_dev_mode_a_hst_pngs"] = hst_pngs

    fb_batch = prepare_feedback_judge_batch(
        real_dev_items=fb_reals,
        render_items=fb_renders,
        target_size_px=256,
        rng_seed=9000 + iter_num,
    )
    wf_script = build_feedback_judge_workflow_script(fb_batch["public_images"])
    wf_path = crit_dir / "feedback_judge_wf.py"
    wf_path.write_text(wf_script, encoding="utf-8")

    out_summary = {
        "crit_dir": str(crit_dir),
        "visual_critic": visual_critic_manifest,
        "feedback_judge": {
            "run_id": fb_batch["run_id"],
            "key_path": fb_batch["key_path"],
            "public_images": fb_batch["public_images"],
            "workflow_script_path": str(wf_path),
        },
    }
    (crit_dir / "staged_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", type=int, required=True)
    ap.add_argument(
        "--spec-json",
        type=str,
        default=json.dumps(
            [
                ["multiband_galex_uv", "galex_gr6_7", ["spiral", "barred", "flocculent"]],
                ["spirals", "sdss_dr17", ["spiral", "flocculent", "rosse_hand_drawn_arms"]],
            ]
        ),
    )
    args = ap.parse_args()
    cats = [(c[0], c[1], list(c[2])) for c in json.loads(args.spec_json)]
    res = stage_iter_batch(args.iter, cats)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
