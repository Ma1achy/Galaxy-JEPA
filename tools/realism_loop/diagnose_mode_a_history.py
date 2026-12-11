#!/usr/bin/env python3
"""Diagnose Mode A sharpness & resolved-detail metrics across git history at S2-S5 (1920x1080).

Exports each target git commit into an isolated temporary directory ``/tmp/splat_hist_<sha>``
(symlinking ``web/node_modules`` so the live dev server and working tree stay untouched),
boots an ephemeral Vite server, renders the frozen S2-S5 1920x1080 Mode A poses on
``spiral`` (Grand-Design Sc, HST True-Colour + H-alpha Mode A native), and computes
``compute_mode_a_detail_metrics`` + ``summarize_checkpoint_detail_metrics``.

Can also evaluate the live working tree on ``http://127.0.0.1:5173/`` via ``--live-only``.
"""

from __future__ import annotations

from dataclasses import asdict
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.realism_loop.mode_a_detail_metrics import (
    ModeADetailMetrics,
    compute_mode_a_detail_metrics,
    summarize_checkpoint_detail_metrics,
)

CHECKPOINTS_PATH = REPO_ROOT / "configs" / "realism_checkpoints_s1_s6.json"
DEFAULT_COMMITS: tuple[tuple[str, str], ...] = (
    ("a87be1f", "pre_loop_s0_v3_spherical_sky"),
    ("4085c85", "iter3_mode_b_and_s0_v5_commit"),
    ("46ed008", "iter7_perf_timestamp_suite"),
    ("a0cd4ab", "iter10_uv_dust_tilesort_assoc"),
)

# Representative frozen 1920x1080 poses across S2, S3, S4, S5 (plus S1 for full S1-S5 Mode A fidelity)
DIAG_VIEWS_BY_CHECKPOINT: dict[str, tuple[str, ...]] = {
    "S2": ("s2_faceon_incl22", "s2_inclined_incl56", "s2_edgeon_incl88"),
    "S3": ("s3_spiral_arm_segment", "s3_bar_end_ansa"),
    "S4": ("s4_hii_starforming_complex", "s4_concave_dust_filament"),
    "S5": ("s5_towards_galactic_centre", "s5_inside_arm_nebula_pillars"),
}

LIVE_FIDELITY_VIEWS_BY_CHECKPOINT: dict[str, tuple[str, ...]] = {
    "S1": ("s1_distant_face18", "s1_distant_incl48", "s1_distant_edge86"),
    **DIAG_VIEWS_BY_CHECKPOINT,
}

PLAYWRIGHT_CAPTURE_MJS = r"""
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(process.argv[2]);
const { chromium } = require('@playwright/test');
const spec = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: [
    '--enable-unsafe-webgpu',
    '--use-angle=metal',
    '--ignore-gpu-blocklist',
    '--enable-gpu-rasterization',
  ],
});

try {
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    deviceScaleFactor: 1,
  });
  const page = await context.newPage();
  await page.goto(spec.url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__galaxyViewer && window.__galaxyRenderer), null, {
    timeout: 20000,
  });

  for (const job of spec.jobs) {
    const dataUrl = await page.evaluate(async (j) => {
      // Hide all UI overlays across every historical commit (works even before setGuiVisible existed)
      for (const el of document.querySelectorAll('body *')) {
        if (el.id !== 'viewport-root' && el.id !== 'galaxy-canvas' && !el.contains(document.getElementById('galaxy-canvas'))) {
          if (el instanceof HTMLElement) el.style.display = 'none';
        }
      }
      const v = window.__galaxyViewer;
      if (typeof v.setGuiVisible === 'function') v.setGuiVisible(false);
      v.setPreset('spiral');
      v.setSurveyPreset('hst_true_halpha');
      v.setObs({ distanceMpc: 100.0, redshiftZ: 0.023, viewSurveyMode: 'mode_a', presentMode: 1 });
      const ren = window.__galaxyRenderer;
      if (ren && typeof ren.waitForGpuIdle === 'function') {
        await ren.waitForGpuIdle();
      }
      v.setCameraMode(j.camera.mode === 'fly' ? 'fly' : 'orbit');
      // Render 9 settled GPU frames so worker octree streaming + 6-frame anti-pop fade + auto-exposure converge
      for (let k = 0; k < 9; k++) {
        v.setCamera(j.camera);
        if (ren && typeof ren.waitForGpuIdle === 'function') {
          await ren.waitForGpuIdle();
        }
        await new Promise((r) => requestAnimationFrame(r));
      }
      if (ren && typeof ren.waitForGpuIdle === 'function') {
        await ren.waitForGpuIdle();
      }
      // Capture `toDataURL` synchronously inside the 10th rAF task right after `tick()` submits to the WebGPU swapchain
      // (W3C WebGPU §11.3 guarantees zero black swapchain-expiry frames regardless of GPU frame duration!)
      v.setCamera(j.camera);
      return await new Promise((resolve) => {
        requestAnimationFrame(() => {
          const c = document.getElementById('galaxy-canvas');
          resolve(c.toDataURL('image/png'));
        });
      });
    }, job);

    fs.mkdirSync(path.dirname(job.pngOutPath), { recursive: true });
    const b64 = String(dataUrl).replace(/^data:image\/png;base64,/, '');
    fs.writeFileSync(job.pngOutPath, Buffer.from(b64, 'base64'));
  }
} finally {
  await browser.close();
}
"""


def _wait_for_port(host: str, port: int, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            if sock.connect_ex((host, port)) == 0:
                return
        time.sleep(0.2)
    raise TimeoutError(f"Vite server on {host}:{port} did not become ready within {timeout_s}s")


def load_s2_s5_jobs(out_dir: Path, *, include_s1: bool = False) -> list[dict[str, Any]]:
    ck_data = json.loads(CHECKPOINTS_PATH.read_text(encoding="utf-8"))
    view_map = LIVE_FIDELITY_VIEWS_BY_CHECKPOINT if include_s1 else DIAG_VIEWS_BY_CHECKPOINT
    jobs: list[dict[str, Any]] = []
    for ck_name, view_ids in view_map.items():
        views = {v["id"]: v["camera"] for v in ck_data["checkpoints"][ck_name]["views"]}
        for vid in view_ids:
            jobs.append(
                {
                    "checkpoint": ck_name,
                    "view_id": vid,
                    "camera": views[vid],
                    "pngOutPath": str(out_dir / f"{ck_name}_{vid}.png"),
                }
            )
    return jobs


def evaluate_url_s2_s5(url: str, out_dir: Path, *, include_s1: bool = False) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = load_s2_s5_jobs(out_dir, include_s1=include_s1)
    spec_path = out_dir / "capture_spec.json"
    mjs_path = out_dir / "capture_runner.mjs"
    spec_path.write_text(json.dumps({"url": url, "jobs": jobs}, indent=2), encoding="utf-8")
    mjs_path.write_text(PLAYWRIGHT_CAPTURE_MJS, encoding="utf-8")

    pkg_json = str(REPO_ROOT / "web" / "package.json")
    subprocess.run(
        ["node", str(mjs_path), pkg_json, str(spec_path)],
        check=True,
        cwd=str(REPO_ROOT),
    )

    view_map = LIVE_FIDELITY_VIEWS_BY_CHECKPOINT if include_s1 else DIAG_VIEWS_BY_CHECKPOINT
    by_ck_poses: dict[str, dict[str, ModeADetailMetrics]] = {k: {} for k in view_map}
    raw_by_view: dict[str, Any] = {}
    for j in jobs:
        m = compute_mode_a_detail_metrics(j["pngOutPath"])
        by_ck_poses[j["checkpoint"]][j["view_id"]] = m
        raw_by_view[j["view_id"]] = asdict(m)

    summary_by_ck = {
        ck: summarize_checkpoint_detail_metrics(poses)
        for ck, poses in by_ck_poses.items()
    }
    return {
        "checkpoints": summary_by_ck,
        "views": raw_by_view,
    }


def evaluate_git_commit(sha: str, label: str, port: int, base_tmp: Path) -> dict[str, Any]:
    export_dir = base_tmp / f"tree_{sha}"
    renders_dir = base_tmp / f"renders_{sha}_{label}"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    # Export tracked files at `sha` via git archive
    arch = subprocess.Popen(
        ["git", "-C", str(REPO_ROOT), "archive", sha],
        stdout=subprocess.PIPE,
    )
    subprocess.run(["tar", "-x", "-C", str(export_dir)], stdin=arch.stdout, check=True)
    arch.wait()

    # Symlink node_modules into exported web/
    os.symlink(str(REPO_ROOT / "web" / "node_modules"), str(export_dir / "web" / "node_modules"))

    vite_bin = export_dir / "web" / "node_modules" / ".bin" / "vite"
    srv = subprocess.Popen(
        [str(vite_bin), "--host", "127.0.0.1", "--port", str(port), "--strictPort"],
        cwd=str(export_dir / "web"),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_port("127.0.0.1", port, timeout_s=20.0)
        res = evaluate_url_s2_s5(f"http://127.0.0.1:{port}/", renders_dir)
        res["sha"] = sha
        res["label"] = label
        return res
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            srv.kill()
        shutil.rmtree(export_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-only", action="store_true")
    ap.add_argument("--live-url", type=str, default="http://127.0.0.1:5173/")
    ap.add_argument(
        "--out",
        type=str,
        default=str(REPO_ROOT / "datasets" / "splat_realism_bench" / "mode_a_history_diagnosis.json"),
    )
    args = ap.parse_args()

    base_tmp = Path("/tmp/splat_mode_a_bisect")
    base_tmp.mkdir(parents=True, exist_ok=True)

    if args.live_only:
        live_res = evaluate_url_s2_s5(args.live_url, base_tmp / "renders_live", include_s1=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(live_res, indent=2), encoding="utf-8")
        print(json.dumps(live_res["checkpoints"], indent=2))
        return

    history_results: list[dict[str, Any]] = []
    for idx, (sha, label) in enumerate(DEFAULT_COMMITS):
        port = 5185 + idx
        print(f"[mode-a-diag] Evaluating {sha} ({label}) at 1920x1080 S2-S5...", flush=True)
        res = evaluate_git_commit(sha, label, port=port, base_tmp=base_tmp)
        history_results.append(res)
        print(f"[mode-a-diag] {sha} ({label}): {json.dumps(res['checkpoints'])}", flush=True)

    report = {
        "resolution": "1920x1080",
        "preset": "spiral (HST True-Colour + H-alpha, Mode A native)",
        "commits": history_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[mode-a-diag] Saved full report to {args.out}", flush=True)


if __name__ == "__main__":
    main()
