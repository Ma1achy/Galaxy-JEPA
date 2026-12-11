#!/usr/bin/env node
/**
 * Fast headless Apple Silicon WebGPU batch renderer for the unattended realism loop.
 *
 * Reads a JSON batch specification file:
 *   {
 *     "url": "http://127.0.0.1:5173/",
 *     "stateMode": "independent",
 *     "jobs": [
 *       {
 *         "id": "spiral_01",
 *         "preset": "Grand-Design Sc (M51 / NGC 628)",
 *         "params": { ... },
 *         "sceneConditioning": { "version": 1, "intrinsic": { "arms": 4 } },
 *         "camera": { ... },
 *         "obs": { ... },
 *         "linearOutPath": "/abs/path/to/mode_a_linear.bin",
 *         "linearWidth": 512,
 *         "linearHeight": 512,
 *         "linearStage": "raster",
 *         "geometryPolicy": "literal",
 *         "bandIds": ["sdss.g", "sdss.r", "sdss.i"],
 *         "pngOutPath": "/abs/path/to/mode_a_display.png",
 *         "echoState": false,
 *         "settleFrames": 3
 *       }
 *     ]
 *   }
 * Writes raw little-endian float32 `(3, H, W)` files + optional Mode A viewport PNGs and outputs
 * per-job telemetry JSON with the selected state mode. `echoState` adds the resolved
 * params/camera/obs and the GPU adapter info to that job's result. Jobs start from independent
 * viewer sessions by default. Use "sequential" for authored jobs that apply patches
 * to the same viewer across multiple steps.
 */

import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { startBenchmarkApp } from './current_benchmark_app.mjs';

const require = createRequire(new URL('../../web/package.json', import.meta.url));
const { chromium } = require('@playwright/test');

async function openRenderPage(browser, contextOptions, url, gpuWarnings) {
  const context = await browser.newContext(contextOptions);
  try {
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'warning' || msg.type() === 'error') {
        gpuWarnings.push(`[${msg.type()}] ${msg.text()}`);
      }
    });
    page.on('pageerror', (err) => gpuWarnings.push(`[pageerror] ${String(err)}`));
    await page.goto(url, { waitUntil: 'networkidle' });
    await page.waitForFunction(() => Boolean(window.__galaxyViewer && window.__galaxyRenderer), null, {
      timeout: 15000,
    });
    return { context, page };
  } catch (error) {
    await context.close();
    throw error;
  }
}

async function main() {
  const specPath = process.argv[2];
  const outReportPath = process.argv[3];
  if (!specPath) {
    console.error('Usage: node webgpu_batch_render.mjs <batch_spec.json> [report_out.json]');
    process.exit(2);
  }
  const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
  const stateMode = spec.stateMode === undefined ? 'independent' : spec.stateMode;
  if (stateMode !== 'independent' && stateMode !== 'sequential') {
    throw new RangeError('stateMode must be "independent" or "sequential"');
  }
  const jobs = spec.jobs ?? [];
  const contextOptions = {
    viewport: { width: spec.viewportWidth ?? 1280, height: spec.viewportHeight ?? 720 },
    deviceScaleFactor: 1,
  };

  const app = await startBenchmarkApp(fileURLToPath(new URL('../..', import.meta.url)), spec.url);
  console.error(`Renderer source: ${JSON.stringify(app.source)}`);
  let browser;
  try {
    browser = await chromium.launch({
      channel: 'chrome',
      headless: true,
      args: [
        '--enable-unsafe-webgpu',
        '--use-angle=metal',
        '--ignore-gpu-blocklist',
        '--enable-gpu-rasterization',
      ],
    });
    const gpuWarnings = [];
    const shared = stateMode === 'sequential' && jobs.length
      ? await openRenderPage(browser, contextOptions, app.url, gpuWarnings)
      : null;
    const results = [];
    for (const job of jobs) {
      const { context, page } = shared ?? await openRenderPage(browser, contextOptions, app.url, gpuWarnings);
      try {
        const t0 = Date.now();
        const meta = await page.evaluate(async (j) => {
          const v = window.__galaxyViewer;
          v.setGuiVisible(false);
          if (j.preset) v.setPreset(j.preset);
          if (j.surveyPreset) v.setSurveyPreset(j.surveyPreset);
          if (j.params) v.setParams(j.params);
          if (j.sceneConditioning !== undefined) v.applySceneConditioning(j.sceneConditioning);
          if (j.obs) v.setObs(j.obs);
          if (j.cameraMode) v.setCameraMode(j.cameraMode);
          if (j.camera) v.setCamera(j.camera);

          // Allow 3 RAF ticks (or settleFrames) for hierarchy spawns & render completion
          for (let k = 0; k < (j.settleFrames ?? 3); k++) {
            await new Promise((r) => requestAnimationFrame(r));
          }

          let lin = null;
          if (j.linearOutPath) {
            lin = await v.renderSceneLinearB64({
              width: j.linearWidth ?? 512,
              height: j.linearHeight ?? 512,
              bandIds: j.bandIds,
              bandWavelengthsUm: j.bandWavelengthsUm,
              stage: j.linearStage,
              geometryPolicy: j.geometryPolicy,
            });
          }
          // Re-render display frame cleanly if screenshot requested
          if (j.pngOutPath) {
            v.setObs({});
            await new Promise((r) => requestAnimationFrame(r));
            await new Promise((r) => requestAnimationFrame(r));
          }
          const st = v.getState();
          let adapter = null;
          if (j.echoState) {
            const info = (await navigator.gpu?.requestAdapter())?.info;
            adapter = info ? { vendor: info.vendor, architecture: info.architecture,
              device: info.device, description: info.description } : null;
          }
          return {
            telemetry: st.lastTelemetry,
            lin,
            // Resolved inputs, so a golden diff can tell scene drift from renderer drift.
            state: j.echoState ? JSON.parse(JSON.stringify({ params: st.params, camera: st.camera, obs: st.obs })) : undefined,
            adapter,
          };
        }, job);

        if (job.linearOutPath && meta.lin) {
          fs.mkdirSync(path.dirname(job.linearOutPath), { recursive: true });
          fs.writeFileSync(job.linearOutPath, Buffer.from(meta.lin.b64, 'base64'));
        }
        if (job.pngOutPath) {
          fs.mkdirSync(path.dirname(job.pngOutPath), { recursive: true });
          const canvas = page.locator('#galaxy-canvas');
          await canvas.screenshot({ path: job.pngOutPath });
        }
        results.push({
          id: job.id,
          elapsedMs: Date.now() - t0,
          linearShape: meta.lin ? meta.lin.shape : null,
          telemetry: meta.telemetry,
          ...(job.echoState ? { state: meta.state, adapter: meta.adapter } : {}),
        });
      } finally {
        if (!shared) await context.close();
      }
    }

    const wgslErrors = gpuWarnings.filter((w) => w.includes('WGSL') || w.includes('Invalid ShaderModule'));
    if (wgslErrors.length > 0) {
      throw new Error(`WebGPU shader compilation failed:\n${wgslErrors.join('\n')}`);
    }
    app.assertCurrent();
    const report = { ok: true, rendererSource: app.source, browserVersion: browser.version(),
      stateMode, count: results.length, gpuWarnings, results };
    if (outReportPath) {
      fs.mkdirSync(path.dirname(outReportPath), { recursive: true });
      fs.writeFileSync(outReportPath, JSON.stringify(report, null, 2));
    } else {
      console.log(JSON.stringify(report));
    }
  } finally {
    try {
      await browser?.close();
    } finally {
      await app.close();
    }
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
