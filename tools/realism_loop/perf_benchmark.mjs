#!/usr/bin/env node
/**
 * Automated 1920x1080 S1-S6 WebGPU performance & S6 anti-popping benchmark suite
 * for the unattended realism loop (docs/realism_goal.md "Performance requirements").
 *
 * Usage:
 *   node tools/realism_loop/perf_benchmark.mjs [--out report.json] [--frames-per-view 32] [--enforce-budgets]
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { readFrozenCameraCheckpoints, startBenchmarkApp } from './current_benchmark_app.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '../..');
const require = createRequire(new URL('../../web/package.json', import.meta.url));
const { chromium } = require('@playwright/test');

/**
 * Upfront per-pass 1920x1080 60 FPS frame budgets (sum = 16.67 ms; hard floor = 33.33 ms / 30 FPS).
 */
export const PER_PASS_BUDGETS_MS = Object.freeze({
  targetFrameP50Ms: 16.67,
  targetFrameP95Ms: 22.0,
  targetFrameP99Ms: 25.0,
  hardMaxFrameMs: 50.0,
  maxMainThreadLongTasksOver50Ms: 0,
  hardFloorFrameP99Ms: 33.33,
  cpuMs: 2.5,
  gpuSplatsCullSortMs: 3.5,
  gpuRasterMs: 5.5,
  gpuVolumetricsMs: 2.7,
  gpuComposeMs: 2.47,
  s6MaxPopSpikeRatio: 2.75,
  s6P95PopSpikeRatio: 1.85,
  s6P95SecondDiffFluxRatio: 0.12,
});

function percentile(values, q) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = pos - lo;
  return (sorted[lo] ?? 0) * (1 - frac) + (sorted[hi] ?? 0) * frac;
}

function summarizeSamples(samples, continuity = null, monitorSnapshots = []) {
  // Primary validated frame time: real requestAnimationFrame timestamp deltas (`rafDeltaMs`),
  // validated within <= 5% against Chrome DevTools Performance (`validate_perf_monitor_devtools.mjs`),
  // paired with WebGPU hardware `timestamp-query` pass timings (`gpuSpanMs`).
  const hasRafDeltas = samples.length > 0 && typeof samples[0]?.rafDeltaMs === 'number' && samples[0].rafDeltaMs > 0;
  const rafFrames = hasRafDeltas ? samples.map((s) => s.rafDeltaMs) : [];
  const hwFrames = samples.map((s) =>
    typeof s.pipelinedHwFrameMs === 'number'
      ? s.pipelinedHwFrameMs
      : Math.max(s.cpu?.totalMs ?? 0, s.gpu?.gpuSpanMs ?? 0),
  );
  const frameSeries = hasRafDeltas ? rafFrames : hwFrames;

  const cpuSeries = samples.map((s) => s.cpu?.totalMs ?? 0);
  const gpuSplatsSeries = samples.map((s) => s.gpu?.splatsCullSortMs ?? 0);
  const gpuRasterSeries = samples.map((s) => s.gpu?.rasterMs ?? 0);
  const gpuVolSeries = samples.map((s) => s.gpu?.volumetricsMs ?? 0);
  const gpuComposeSeries = samples.map((s) => s.gpu?.composeMs ?? 0);
  const gpuSpanSeries = samples.map((s) => s.gpu?.gpuSpanMs ?? 0);
  const activeSplatsSeries = samples.map((s) => s.activeSplatCount ?? s.activeSplats ?? 0);

  const subpassNames = [
    'lodSpawnMs',
    'clearMs',
    'cullCountMs',
    'extSplatMs',
    'extResolveMs',
    'precomputeLightMs',
    'prefixMs',
    'scatterMs',
    'sortMs',
    'rasterTilesMs',
    'spikeMaskMs',
    'godRayMarchMs',
    'godRayBilateralMs',
    'composeSkyMs',
  ];
  const subpassesP50 = {};
  for (const k of subpassNames) {
    subpassesP50[k] = Number(
      percentile(
        samples.map((s) => s.gpu?.subpasses?.[k] ?? 0),
        0.5,
      ).toFixed(4),
    );
  }

  const p50FrameMs = Number(percentile(frameSeries, 0.5).toFixed(3));
  const p95FrameMs = Number(percentile(frameSeries, 0.95).toFixed(3));
  const p99FrameMs = Number(percentile(frameSeries, 0.99).toFixed(3));
  const maxFrameMs = Number(Math.max(...frameSeries, 0).toFixed(3));

  const p50HwGpuFrameMs = Number(percentile(hwFrames, 0.5).toFixed(3));
  const p95HwGpuFrameMs = Number(percentile(hwFrames, 0.95).toFixed(3));
  const longFramesOver50Ms = frameSeries.filter((dt) => dt > PER_PASS_BUDGETS_MS.hardMaxFrameMs).length;
  const mainThreadLongTasksOver50Ms = monitorSnapshots.reduce(
    (acc, snap) => acc + (snap?.mainThreadLongTasksOver50_0 ?? 0),
    0,
  );
  const lastLodCounts =
    monitorSnapshots.length > 0 ? monitorSnapshots[monitorSnapshots.length - 1]?.lodCounts ?? null : null;

  const cpuP50Ms = Number(percentile(cpuSeries, 0.5).toFixed(3));
  const cpuStagesP50 = {
    hierarchyMs: Number(
      percentile(
        samples.map((s) => s.cpu?.hierarchyMs ?? 0),
        0.5,
      ).toFixed(3),
    ),
    starfieldMs: Number(
      percentile(
        samples.map((s) => s.cpu?.starfieldMs ?? 0),
        0.5,
      ).toFixed(3),
    ),
    uniformUploadMs: Number(
      percentile(
        samples.map((s) => s.cpu?.uniformUploadMs ?? 0),
        0.5,
      ).toFixed(3),
    ),
    lodSpawnCpuMs: Number(
      percentile(
        samples.map((s) => s.cpu?.lodSpawnCpuMs ?? 0),
        0.5,
      ).toFixed(3),
    ),
  };
  const gpuSplatsCullSortP50Ms = Number(percentile(gpuSplatsSeries, 0.5).toFixed(3));
  const gpuRasterP50Ms = Number(percentile(gpuRasterSeries, 0.5).toFixed(3));
  const gpuVolumetricsP50Ms = Number(percentile(gpuVolSeries, 0.5).toFixed(3));
  const gpuComposeP50Ms = Number(percentile(gpuComposeSeries, 0.5).toFixed(3));
  const gpuSpanP50Ms = Number(percentile(gpuSpanSeries, 0.5).toFixed(3));

  const budget60Met =
    p50FrameMs <= PER_PASS_BUDGETS_MS.targetFrameP50Ms &&
    p99FrameMs <= PER_PASS_BUDGETS_MS.targetFrameP99Ms &&
    maxFrameMs <= PER_PASS_BUDGETS_MS.hardMaxFrameMs &&
    longFramesOver50Ms === 0 &&
    mainThreadLongTasksOver50Ms <= PER_PASS_BUDGETS_MS.maxMainThreadLongTasksOver50Ms;
  const hardFloor30Met =
    p95FrameMs <= PER_PASS_BUDGETS_MS.hardFloorFrameP99Ms &&
    p99FrameMs <= PER_PASS_BUDGETS_MS.hardFloorFrameP99Ms;

  let continuityOk = true;
  let continuitySummary = null;
  if (continuity) {
    continuityOk =
      continuity.maxPopSpikeRatio <= PER_PASS_BUDGETS_MS.s6MaxPopSpikeRatio &&
      continuity.p95PopSpikeRatio <= PER_PASS_BUDGETS_MS.s6P95PopSpikeRatio &&
      continuity.p95SecondDiffFluxRatio <= PER_PASS_BUDGETS_MS.s6P95SecondDiffFluxRatio;
    continuitySummary = {
      numFrames: continuity.numFrames,
      maxSecondDiffFluxRatio: Number(continuity.maxSecondDiffFluxRatio.toFixed(5)),
      p95SecondDiffFluxRatio: Number(continuity.p95SecondDiffFluxRatio.toFixed(5)),
      maxPopSpikeRatio: Number(continuity.maxPopSpikeRatio.toFixed(4)),
      p95PopSpikeRatio: Number(continuity.p95PopSpikeRatio.toFixed(4)),
      maxActiveSplatStepRatio: Number(continuity.maxActiveSplatStepRatio.toFixed(5)),
      noPoppingMet: continuityOk,
    };
  }

  return {
    numFrames: samples.length,
    activeSplatsMedian: Math.round(percentile(activeSplatsSeries, 0.5)),
    lodCounts: lastLodCounts,
    p50FrameMs,
    p95FrameMs,
    p99FrameMs,
    maxFrameMs,
    longFramesOver50Ms,
    mainThreadLongTasksOver50Ms,
    p50PacedWallMs: p50FrameMs,
    p95PacedWallMs: p95FrameMs,
    p50HwGpuFrameMs,
    p95HwGpuFrameMs,
    cpuMs: cpuP50Ms,
    cpuStagesP50,
    gpuSplatsCullSortMs: gpuSplatsCullSortP50Ms,
    gpuRasterMs: gpuRasterP50Ms,
    gpuVolumetricsMs: gpuVolumetricsP50Ms,
    gpuComposeMs: gpuComposeP50Ms,
    gpuSpanMs: gpuSpanP50Ms,
    subpassesP50,
    budget60Met,
    hardFloor30Met,
    budgetMet: budget60Met && hardFloor30Met && continuityOk,
    continuity: continuitySummary,
  };
}

function parseArgs(argv) {
  const opts = {
    url: null,
    outPath: null,
    framesPerView: 32,
    warmupFrames: 8,
    enforceBudgets: false,
    headless: false,
    preset: null,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out' && argv[i + 1]) {
      opts.outPath = path.resolve(argv[++i]);
    } else if (a === '--url' && argv[i + 1]) {
      opts.url = argv[++i];
    } else if (a === '--frames-per-view' && argv[i + 1]) {
      opts.framesPerView = Math.max(8, Number.parseInt(argv[++i], 10));
    } else if (a === '--warmup' && argv[i + 1]) {
      opts.warmupFrames = Math.max(2, Number.parseInt(argv[++i], 10));
    } else if (a === '--preset' && argv[i + 1]) {
      opts.preset = argv[++i];
    } else if (a === '--enforce-budgets') {
      opts.enforceBudgets = true;
    } else if (a === '--headless') {
      opts.headless = true;
    }
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv);
  const { spec, fileSha256: checkpointsFileSha256 } = readFrozenCameraCheckpoints(REPO_ROOT);
  const width = spec.benchmark_resolution.width;
  const height = spec.benchmark_resolution.height;
  const presetName = opts.preset ?? spec.default_reference_preset;

  const app = await startBenchmarkApp(REPO_ROOT, opts.url);
  console.error(`Renderer source: ${JSON.stringify(app.source)}`);
  let browser;

  try {
    browser = await chromium.launch({
      channel: 'chrome',
      headless: opts.headless,
      args: [
        '--enable-unsafe-webgpu',
        '--enable-dawn-features=allow_unsafe_apis',
        '--use-angle=metal',
        '--ignore-gpu-blocklist',
        '--enable-gpu-rasterization',
        '--disable-background-timer-throttling',
        '--disable-renderer-backgrounding',
        '--disable-backgrounding-occluded-windows',
        '--window-size=1920,1080',
      ],
    });
    const context = await browser.newContext({
      viewport: { width, height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    if (!opts.headless) {
      await page.bringToFront();
    }
    const gpuWarnings = [];
    page.on('console', (msg) => {
      if (msg.type() === 'warning' || msg.type() === 'error') {
        const line = `[${msg.type()}] ${msg.text()}`;
        gpuWarnings.push(line);
        console.error(line);
      }
    });
    page.on('pageerror', (err) => {
      const line = `[pageerror] ${String(err)}`;
      gpuWarnings.push(line);
      console.error(line);
    });

    await page.goto(app.url, { waitUntil: 'networkidle' });
    await page.waitForFunction(
      () => Boolean(window.__galaxyViewer && window.__galaxyRenderer),
      null,
      { timeout: 15000 },
    );

    const adapterInfo = await page.evaluate(async (pName) => {
      const v = window.__galaxyViewer;
      v.setGuiVisible(false);
      v.setPreset(pName);
      v.setSurveyPreset('hst_true_halpha');
      v.setObs({ viewSurveyMode: 'mode_a', presentMode: 1 });
      await new Promise((r) => requestAnimationFrame(r));
      await new Promise((r) => requestAnimationFrame(r));
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      const info = adapter?.info
        ? {
            vendor: adapter.info.vendor ?? '',
            architecture: adapter.info.architecture ?? '',
            device: adapter.info.device ?? '',
            description: adapter.info.description ?? '',
          }
        : {};
      const st = v.getState();
      return {
        adapterInfo: info,
        hasTimestampQuery: Boolean(st.lastTelemetry?.hasTimestampQuery),
        hasFloat32Blendable: Boolean(st.lastTelemetry?.hasFloat32Blendable),
      };
    }, presetName);

    const checkpointsReport = {};
    for (const cpId of ['S1', 'S2', 'S3', 'S4', 'S5']) {
      const cp = spec.checkpoints[cpId];
      const pooledSamples = [];
      const pooledSnaps = [];
      const perView = {};
      for (const view of cp.views) {
        const cameras = Array.from({ length: opts.framesPerView }, () => ({
          ...view.camera,
          width,
          height,
        }));
        const seq = await page.evaluate(
          async ({ cams, warmup }) => {
            return await window.__galaxyViewer.recordScriptedRafSequence(cams, {
              warmupFrames: warmup,
              measureContinuity: false,
            });
          },
          { cams: cameras, warmup: opts.warmupFrames },
        );
        pooledSamples.push(...seq.frames);
        pooledSnaps.push(seq.snapshot);
        perView[view.id] = summarizeSamples(seq.frames, null, [seq.snapshot]);
        console.error(
          `[perf] ${cpId} / ${view.id}: rAF p50=${perView[view.id].p50FrameMs}ms p99=${perView[view.id].p99FrameMs}ms max=${perView[view.id].maxFrameMs}ms (cpu=${perView[view.id].cpuMs}ms gpuSpan=${perView[view.id].gpuSpanMs}ms longTasks=${perView[view.id].mainThreadLongTasksOver50Ms})`,
        );
      }
      checkpointsReport[cpId] = {
        label: cp.label,
        resolution: `${width}x${height}`,
        summary: summarizeSamples(pooledSamples, null, pooledSnaps),
        views: perView,
      };
    }

    // S6: Continuous 90-frame S1 <-> S5 fly-through + anti-popping continuity audit
    const s6Spec = spec.checkpoints.S6;
    const s6Cameras = s6Spec.frames.map((f) => ({
      ...f.camera,
      width,
      height,
    }));
    const s6Seq = await page.evaluate(
      async ({ cams, warmup }) => {
        return await window.__galaxyViewer.recordScriptedRafSequence(cams, {
          warmupFrames: warmup,
          measureContinuity: true,
        });
      },
      { cams: s6Cameras, warmup: opts.warmupFrames },
    );
    checkpointsReport.S6 = {
      label: s6Spec.label,
      resolution: `${width}x${height}`,
      summary: summarizeSamples(s6Seq.frames, s6Seq.continuity, [s6Seq.snapshot]),
    };

    const wgslErrors = gpuWarnings.filter(
      (w) => w.includes('WGSL') || w.includes('Invalid ShaderModule'),
    );
    if (wgslErrors.length > 0) {
      throw new Error(`WebGPU shader compilation errors:\n${wgslErrors.join('\n')}`);
    }

    const all60Met = Object.values(checkpointsReport).every((c) => c.summary.budgetMet);
    const all30FloorMet = Object.values(checkpointsReport).every(
      (c) => c.summary.hardFloor30Met,
    );

    app.assertCurrent();
    const report = {
      ok: true,
      rendererSource: app.source,
      browserVersion: browser.version(),
      timestampUtc: new Date().toISOString(),
      checkpointsSha256: spec.checkpoints_sha256,
      checkpointsFileSha256,
      preset: presetName,
      resolution: { width, height },
      budgetsMs: PER_PASS_BUDGETS_MS,
      hardware: adapterInfo,
      allBudgets60FpsMet: all60Met,
      allHardFloor30FpsMet: all30FloorMet,
      s6NoPoppingMet: Boolean(checkpointsReport.S6.summary.continuity?.noPoppingMet),
      gpuWarnings,
      checkpoints: checkpointsReport,
    };

    if (opts.outPath) {
      fs.mkdirSync(path.dirname(opts.outPath), { recursive: true });
      fs.writeFileSync(opts.outPath, JSON.stringify(report, null, 2));
    }
    console.log(JSON.stringify(report, null, 2));

    if (opts.enforceBudgets && !all60Met) {
      console.error('Budget enforcement failed: one or more checkpoints missed 60 FPS / anti-pop budget.');
      process.exitCode = 1;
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
