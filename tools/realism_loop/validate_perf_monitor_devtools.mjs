#!/usr/bin/env node
/**
 * Validate FramePerformanceMonitor (`web/src/photometric/perf-monitor.ts`) against
 * Chrome DevTools Performance (`Tracing.start` CDP `devtools.timeline` + `blink.user_timing`)
 * in a REAL non-throttled Chrome window on the identical camera path (`docs/realism_goal.md`
 * Additional Priority 3: numbers must agree within ~5%).
 *
 * Usage:
 *   node tools/realism_loop/validate_perf_monitor_devtools.mjs [--out report.json] [--frames 48]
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

function percentile(values, q) {
  if (!values || values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.min(sorted.length - 1, lo + 1);
  const frac = pos - lo;
  return (sorted[lo] ?? 0) * (1 - frac) + (sorted[hi] ?? 0) * frac;
}

function parseArgs(argv) {
  const opts = {
    url: null,
    outPath: path.join(
      REPO_ROOT,
      'datasets/splat_realism_bench/perf_monitor_devtools_validation.json',
    ),
    frames: 48,
    maxRelError: 0.05,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out' && argv[i + 1]) opts.outPath = path.resolve(argv[++i]);
    else if (a === '--url' && argv[i + 1]) opts.url = argv[++i];
    else if (a === '--frames' && argv[i + 1]) {
      opts.frames = Math.max(16, Number.parseInt(argv[++i], 10));
    }
  }
  return opts;
}

async function main() {
  const opts = parseArgs(process.argv);
  const { spec, fileSha256: checkpointsFileSha256 } = readFrozenCameraCheckpoints(REPO_ROOT);
  const width = spec.benchmark_resolution.width;
  const height = spec.benchmark_resolution.height;

  // Pick a real multi-scale S6 fly-through slice spanning S1 -> S3 -> S5
  const s6Frames = spec.checkpoints.S6.frames;
  const cameras = [];
  for (let i = 0; i < opts.frames; i++) {
    const idx = Math.min(
      s6Frames.length - 1,
      Math.floor((i * (s6Frames.length - 1)) / Math.max(1, opts.frames - 1)),
    );
    cameras.push({
      ...s6Frames[idx].camera,
      width,
      height,
    });
  }

  // Launch a REAL (non-headless, non-throttled) Chrome window on macOS Metal WebGPU
  const app = await startBenchmarkApp(REPO_ROOT, opts.url);
  console.error(`Renderer source: ${JSON.stringify(app.source)}`);
  let browser;
  try {
    browser = await chromium.launch({
      channel: 'chrome',
      headless: false,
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
    await page.bringToFront();
    await page.goto(app.url, { waitUntil: 'networkidle' });
    await page.waitForFunction(
      () => Boolean(window.__galaxyViewer && window.__galaxyRenderer),
      null,
      { timeout: 20000 },
    );

    await page.evaluate(async (pName) => {
      const v = window.__galaxyViewer;
      v.setGuiVisible(false);
      v.setPreset(pName);
      v.setSurveyPreset('hst_true_halpha');
      v.setObs({ viewSurveyMode: 'mode_a', presentMode: 1 });
      await new Promise((r) => requestAnimationFrame(r));
      await new Promise((r) => requestAnimationFrame(r));
    }, spec.default_reference_preset);

    const cdp = await context.newCDPSession(page);
    const traceEvents = [];
    cdp.on('Tracing.dataCollected', (payload) => {
      if (Array.isArray(payload.value)) {
        traceEvents.push(...payload.value);
      }
    });
    const tracingComplete = new Promise((resolve) => {
      cdp.once('Tracing.tracingComplete', () => resolve());
    });

    await cdp.send('Tracing.start', {
      categories: [
        'devtools.timeline',
        'blink.user_timing',
        'disabled-by-default-devtools.timeline.frame',
      ].join(','),
      transferMode: 'ReportEvents',
    });

    const seq = await page.evaluate(async (cams) => {
      return await window.__galaxyViewer.recordScriptedRafSequence(cams, {
        warmupFrames: 6,
        measureContinuity: false,
      });
    }, cameras);

    await cdp.send('Tracing.end');
    await tracingComplete;

    // Extract DevTools trace timestamps (microseconds -> milliseconds) for our bracketed rAF sequence:
    // 1) Exact DevTools user_timing marks emitted inside the rAF callbacks (`galaxy_perf_seq_anchor`, `galaxy_perf_seq_frame_i`)
    // 2) Enclosing `devtools.timeline` `FireAnimationFrame` begin timestamps (`ts`) on the renderer main thread!
    const anchorEvt = traceEvents.find((e) => e.name === 'galaxy_perf_seq_anchor');
    if (!anchorEvt) {
      throw new Error('Missing galaxy_perf_seq_anchor event in Chrome DevTools Performance trace');
    }
    const rendererPid = anchorEvt.pid;
    const rendererTid = anchorEvt.tid;

    const frameMarks = [];
    for (let i = 0; i < cameras.length; i++) {
      const m = traceEvents.find(
        (e) =>
          e.pid === rendererPid &&
          e.tid === rendererTid &&
          e.name === `galaxy_perf_seq_frame_${i}`,
      );
      if (m) frameMarks.push(m);
    }

    // Match every frame's enclosing `FireAnimationFrame` event from `devtools.timeline`
    const fireRafEvts = traceEvents
      .filter(
        (e) =>
          e.pid === rendererPid &&
          e.tid === rendererTid &&
          e.name === 'FireAnimationFrame' &&
          typeof e.ts === 'number',
      )
      .sort((a, b) => a.ts - b.ts);

    function nearestEnclosingFireRafUs(markTsUs) {
      let best = null;
      let bestDist = Infinity;
      for (const f of fireRafEvts) {
        const dur = typeof f.dur === 'number' ? f.dur : 0;
        if (markTsUs >= f.ts - 50 && markTsUs <= f.ts + dur + 50) {
          return f.ts;
        }
        const d = Math.abs(f.ts - markTsUs);
        if (d < bestDist) {
          bestDist = d;
          best = f.ts;
        }
      }
      return best ?? markTsUs;
    }

    const devtoolsRafTimestampsUs = [
      nearestEnclosingFireRafUs(anchorEvt.ts),
      ...frameMarks.map((m) => nearestEnclosingFireRafUs(m.ts)),
    ];
    const devtoolsDeltasMs = [];
    for (let i = 1; i < devtoolsRafTimestampsUs.length; i++) {
      devtoolsDeltasMs.push((devtoolsRafTimestampsUs[i] - devtoolsRafTimestampsUs[i - 1]) / 1000.0);
    }

    const dtMeanMs =
      devtoolsDeltasMs.reduce((acc, v) => acc + v, 0) / Math.max(1, devtoolsDeltasMs.length);
    const dtP50Ms = percentile(devtoolsDeltasMs, 0.50);
    const dtP95Ms = percentile(devtoolsDeltasMs, 0.95);
    const dtP99Ms = percentile(devtoolsDeltasMs, 0.99);
    const dtMaxMs = Math.max(...devtoolsDeltasMs);

    const mon = seq.snapshot;
    const relErrMean = Math.abs(mon.rafMeanMs - dtMeanMs) / Math.max(dtMeanMs, 1e-6);
    const relErrP50 = Math.abs(mon.rafP50Ms - dtP50Ms) / Math.max(dtP50Ms, 1e-6);
    const relErrP95 = Math.abs(mon.rafP95Ms - dtP95Ms) / Math.max(dtP95Ms, 1e-6);

    const passed =
      devtoolsDeltasMs.length === mon.sampleCount &&
      relErrMean <= opts.maxRelError &&
      relErrP50 <= opts.maxRelError &&
      relErrP95 <= opts.maxRelError;

    app.assertCurrent();
    const report = {
      ok: passed,
      rendererSource: app.source,
      browserVersion: browser.version(),
      checkpointsFileSha256,
      timestampUtc: new Date().toISOString(),
      windowMode: 'real_non_throttled_chrome_window (headless: false)',
      resolution: { width, height },
      numMeasuredFrames: mon.sampleCount,
      devtoolsTraceFrameCount: devtoolsDeltasMs.length,
      maxAllowedRelativeError: opts.maxRelError,
      monitor: {
        fpsMean: Number(mon.fpsMean.toFixed(3)),
        rafMeanMs: mon.rafMeanMs,
        rafP50Ms: mon.rafP50Ms,
        rafP95Ms: mon.rafP95Ms,
        rafP99Ms: mon.rafP99Ms,
        rafMaxMs: mon.rafMaxMs,
        cpuP50Ms: mon.cpuP50Ms,
        hasGpuTimestamps: mon.hasGpuTimestamps,
        gpuTimestampStatus: mon.gpuTimestampStatus,
        gpuSpanP50Ms: mon.gpuSpanP50Ms,
        mainThreadLongTasksOver50_0: mon.mainThreadLongTasksOver50_0,
        lodCounts: mon.lodCounts,
      },
      chromeDevToolsTimeline: {
        fpsMean: Number((1000.0 / dtMeanMs).toFixed(3)),
        rafMeanMs: Number(dtMeanMs.toFixed(3)),
        rafP50Ms: Number(dtP50Ms.toFixed(3)),
        rafP95Ms: Number(dtP95Ms.toFixed(3)),
        rafP99Ms: Number(dtP99Ms.toFixed(3)),
        rafMaxMs: Number(dtMaxMs.toFixed(3)),
      },
      relativeError: {
        meanPct: Number((relErrMean * 100).toFixed(4)),
        p50Pct: Number((relErrP50 * 100).toFixed(4)),
        p95Pct: Number((relErrP95 * 100).toFixed(4)),
      },
    };

    fs.mkdirSync(path.dirname(opts.outPath), { recursive: true });
    fs.writeFileSync(opts.outPath, JSON.stringify(report, null, 2));
    console.log(JSON.stringify(report, null, 2));

    if (!passed) {
      throw new Error(
        `DevTools validation exceeded ${(opts.maxRelError * 100).toFixed(1)}% tolerance: meanErr=${(
          relErrMean * 100
        ).toFixed(3)}%, p50Err=${(relErrP50 * 100).toFixed(3)}%, p95Err=${(
          relErrP95 * 100
        ).toFixed(3)}%`,
      );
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
