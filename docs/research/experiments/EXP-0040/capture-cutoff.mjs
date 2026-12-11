import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';

const [url, output] = process.argv.slice(2);
if (!url || !output) throw new Error('Usage: node experiment/capture-cutoff.mjs VIEWER_URL OUTPUT.json');
const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome', headless: true, args: [
    '--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist',
  ],
});
try {
  const page = await browser.newPage({ viewport: { width: 256, height: 256 } });
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', msg => {
    if (msg.type() === 'error' && /shader|WebGPU|device.lost/i.test(msg.text())) errors.push(msg.text());
  });
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__galaxyRenderer));
  const data = await page.evaluate(async () => {
    const { SplatBufferWriter } = await import('/src/photometric/subsystems/writer.ts');
    const { compileBandLut } = await import('/src/photometric/spectra.ts');
    const { defaultCamera } = await import('/src/rosse-core/camera.ts');
    const r = window.__galaxyRenderer;
    window.__galaxyViewer.setContinuousRender(false);
    await r.waitForGpuIdle();
    const width = 256;
    const size = width * width;
    const camera = { ...defaultCamera(width, width), inclDeg: 0, azDeg: 0, paDeg: 0, baseScale256: 100,
      autoPersp: false };
    const baseObs = {
      surveyPreset: 'custom_bands', bandIds: Array(3).fill('galex.fuv'), bandWavelengthsUm: Array(3).fill(.153),
      bandLabels: Array(3).fill('FUV'), distanceMpc: 100, redshiftZ: 0, displayPsfSigmaPx: 0,
      exposureScale: 1, enableDust: true, presentMode: 2, provenanceFilter: -1,
    };
    const kFuv = compileBandLut(baseObs).kExt[0];
    const base = {
      x: 0, y: 0, z: 0, qx: 0, qy: 0, qz: 0, qw: 1, u0: 9, u1: 0, dustOrNeb: 0,
      microDetail: 0, clsId: 0, component: 1, tauV0: 0, seedId: 719,
    };
    const signal = { sx: .1, sy: .1, sz: .06, archetype: 0, lum1e6Lsun: 4e4 };
    const material = { z: .7, sx: .55, sy: .55, sz: .04, archetype: 1, lum1e6Lsun: 0,
      isDustExtinction: true, seedId: 720 };
    const centre = (width / 2) * width + width / 2;
    const pixels = [centre - width - 1, centre - width, centre - 1, centre];
    const samples = (p, ch) => pixels.map(i => p[ch * size + i]);
    const read = async (items, enableDust, open) => {
      const writer = new SplatBufferWriter(items.length);
      items.forEach(item => writer.emit({ ...base, ...item }));
      const rasterMode = open ? 'physical-open-ray-probe' : 'physical-gate-probe';
      const frame = await r.renderFixtureLinearReadback({
        numSplats: writer.count, splatsBytes: new Uint8Array(writer.buf.buffer),
        residualsBytes: new Uint8Array(writer.count * 64), obs: { ...baseObs, enableDust }, camera, rasterMode,
      });
      if (frame.length !== 26 * size) throw new Error('Cutoff fixture readback has wrong size');
      return {
        control: samples(frame, 0),
        admittedBeforeForeground: samples(frame, 15),
        rescued: samples(frame, 21),
        tauV: samples(frame, 24),
        rescuedHits: samples(frame, 25),
      };
    };
    const calibration = await read([signal], false, false);
    const sigmaPxSq = (camera.baseScale256 * signal.sx) ** 2 + .09;
    const apertureFactor = Math.exp(-.25 / sigmaPxSq);
    const calibrationPeak = calibration.control[0] / apertureFactor;
    const targetPeak = 2.5e-4;
    signal.lum1e6Lsun *= targetPeak / calibrationPeak;
    const clear = await read([signal], false, false);
    const actualPeak = clear.control[0] / apertureFactor;
    if (Math.abs(actualPeak / targetPeak - 1) > .001) throw new Error('Peak calibration off target');
    const cases = [];
    for (const tau of [0, 2, 2.2, 2.28, 2.32, 2.4, 2.65, 6.3, 6.6, 7]) {
      const screen = { ...material, tauV0: tau / kFuv };
      const pair = tau === 0 ? [signal] : [screen, signal];
      const normal = await read(pair, true, false);
      const reversedInput = await read([...pair].reverse(), true, false);
      const openRay = await read(pair, true, true);
      cases.push({ tau, normal, reversedInput, openRay });
    }
    const physicalReverse = await read([{ ...material, z: -.7, tauV0: 2.65 / kFuv }, signal], true, false);
    return { kFuv, calibration: { targetPeak, actualPeak, apertureFactor, encodedLuminosity: signal.lum1e6Lsun },
      clear, cases, physicalReverse };
  });
  assert.deepEqual(errors, []);
  fs.writeFileSync(output, JSON.stringify(data, null, 2) + '\n');
} finally {
  await browser.close();
}
