import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';

const [url, output] = process.argv.slice(2);
if (!url || !output) throw new Error('Usage: node experiment/capture.mjs VIEWER_URL OUTPUT.json');
const { chromium } = createRequire(new URL('../web/package.json', import.meta.url))('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome', headless: true,
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({ viewport: { width: 257, height: 257 } });
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', msg => {
    if (msg.type() === 'error' && /shader|WebGPU|device.lost/i.test(msg.text())) errors.push(msg.text());
  });
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__galaxyRenderer));
  const report = await page.evaluate(async () => {
    const { SplatBufferWriter } = await import('/src/photometric/subsystems/writer.ts');
    const { compileBandLut } = await import('/src/photometric/spectra.ts');
    const { defaultCamera, enterFlyFromOrbit } = await import('/src/rosse-core/camera.ts');
    const r = window.__galaxyRenderer;
    window.__galaxyViewer.setContinuousRender(false);
    await r.waitForGpuIdle();
    const width = 257;
    const bands = ['galex.fuv', 'sdss.g', 'jwst.miri.f770w'];
    const obs = {
      surveyPreset: 'custom_bands', bandIds: bands, bandWavelengthsUm: [.153, .47, 7.7], bandLabels: bands,
      redshiftZ: 0, distanceMpc: 100, displayPsfSigmaPx: 0, exposureScale: 1,
      enableDust: true, presentMode: 2, provenanceFilter: -1,
    };
    const nominalK = compileBandLut(obs).kExt;
    const axialSigma = .08;
    const base = {
      x: 0, y: 0, z: 0, qx: 0, qy: 0, qz: 0, qw: 1, u0: 8, u1: 0, dustOrNeb: 0,
      microDetail: 0, clsId: 0, component: 1, tauV0: 0, seedId: 719,
      sx: .18, sy: .18, sz: axialSigma,
    };
    const ortho = {
      ...defaultCamera(width, width), inclDeg: 0, azDeg: 0, paDeg: 0,
      baseScale256: 400, autoPersp: false, persp: 0, zoom: 1,
    };
    const close = { ...ortho, nearClip: .012 };
    enterFlyFromOrbit(close);
    close.flyPos = [0, 0, .09];
    const fixtureInputs = [];
    for (const [widthRatio, offset] of [
      [.125, -.5], [.125, .5], [.5, 0], [1, 0], [1, -1], [1, 1], [2, -.5], [2, .5], [8, 0],
    ]) {
      for (const tau of [1, 3, 10]) fixtureInputs.push({ view: 'external', widthRatio, offset, tau });
    }
    fixtureInputs.push({ view: 'external', widthRatio: 1, offset: 0, tau: 30 });
    for (const [widthRatio, offset] of [[.5, -.5], [1, 0], [1, .75], [2, .5]]) {
      for (const tau of [1, 10]) fixtureInputs.push({ view: 'finite', widthRatio, offset, tau });
    }

    const read = async (items, camera, rasterMode, enableDust) => {
      const writer = new SplatBufferWriter(items.length);
      for (const item of items) writer.emit({ ...base, ...item });
      const packed = Array.from(new Uint32Array(writer.buf.buffer).subarray(0, writer.count * 16));
      const values = await r.renderFixtureLinearReadback({
        numSplats: writer.count,
        splatsBytes: new Uint8Array(writer.buf.buffer),
        residualsBytes: new Uint8Array(writer.count * 64),
        camera, obs: { ...obs, enableDust }, rasterMode,
      });
      if (rasterMode === 'analytic-overlap-fixture') {
        return { packed, result: Array.from(values) };
      }
      const pixel = (width - 1) / 2 * (width + 1);
      return { packed, result: [0, 1, 2].map(channel => values[channel * width * width + pixel]) };
    };
    const rows = [];
    for (const item of fixtureInputs) {
      const camera = item.view === 'external' ? ortho : close;
      const light = { z: -item.offset * axialSigma, sz: axialSigma * item.widthRatio,
        lum1e6Lsun: 1800, archetype: 0 };
      const cloud = { lum1e6Lsun: 0, archetype: 1, isDustExtinction: true, seedId: 720,
        tauV0: item.tau / nominalK[0] };
      const clear = await read([light], camera, 'physical', false);
      const analytic = await read([light, cloud], camera, 'analytic-overlap-fixture', true);
      const analyticReversed = await read([cloud, light], camera, 'analytic-overlap-fixture', true);
      const baseline = await read([light, cloud], camera, 'physical', true);
      const baselineReversed = await read([cloud, light], camera, 'physical', true);
      rows.push({ ...item, clear, analytic, analyticReversed, baseline, baselineReversed });
    }
    return { version: 1, bands, axialSigma, cameras: { ortho, close }, rows };
  });
  assert.deepEqual(errors, []);
  fs.writeFileSync(output, JSON.stringify(report, null, 2) + "\n");
  for (const row of report.rows) {
    assert(row.clear.result.every(value => Number.isFinite(value) && value > 0));
    assert.equal(row.analytic.result.length, 20);
    assert(row.analytic.result.every(Number.isFinite));
    assert(row.analytic.result[4] > 0 && row.analytic.result[7] > 0, JSON.stringify(row));
    assert.deepEqual(row.analytic.result, row.analyticReversed.result);
  }
} finally {
  await browser.close();
}
