// Run against the Vite development server so the browser can import the scene writer.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';

const [url, outputPath] = process.argv.slice(2);
if (!url || !outputPath) {
  throw new Error('Usage: node tools/realism_loop/webgpu_transport_fixtures.mjs <vite-url> <output.json>');
}
const require = createRequire(new URL('../../web/package.json', import.meta.url));
const { chromium } = require('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
});

try {
  const page = await browser.newPage({ viewport: { width: 512, height: 512 } });
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__galaxyRenderer));
  const report = await page.evaluate(async () => {
    const { SplatBufferWriter } = await import('/src/photometric/subsystems/writer.ts');
    const { compileBandLut } = await import('/src/photometric/spectra.ts');
    const { SplatArchetype, SplatComponent } = await import('/src/photometric/types.ts');
    const { defaultCamera } = await import('/src/rosse-core/camera.ts');
    const r = window.__galaxyRenderer;
    const bands = {
      mono: ['galex.fuv', 'galex.fuv', 'galex.fuv'],
      mixed: ['galex.fuv', 'sdss.g', 'jwst.miri.f770w'],
    };
    const primitive = {
      x: 0, y: 0, z: 0, qx: 0, qy: 0, qz: 0, qw: 1, u0: 8, u1: 0,
      dustOrNeb: 0, microDetail: 0, clsId: 0, component: 1, tauV0: 0, seedId: 719,
    };
    const cameraFor = (width, baseScale256) => ({
      ...defaultCamera(width, width), inclDeg: 0, azDeg: 0, paDeg: 0,
      baseScale256, autoPersp: false,
    });
    const obsFor = (bandIds, enableDust) => ({
      surveyPreset: 'custom_bands', bandIds, bandWavelengthsUm: [.15, .47, 7.7],
      bandLabels: ['FUV', 'g', 'MIR'], redshiftZ: 0, distanceMpc: 100,
      displayPsfSigmaPx: 0, exposureScale: 1, enableDust, presentMode: 2, provenanceFilter: -1,
    });
    const capture = async (items, obs, camera) => {
      const writer = new SplatBufferWriter(items.length);
      items.forEach(item => writer.emit({ ...primitive, ...item }));
      const output = await r.renderFixtureLinearReadback({
        numSplats: writer.count, splatsBytes: new Uint8Array(writer.buf.buffer),
        residualsBytes: new Uint8Array(writer.count * 64), obs, camera, rasterMode: 'physical',
      });
      return output.subarray(0, camera.width * camera.height);
    };

    const width = 256;
    const screenCamera = cameraFor(width, 100);
    const signal = { sx: .10, sy: .10, sz: .06, lum1e6Lsun: 400, archetype: 0 };
    const screen = [];
    for (const [mode, bandIds] of Object.entries(bands)) {
      const obs = obsFor(bandIds, true);
      const k = compileBandLut(obs).kExt[0];
      for (const tau of [0, 3, 6.4, 6.55, 7, 9]) {
        const material = {
          z: .7, sx: .55, sy: .55, sz: .04, lum1e6Lsun: 0, archetype: 1,
          tauV0: tau / k, isDustExtinction: true, seedId: 720,
        };
        const f = await capture(tau === 0 ? [signal] : [material, signal], obs, screenCamera);
        const center = (width / 2) * width + width / 2;
        const central = [center - width - 1, center - width, center - 1, center]
          .reduce((a, i) => a + f[i] / 4, 0);
        screen.push({ mode, tau, central, sum: f.reduce((a, value) => a + value, 0), k });
      }
    }

    // Resolve the observer-side fraction of the same fixed cloud as a point source
    // crosses it in depth. Its projected position is stationary for every measurement.
    const dustSigmaZ = .09;
    const depthObs = obsFor(bands.mono, true);
    const fuvK = compileBandLut(depthObs).kExt[0];
    const depthCloud = {
      sx: .55, sy: .55, sz: dustSigmaZ, lum1e6Lsun: 0,
      archetype: SplatArchetype.FRACTAL_DUST, component: SplatComponent.DUST_EMISSION,
      tauV0: 2 / fuvK, isDustExtinction: true, seedId: 720,
    };
    const point = {
      sx: .001, sy: .001, sz: .001, lum1e6Lsun: 400,
      archetype: SplatArchetype.POINT_STAR, component: SplatComponent.DISC,
    };
    const total = frame => frame.reduce((sum, value) => sum + value, 0);
    const clearFlux = total(await capture([point], depthObs, screenCamera));
    if (!(clearFlux > 0)) throw new Error('Cloud crossing control point is dark');
    const depthCrossing = [];
    for (const offsetSigma of [-4, -2, -1, -.25, -.05, 0, .05, .25, 1, 2, 4]) {
      const star = { ...point, z: offsetSigma * dustSigmaZ };
      const forward = await capture([depthCloud, star], depthObs, screenCamera);
      const reversed = await capture([star, depthCloud], depthObs, screenCamera);
      depthCrossing.push({
        offsetSigma,
        forward: total(forward) / clearFlux,
        reversed: total(reversed) / clearFlux,
      });
    }

    const spec = { width: 128, scale: 200, sigmaHr: .10, targetPeak: .005, calibrationLum: 4e4 };
    const diffuseCamera = cameraFor(spec.width, spec.scale);
    const scalePx = spec.scale * spec.width / 256;
    const sigmaSq = (scalePx * spec.sigmaHr) ** 2 + .09;
    const center = spec.width / 2 - .5;
    const source = { sx: spec.sigmaHr, sy: spec.sigmaHr, sz: .08, u0: 9, archetype: 0 };
    const cal = await capture([{ ...source, lum1e6Lsun: spec.calibrationLum }],
      obsFor(bands.mono, false), diffuseCamera);
    const idx = (spec.width / 2) * spec.width + spec.width / 2;
    const peak = cal[idx] * Math.exp(.25 / sigmaSq);
    if (!(peak > 0)) throw new Error('Calibrator peak must be positive');
    const lum = spec.calibrationLum * spec.targetPeak / peak;
    const diffuse = [];
    for (const [mode, bandIds] of Object.entries(bands)) {
      for (const phase of [0, .3]) {
        const f = await capture([{ ...source, x: phase / scalePx, lum1e6Lsun: lum }],
          obsFor(bandIds, false), diffuseCamera);
        let mass = 0;
        let secondMoment = 0;
        for (let i = 0; i < f.length; i++) {
          const dx = i % spec.width - center - phase;
          const dy = Math.floor(i / spec.width) - center;
          mass += f[i];
          secondMoment += f[i] * (dx * dx + dy * dy);
        }
        diffuse.push({
          mode, phase, luminosity1e6LsunR: lum, calibrationPeak: peak, mass,
          gaussianIntegralFromMeasuredPeak: Math.PI * 2 * sigmaSq * spec.targetPeak,
          axisVarianceRatio: secondMoment / (2 * sigmaSq * mass),
        });
      }
    }
    return { version: 1, screen, diffuse, depthCrossing };
  });
  assert.deepEqual(errors, []);
  assert(report.screen.every(row => Number.isFinite(row.central) && row.central >= 0));
  assert(report.diffuse.every(row => Number.isFinite(row.mass) && row.mass > 0));
  assert(report.depthCrossing.every(row => Number.isFinite(row.forward) && Number.isFinite(row.reversed)));
  fs.writeFileSync(outputPath, JSON.stringify(report, null, 2) + '\n');
} finally {
  await browser.close();
}
