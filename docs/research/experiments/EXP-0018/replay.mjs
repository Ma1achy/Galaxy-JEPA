// Run from the photometric worktree with local snapshots already served by Vite.
// node docs/research/experiments/EXP-0018/replay.mjs /tmp/s6.json CONTROL_URL [OPACITY_OFF_URL]
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const [outputPath, controlUrl, opacityOffUrl] = process.argv.slice(2);
if (!outputPath || !controlUrl) {
  throw new Error('Expected OUTPUT_JSON CONTROL_URL [OPACITY_OFF_URL]');
}
const playwrightUrl = pathToFileURL(path.resolve('web/node_modules/playwright/index.mjs'));
const {chromium} = await import(playwrightUrl);
const spec = JSON.parse(await fs.readFile('configs/realism_checkpoints_s1_s6.json', 'utf8'));
const {width, height} = spec.benchmark_resolution;
const cameras = spec.checkpoints.S6.frames.map(({camera}) => ({...camera, width, height}));
const controls = opacityOffUrl
  ? [{name: 'control', url: controlUrl}, {name: 'camera-cell-opacity-off', url: opacityOffUrl}]
  : [
      {name: 'official', official: true},
      {name: 'scene', stage: 'scene'},
      {name: 'raster'},
      {name: 'raster-no-camera-stars', params: {enableCameraStars: false}},
      {name: 'raster-no-dust', obs: {enableDust: false}},
      {name: 'raster-no-scattering', obs: {volumetricScattering: 0}},
      {name: 'raster-clip-half', clipScale: 0.5},
      {name: 'raster-clip-double', clipScale: 2},
      {name: 'raster-no-camera-stars-no-dust', params: {enableCameraStars: false}, obs: {enableDust: false}},
    ];
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: [
    '--enable-unsafe-webgpu', '--enable-dawn-features=allow_unsafe_apis',
    '--use-angle=metal', '--ignore-gpu-blocklist', '--enable-gpu-rasterization',
    '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
    '--disable-backgrounding-occluded-windows', '--window-size=1920,1080',
  ],
});
try {
  const results = {};
  for (const control of controls) {
    const page = await browser.newPage({viewport: {width, height}, deviceScaleFactor: 1});
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    try {
      await page.goto(control.url ?? controlUrl, {waitUntil: 'networkidle'});
      await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer);
      results[control.name] = await page.evaluate(async ({control, cameras, preset}) => {
        const viewer = window.__galaxyViewer;
        viewer.setGuiVisible(false);
        viewer.setPreset(preset);
        viewer.setSurveyPreset('hst_true_halpha');
        viewer.setObs({viewSurveyMode: 'mode_a', presentMode: 1});
        for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
        if (control.official) {
          const sequence = await viewer.recordScriptedRafSequence(cameras, {
            warmupFrames: 2,
            measureContinuity: true,
          });
          return sequence.continuity;
        }
        if (control.params) viewer.setParams(control.params);
        if (control.obs) viewer.setObs(control.obs);
        const width = 256;
        const height = 144;
        const bandSize = width * height;
        const meanFluxSeries = [];
        const bandFluxSeries = [];
        const peakSeries = [];
        for (const camera of cameras) {
          const nearClip = camera.nearClip * (control.clipScale ?? 1);
          viewer.setCamera({...camera, nearClip});
          const planar = await viewer.renderSceneLinear({stage: control.stage ?? 'raster', width, height});
          if (planar.length !== 3 * bandSize) throw new Error('Incompatible linear readback size');
          const bands = [0, 0, 0];
          let sum = 0;
          let peak = 0;
          for (let p = 0; p < planar.length; p++) {
            const value = planar[p];
            if (!Number.isFinite(value)) throw new Error('Non-finite render sample');
            sum += value;
            bands[Math.floor(p / bandSize)] += value / bandSize;
            peak = Math.max(peak, value);
          }
          if (peak <= 0) throw new Error('Empty linear readback');
          meanFluxSeries.push(sum / planar.length);
          bandFluxSeries.push(bands);
          peakSeries.push(peak);
        }
        return {meanFluxSeries, bandFluxSeries, peakSeries};
      }, {control, cameras, preset: spec.default_reference_preset});
      if (errors.length) throw new Error(errors.join('\n'));
      await fs.writeFile(outputPath, JSON.stringify(results, null, 2));
      console.log(control.name, results[control.name].meanFluxSeries.length);
    } finally {
      await page.close();
    }
  }
} finally {
  await browser.close();
}
