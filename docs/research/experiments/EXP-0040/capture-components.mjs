import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const spec = JSON.parse(fs.readFileSync(new URL('./spec.json', import.meta.url), 'utf8'));
const [destination, url = spec.url] = process.argv.slice(2);
if (!destination) throw new Error('Usage: node experiment/capture-components.mjs OUTPUT [VIEWER_URL]');
fs.mkdirSync(destination, { recursive: true });
const require = createRequire(new URL('../web/package.json', import.meta.url));
const { chromium } = require('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome', headless: true, args: [
    '--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist',
    '--enable-gpu-rasterization',
  ],
});

const width = 960;
const height = 540;
const groups = [
  'full', 'compact_stellar', 'diffuse_stellar', 'material', 'inscatter',
  'diffuse_before_foreground', 'diffuse_weighted_foreground_tau_v', 'admission_rescue',
];
try {
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', msg => {
    if (msg.type() === 'error' && /shader|WebGPU|device.lost/i.test(msg.text())) {
      errors.push(msg.text());
    }
  });
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__galaxyViewer && window.__galaxyRenderer));
  const setup = await page.evaluate(async () => {
    const viewer = window.__galaxyViewer;
    viewer.setPreset('spiral');
    viewer.setSurveyPreset('hst_true_halpha');
    viewer.setGuiVisible(false);
    viewer.setContinuousRender(false);
    await window.__galaxyRenderer.waitForGpuIdle();
    const { params, obs } = viewer.getState();
    const { compileBandLut } = await import('/src/photometric/spectra.ts');
    const kExt = compileBandLut({ ...obs, presentMode: 2, viewSurveyMode: 'mode_a' }).kExt;
    return { params: { ...params }, obs: { ...obs }, kExt: Array.from(kExt, Math.fround) };
  });
  assert.equal(setup.params.seed, 628);
  const sites = new Set(['s5_towards_galactic_centre', 's5_along_spiral_arm_plane']);
  const jobs = spec.jobs.filter(job => sites.has(job.view_id));
  assert.equal(jobs.length, sites.size);
  const manifest = { version: 1, width, height, groups, setup, results: [] };
  for (const { view_id, camera } of jobs) {
    for (const enableDust of [true, false]) {
      const data = await page.evaluate(async ({ camera, width, height, enableDust }) => {
        const viewer = window.__galaxyViewer;
        viewer.setCameraMode(camera.mode);
        viewer.setCamera({ ...camera, width, height });
        viewer.setObs({ enableDust });
        await window.__galaxyRenderer.waitForGpuIdle();
        const capture = stage => viewer.renderSceneLinearB64({ width, height, stage });
        const before = await capture('raster');
        const components = await capture('raster-components');
        const openRay = await capture('raster-components-open-ray');
        const after = await capture('raster');
        return { params: { ...viewer.getState().params }, before, components, openRay, after };
      }, { camera, width, height, enableDust });
      assert.deepEqual(data.params, setup.params);
      for (const key of ['before', 'components', 'openRay', 'after']) {
        const { shape, b64 } = data[key];
        const depth = key === 'components' || key === 'openRay' ? groups.length * 3 + 2 : 3;
        assert.deepEqual(shape, [depth, height, width]);
        const bytes = Buffer.from(b64, 'base64');
        assert.equal(bytes.length, shape.reduce((acc, size) => acc * size, 4));
        const filename = `${view_id}-${enableDust ? 'dust' : 'clear'}-${key}.f32`;
        fs.writeFileSync(path.join(destination, filename), bytes);
        manifest.results.push({ view_id, enableDust, key, shape, filename });
      }
    }
  }
  assert.deepEqual(errors, []);
  fs.writeFileSync(path.join(destination, 'ablation.json'), JSON.stringify(manifest, null, 2) + '\n');
} finally {
  await browser.close();
}
