import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';

const dir = fileURLToPath(new URL('.', import.meta.url));
const { chromium } = createRequire(dir + 'control/web/package.json')('@playwright/test');
const sha256 = data => createHash('sha256').update(data).digest('hex');
const browser = await chromium.launch({channel: 'chrome', headless: true, args: [
  '--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist',
]});
const output = {};
try {
  for (const [branch, port] of [['control', 5302], ['candidate', 5303]]) {
    const page = await browser.newPage({ viewport: { width: 960, height: 540 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto('http://127.0.0.1:' + port + '/');
    await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer);
    for (const preset of ['elliptical', 'spiral', 'edge_on']) {
      await page.evaluate(preset => {
        const view = window.__galaxyViewer;
        view.setGuiVisible(false);
        view.setContinuousRender(false);
        view.setPreset(preset);
        view.setObs({ autoExposure: false, viewSurveyMode: 'mode_a', enableDetectorNoise: false });
      }, preset);
      await page.evaluate(async () => {
        const { PhotometricGalaxyRenderer } = await import('/src/photometric/renderer.ts');
        const surface = document.createElement('canvas');
        surface.width = 960;
        surface.height = 540;
        const renderer = new PhotometricGalaxyRenderer(surface);
        assertWebGpu(await renderer.init());
        window.exp0102 = { renderer, surface };
        function assertWebGpu(backend) {
          if (backend !== 'webgpu') throw new Error('WebGPU required');
        }
      });
      for (const [label, value] of [
        ['preset', null], ['nominal', 0.55], ['zero', 0], ['low', 0.25],
        ['return', 0.55], ['unset', 'unset'],
      ]) {
        const capture = await page.evaluate(async value => {
          const { renderer, surface } = window.exp0102;
          const view = window.__galaxyViewer;
          const { params, camera, obs } = view.getState();
          const configured = value === null ? params : {
            ...params, sbfStrength: value === 'unset' ? undefined : value,
          };
          const snap = { ...camera, width: 960, height: 540 };
          for (let i = 0; i < 3; i++) {
            renderer.render(configured, snap, obs);
            await renderer.device.queue.onSubmittedWorkDone();
          }
          const display = surface.toDataURL('image/png');
          const linear = await renderer.renderSceneLinearReadback(configured, snap, obs, 'scene');
          const bytes = new Uint8Array(linear.buffer, linear.byteOffset, linear.byteLength);
          let binary = '';
          for (let i = 0; i < bytes.length; i += 0x8000) {
            binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
          }
          return { display, count: linear.length, linear: btoa(binary) };
        }, value);
        const data = Buffer.from(capture.display.split(',')[1], 'base64');
        const path = dir + branch + '-' + preset + '-' + label + '.png';
        await writeFile(path, data);
        assert.equal(capture.count, 3 * 540 * 960);
        const item = {
          png: sha256(data), linear: sha256(Buffer.from(capture.linear, 'base64')),
        };
        output[branch + '-' + preset + '-' + label] = item;
        console.log(branch, preset, label, item);
      }
    }
    assert.deepEqual(errors, []);
    await page.close();
  }
} finally {
  await browser.close();
}
await writeFile(dir + 'captures.json', JSON.stringify(output, null, 2) + '\n');
