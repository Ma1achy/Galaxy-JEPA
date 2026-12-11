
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
      v.setParams({ seed: j.seed });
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
