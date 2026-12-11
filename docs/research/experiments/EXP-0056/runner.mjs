import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

const base = path.dirname(new URL(import.meta.url).pathname);
const require = createRequire(path.join(base, 'control/web/package.json'));
const { chromium } = require('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--enable-gpu-rasterization'],
});
const scenarios = process.argv.slice(2);
try {
  for (const scenario of scenarios) {
    const spec = JSON.parse(fs.readFileSync(path.join(base, scenario + '.json'), 'utf8'));
    const context = await browser.newContext({viewport: {width: 1920, height: 1080}, deviceScaleFactor: 1});
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    page.on('console', message => {
      if (message.type() === 'error' && !message.text().includes('404')) errors.push(message.text());
    });
    const timing = [];
    await page.goto(spec.url, {waitUntil: 'networkidle'});
    await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer, {timeout: 20000});

    for (const job of spec.jobs) {
      const native = await page.evaluate(async j => {
        const viewer = window.__galaxyViewer;
        const renderer = window.__galaxyRenderer;
        viewer.setGuiVisible(false);
        viewer.setPreset('spiral');
        viewer.setParams({seed: j.seed});
        viewer.setSurveyPreset('hst_true_halpha');
        viewer.setObs({distanceMpc: 100.0, redshiftZ: .023, viewSurveyMode: 'mode_a', autoExposure: false, presentMode: 1});
        await Promise.resolve(renderer.waitForGpuIdle());
        viewer.setCameraMode(j.camera.mode);
        for (let k = 0; k < 9; ++k) {
          viewer.setCamera(j.camera);
          await Promise.resolve(renderer.waitForGpuIdle());
          await new Promise(resolve => requestAnimationFrame(resolve));
        }
        await Promise.resolve(renderer.waitForGpuIdle());
        viewer.setCamera(j.camera);
        const rendered = await new Promise(resolve => {
          requestAnimationFrame(() => resolve(document.getElementById('galaxy-canvas').toDataURL('image/png')));
        });
        if (j.view.startsWith('628_')) {
          const measured = await viewer.benchmarkCameraSequence(Array(10).fill(j.camera), {warmupFrames: 4});
          return {rendered, timings: measured.samples ?? measured.frames ?? measured};
        }
        return {rendered};
      }, job);
      fs.writeFileSync(path.resolve(base, job.pngOutPath), Buffer.from(native.rendered.split(',')[1], 'base64'));
      timing.push({view: job.view, timings: native.timings});
      const linear = await page.evaluate(async j => {
        const viewer = window.__galaxyViewer;
        viewer.setCameraMode(j.camera.mode);
        viewer.setCamera(j.camera);
        return viewer.renderSceneLinearB64({width: 1920, height: 1080, stage: 'raster'});
      }, job);
      if (linear.shape.join() !== '3,1080,1920') throw new Error(JSON.stringify(linear.shape));
      fs.writeFileSync(path.resolve(base, job.pngOutPath.replace('.png', '.f32')), Buffer.from(linear.b64, 'base64'));
      console.log(scenario, job.view, fs.statSync(path.resolve(base, job.pngOutPath)).size);
    }
    fs.writeFileSync(path.join(base, scenario, 'timing.json'), JSON.stringify({timing, errors}, null, 2));
    await context.close();
    if (errors.length) throw new Error(errors.join('\n'));
  }
} finally {
  await browser.close();
}
