import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { bands, fixtures, size, variants } from './fixture.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));
if (process.argv.includes('--plan')) {
  console.log(JSON.stringify({ bands, size, fixtures }, null, 2));
  process.exit(0);
}
const [stockUrl, candidateUrl, out] = process.argv.slice(2);
if (!out || ![stockUrl, candidateUrl].every(url => /^http:\/\/127\.0\.0\.1:\d+\/$/.test(url))) {
  throw Error('Pass stock and candidate loopback URLs and a fresh output directory.');
}
fs.mkdirSync(out, { recursive: false });
const { chromium } = createRequire(import.meta.url)('./stock/web/node_modules/@playwright/test');
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: [
  '--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--enable-gpu-rasterization',
] });
const urls = { stock: stockUrl, candidate: candidateUrl };
const log = { browser: browser.version(), size, bands, captures: [], errors: [] };
const save = () => fs.writeFileSync(path.join(out, 'capture.json'), JSON.stringify(log, null, 2) + '\n');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

try {
  for (const fixture of fixtures) {
    for (const variant of fixture.timeOrder === 'forward' ? variants : [...variants].reverse()) {
      const context = await browser.newContext({ viewport: {width:size, height:size}, deviceScaleFactor:1 });
      try {
        // The app installs its RAF loop at the end of async boot. Capture production readback only.
        await context.addInitScript(() => {
          window.__exp0257Raf = 0;
          window.requestAnimationFrame = () => ++window.__exp0257Raf;
          window.cancelAnimationFrame = () => {};
        });
        const page = await context.newPage();
        page.on('pageerror', error => log.errors.push({ variant, scene: fixture.id, message: String(error) }));
        page.on('console', msg => {
          if (msg.type() === 'error' && !msg.location().url.endsWith('/favicon.ico')) {
            log.errors.push({ variant, scene: fixture.id, message: msg.text() });
          }
        });
        await page.goto(urls[variant], { waitUntil:'networkidle' });
        // RAF is paused before boot, so poll with a timer.
        await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer?.device,
          null, { polling: 50, timeout: 60000 });
        const pinned = await page.evaluate(({ fixture, bands, size }) => {
          const v = window.__galaxyViewer;
          const r = window.__galaxyRenderer;
          v.setContinuousRender(false);
          v.setGuiVisible(false);
          v.setPreset(fixture.id);
          v.setParams({ nFgStars:0, mTime:0 });
          v.setCamera({ ...fixture.cam, width:size, height:size, mode:'orbit',
            panGal:[0,0,0], winding:1, baseScale256:36, persp:0, autoPersp:false });
          v.setObs({ distanceMpc:22, redshiftZ:0, autoExposure:false, presentMode:2,
            artefactMode:'none', viewSurveyMode:'mode_a', enableLensing:false,
            volumetricScattering:0, godRayStrength:0, telescopeOptics:'off', bandIds:bands, surveyPreset:'custom_bands' });
          const {params, obs, camera} = v.getState();
          return {
            params, obs, camera, gpu: r.device.adapterInfo, format:r.format, rafRequests:window.__exp0257Raf,
          };
        }, { fixture, bands, size });
        assert.equal(pinned.params.seed, fixture.seed);
        assert.equal(pinned.params.mergerActive, true);
        assert.ok(pinned.rafRequests >= 1);
        const matching = log.captures.find(c => c.scene === fixture.id);
        if (matching) {
          for (const key of ['params','obs','camera','format']) assert.deepEqual(pinned[key], matching.pinned[key]);
        }
        const record = { scene:fixture.id, variant, pinned, samples:[] };
        log.captures.push(record);
        for (const sample of fixture.sequence) {
          const capture = await page.evaluate(async ({sample, bands, size}) => {
            const v = window.__galaxyViewer;
            const r = window.__galaxyRenderer;
            v.setParams({ mTime:sample.time });
            const { shape, b64 } = await v.renderSceneLinearB64({
              width:size, height:size, stage:'raster', geometryPolicy:'literal',
              bandIds:bands, bandWavelengthsUm:[.8057,.6567,.53237],
            });
            const data = r.currentData;
            const dev = r.device;
            const tiles = Math.ceil(size / 16) ** 2;
            const rb = dev.createBuffer({size:12*tiles, usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
            let pressure;
            const digest = async bytes => [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
              .map(v => v.toString(16).padStart(2, '0')).join('');
            try {
              const enc = dev.createCommandEncoder();
              enc.copyBufferToBuffer(r.tileCountsBuf,0,rb,0,8*tiles);
              enc.copyBufferToBuffer(r.tileCapsBuf,0,rb,8*tiles,4*tiles);
              dev.queue.submit([enc.finish()]);
              await rb.mapAsync(GPUMapMode.READ);
              const mapped = rb.getMappedRange();
              const raw = new Uint32Array(mapped,0,2*tiles);
              const caps = new Uint32Array(mapped,8*tiles,tiles);
              let overDemandTiles = 0, maxDemand = 0;
              for (let t=0;t<tiles;t++) {
                const demand = raw[2*t] + raw[2*t+1];
                // The sort pass packs the accepted count above the allocation cap.
                if (demand > (caps[t] & 0x1fff)) overDemandTiles++;
                maxDemand = Math.max(demand, maxDemand);
              }
              pressure = { overDemandTiles, maxDemand, pressureHash:await digest(mapped) };
              rb.unmap();
            } finally { rb.destroy(); }
            const { params, lastTelemetry } = v.getState();
            return { shape, b64, pressure, time:params.mTime, macroCount:data.count,
              macroHash:await digest(data.splats), residualHash:await digest(data.residuals),
              baseStarCount:r.currentBaseStarCount, rAF:window.__exp0257Raf, liveFrames:lastTelemetry !== null,
              anchorCount:data.structureCtx.anchors.length };
          }, { sample, bands, size });
          assert.equal(capture.time, sample.time);
          assert.deepEqual(capture.shape, [3,size,size]);
          assert.ok(capture.rAF >= pinned.rafRequests);
          assert.equal(capture.liveFrames,false);
          const pixels = Buffer.from(capture.b64, 'base64');
          delete capture.b64;
          assert.equal(pixels.length, 12*size*size);
          const file = [fixture.id,variant,sample.id].join('_') + '.f32';
          fs.writeFileSync(path.join(out,file),pixels);
          record.samples.push({ ...sample, ...capture, file, sha256:sha(pixels) });
          save();
          console.log(variant,fixture.id,sample.id,capture.pressure.overDemandTiles);
          if (log.errors.length) throw Error(JSON.stringify(log.errors));
        }
      } finally { await context.close(); }
    }
  }
} finally {
  save();
  await browser.close();
}
