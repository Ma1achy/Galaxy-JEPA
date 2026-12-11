import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(base, 'control/web/package.json'));
const { chromium } = require('@playwright/test');
const specBytes = fs.readFileSync(path.join(base, 'checkpoints.json'));
const spec = JSON.parse(specBytes);
const s4Ids = new Set(['s4_hii_starforming_complex', 's4_concave_dust_filament']);
const variants = [
  ...spec.checkpoints.S4.views.filter(view => s4Ids.has(view.id)),
  ...spec.checkpoints.S5.views,
];
const w = 1920;
const h = 1080;
const seed = 628;
const url = process.argv[2] ?? 'http://127.0.0.1:5226';
const output = process.argv[3] ?? path.join(base, 'results');
fs.mkdirSync(output, { recursive: true });
const browser = await chromium.launch({
  channel: 'chrome',
  headless: true,
  args: ['--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization'],
});
try {
  const page = await browser.newPage({ viewport:{width:w,height:h}, deviceScaleFactor:1 });
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', message => {
    if (message.type() === 'error' && !message.text().includes('404')) errors.push(message.text());
  });
  await page.goto(url, {waitUntil:'networkidle'});
  await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer);
  const report = { resolution:[w,h], browser:browser.version(), seed, tests:[], errors,
    checkpointSha256:crypto.createHash('sha256').update(specBytes).digest('hex'),
    semantics:'Native presentMode=1. All raw copies are encoded only in distinct untimed frames after timestamp collection.' };
  for (const view of variants) {
    const measured = await page.evaluate(async ({camera, seed, w, h}) => {
      const viewer = window.__galaxyViewer;
      const renderer = window.__galaxyRenderer;
      viewer.setContinuousRender(false);
      viewer.setGuiVisible(false);
      viewer.setPreset('spiral');
      viewer.setParams({seed});
      viewer.setSurveyPreset('hst_true_halpha');
      viewer.setObs({
        distanceMpc:100.0, redshiftZ:.023, viewSurveyMode:'mode_a', autoExposure:false, presentMode:1,
      });
      viewer.setCameraMode(camera.mode);
      viewer.setCamera(camera);

      return viewer.withDiagnosticRafPaused(async () => {
        const {params, obs} = viewer.getState();
        if (params.seed !== seed || obs.presentMode !== 1 || obs.autoExposure) throw Error('Unexpected active scene');
        const cam = {...camera,width:w,height:h};
        const before = await renderer.benchmarkCameraSequence(params, Array(12).fill(cam), obs, {warmupFrames:8});
        const device = renderer.device;
        const tx = Math.ceil(w/16);
        const ty = Math.ceil(h/16);
        const tiles = tx*ty;
        const bufSize = 12*tiles;
        const transSize = 16*w*h;
        function base64(bytes) {
          const parts=[];
          for (let offset=0; offset<bytes.length; offset+=0x8000) {
            parts.push(String.fromCharCode(...bytes.subarray(offset,offset+0x8000)));
          }
          return btoa(parts.join(''));
        }
        const staging = device.createBuffer({size:bufSize+transSize,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const target = device.createTexture({size:[w,h,1],format:renderer.format,usage:GPUTextureUsage.RENDER_ATTACHMENT});
        const samples=[];
        try {
          const targetView=target.createView();
          for (let i=0;i<3;i++) {
            const {enc,activeSplatCount,tsMask}=renderer.encodeSingleDisplayFrame(params,cam,obs,targetView,false,false,false);
            if(tsMask!==0) throw Error('Unexpected timestamps in diagnostic frame');
            enc.copyBufferToBuffer(renderer.tileCountsBuf,0,staging,0,8*tiles);
            enc.copyBufferToBuffer(renderer.tileCapsBuf,0,staging,8*tiles,4*tiles);
            enc.copyBufferToBuffer(renderer.fgTransBuf,0,staging,bufSize,transSize);
            device.queue.submit([enc.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const raw=staging.getMappedRange();
            const countsAndCaps=base64(new Uint8Array(raw,0,bufSize));
            const trans=new Float32Array(raw,bufSize,4*w*h);
            const overdraw=new Uint32Array(tiles);
            let maxPixelOverdraw=0;
            for (let y=0; y<h; y++) {
              for (let x=0; x<w; x++) {
                const o=trans[4*(y*w+x)+3];
                if (!Number.isInteger(o)||o<0||o>4096) throw Error('Unexpected foreground overdraw field');
                overdraw[(y>>4)*tx+(x>>4)]+=o;
                maxPixelOverdraw=Math.max(maxPixelOverdraw,o);
              }
            }
            const overdrawTileSums=base64(new Uint8Array(overdraw.buffer));
            staging.unmap();
            samples.push({activeSplatCount,countsAndCaps,overdrawTileSums,maxPixelOverdraw});
          }
        } finally {
          staging.destroy();
          target.destroy();
        }
        await renderer.waitForGpuIdle();
        return {camera:cam,obs,params,tx,ty,maxTilePairs:renderer.maxTilePairs,
                adapter:renderer.getAdapterInfo?.()??null, timing:before.frames, samples};
      });
    }, {camera:view.camera,seed,w,h});
    assert.equal(measured.timing.length,12);
    for (const timing of measured.timing) {
      assert.ok(timing.gpu?.subpasses?.rasterTilesMs>0,'Missing actual GPU timestamps');
    }
    for (let i=0; i<measured.samples.length; i++) {
      const sample=measured.samples[i];
      for (const [field, suffix, expected] of [
        ['countsAndCaps','tile-u32','12'],['overdrawTileSums','overdraw-u32','4'],
      ]) {
        const buffer=Buffer.from(sample[field],'base64');
        assert.equal(buffer.length, Number(expected)*measured.tx*measured.ty);
        const filename=`${view.id}.${i}.${suffix}.bin`;
        fs.writeFileSync(path.join(output,filename),buffer);
        sample[field]={filename,sha256:crypto.createHash('sha256').update(buffer).digest('hex')};
      }
    }
    report.tests.push({id:view.id,...measured});
    fs.writeFileSync(path.join(output,'raw.json'),JSON.stringify(report,null,2)+'\n');
    console.log(view.id, measured.timing.length, measured.samples.length);
    if (errors.length) throw Error(errors.join('\n'));
  }
} finally {
  await browser.close();
}
