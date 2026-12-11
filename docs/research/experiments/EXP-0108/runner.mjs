import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base = path.dirname(fileURLToPath(import.meta.url));
const reference = JSON.parse(fs.readFileSync(path.join(base,'reference-manifest.json')));
const archive = JSON.parse(fs.readFileSync(path.join(base,'exp0103-reference.json')));
const profileArchive = JSON.parse(fs.readFileSync(path.join(base,'exp0107-reference.json')));
const selection = JSON.parse(fs.readFileSync(path.join(base,'selection.json')));
const slots = selection.slots.map(item=>item.slot);
const rootReference = JSON.parse(fs.readFileSync(path.join(base,'root-reference.json')));
const { chromium } = createRequire(path.join(base,'probe/web/package.json'))('@playwright/test');
const browser = await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const {side,camera,filters,sceneArcsecPerHr,scenePixelArcsec} = reference;
const summary = {side,camera,filters,sceneArcsecPerHr,scenePixelArcsec,captures:{}};
const sha = bytes => createHash('sha256').update(bytes).digest('hex');

try {
  const context = await browser.newContext({viewport:{width:side,height:side},deviceScaleFactor:1});
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error=>errors.push(String(error)));
  page.on('console', msg=>{
    if(msg.type()==='error') {
      const url=msg.location().url;
      if(!url.endsWith('/favicon.ico'))errors.push({url,message:msg.text()});
    }
  });
  await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer && window.__galaxyRenderer);
  for (const seed of [selection.seed]) {
    summary.captures[seed]={};
    let constantProjection;
    for (const [id,mode] of [
      ['control',0],['without-base',2],['without-base-young',6],
      ...slots.flatMap(slot=>[
        ['restore-root-'+slot,6 | (slot << 4)],
        ['no-trans-root-'+slot,6 | (slot << 4) | (1 << 18)],
        ['no-gran-root-'+slot,6 | (slot << 4) | (1 << 19)],
        ['no-both-root-'+slot,6 | (slot << 4) | (3 << 18)],
      ]),
      ['masked-restore',6],['restore',0],
    ]) {
      const result = await page.evaluate(async ({seed,camera,filters,mode,slots})=>{
        const v=window.__galaxyViewer;
        window.__exp0108Mode = mode;
        v.setGuiVisible(false);
        v.setContinuousRender(false);
        v.setPreset('spiral');
        v.setParams({seed,nFgStars:0});
        v.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
        v.setCameraMode('orbit');
        v.setCamera(camera);
        const r = await v.renderSceneLinearB64({
          width:camera.width,height:camera.height,stage:'raster',bandIds:filters,
          bandWavelengthsUm:[.6567,.6567,.8057],
        });
        const witness = window.__exp0108Witness;
        const rootDigest = await crypto.subtle.digest('SHA-256',witness.rootValues);
        const rootSha256 = Array.from(new Uint8Array(rootDigest), x=>x.toString(16).padStart(2,'0')).join('');
        const renderer = window.__galaxyRenderer;
        const device = renderer.device;
        const projected = renderer.projPrimsBuf;
        const strideBytes = 20 * 4;
        const rb = device.createBuffer({size:slots.length * strideBytes,
          usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const encoder = device.createCommandEncoder();
        for (const [index, slot] of slots.entries()) {
          encoder.copyBufferToBuffer(projected, slot * strideBytes, rb, index * strideBytes, strideBytes);
        }
        device.queue.submit([encoder.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(rb.getMappedRange());
        const projectedWords = Object.fromEntries(slots.map((slot,index)=>
          [slot,Array.from(words.subarray(index*20,(index+1)*20))]));
        rb.unmap();
        rb.destroy();
        return {...r,slots:witness.slots,rootSha256,projectedWords};
      },{seed,camera,filters,mode,slots});
      assert.equal(result.shape.join(),`3,${side},${side}`);
      assert.equal(result.rootSha256,rootReference.expected_root_sha256_by_seed[seed]);
      assert.equal(result.slots.base,26000);
      assert.equal(result.slots.macro,8951);
      assert.equal(result.slots.activeTotalSlots,result.slots.macroAndLodSlots+26000);
      const bytes=Buffer.from(result.b64,'base64');
      const digest=sha(bytes);
      // Instrumentation is admissible only if both controls match the prior renderer bytes.
      fs.writeFileSync(path.join(base,`${id}-${seed}.f32`),bytes);
      if(mode===0)assert.equal(digest,reference.captures.control[seed]);
      if(mode===2)assert.equal(digest,archive.captures[seed]['without-base'].sha256);
      if(mode===6)assert.equal(digest,archive.captures[seed]['without-base-young'].sha256);
      if(id.startsWith('restore-root-'))assert.equal(digest,profileArchive.captures[seed][id].sha256);
      constantProjection ??= profileArchive.projectedWords;
      assert.deepEqual(result.projectedWords,constantProjection);
      summary.captures[seed][id]={sha256:digest,mode,slots:result.slots,rootSha256:result.rootSha256};
      summary.projectedWords=constantProjection;
      console.log(seed,id,digest);
    }
  }
  assert.deepEqual(errors,[]);
  await context.close();
} finally {
  await browser.close();
}
fs.writeFileSync(path.join(base,'output-manifest.json'),JSON.stringify(summary,null,2)+'\n');
