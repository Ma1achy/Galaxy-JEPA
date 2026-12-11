import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base = path.dirname(fileURLToPath(import.meta.url));
const reference = JSON.parse(fs.readFileSync(path.join(base,'reference-manifest.json')));
const baseReference = JSON.parse(fs.readFileSync(path.join(base,'base-reference.json')));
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
  for (const seed of [628,7,941]) {
    summary.captures[seed]={};
    for (const [id,mode] of [
      ['control',0],['without-base',2],['without-base-young',6],['without-base-hii',10],
      ['without-base-young-hii',14],['restore',0],
    ]) {
      const result = await page.evaluate(async ({seed,camera,filters,mode})=>{
        const v=window.__galaxyViewer;
        window.__exp0103Mode = mode;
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
        const witness = window.__exp0103Witness;
        const rootDigest = await crypto.subtle.digest('SHA-256',witness.rootValues);
        const rootSha256 = Array.from(new Uint8Array(rootDigest), x=>x.toString(16).padStart(2,'0')).join('');
        return {...r,slots:witness.slots,rootSha256};
      },{seed,camera,filters,mode});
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
      if(mode===2)assert.equal(digest,baseReference.captures[seed].without.sha256);
      summary.captures[seed][id]={sha256:digest,slots:result.slots,rootSha256:result.rootSha256};
      console.log(seed,id,digest);
    }
  }
  assert.deepEqual(errors,[]);
  await context.close();
} finally {
  await browser.close();
}
fs.writeFileSync(path.join(base,'output-manifest.json'),JSON.stringify(summary,null,2)+'\n');
