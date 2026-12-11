import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
const spec = JSON.parse(fs.readFileSync(new URL('./spec.json', import.meta.url), 'utf8'));
const destination = process.argv[2];
if (!destination) throw new Error('Usage: node stage-ablation.mjs OUTPUT [VIEWER_URL]');
const from = path.resolve(destination);
fs.mkdirSync(from, { recursive: true });
const viewerUrl = process.argv[3] ?? spec.url;
const require = createRequire(path.resolve('web/package.json'));
const { chromium } = require('@playwright/test');
const browser = await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
try {
  const page = await browser.newPage({viewport:{width:960,height:540}});
  await page.goto(viewerUrl,{waitUntil:'networkidle'});
  await page.waitForFunction(() => Boolean(window.__galaxyViewer && window.__galaxyRenderer));
  const setup = await page.evaluate(async () => {
    const viewer = window.__galaxyViewer;
    viewer.setPreset('spiral');
    viewer.setSurveyPreset('hst_true_halpha');
    viewer.setGuiVisible(false);
    viewer.setContinuousRender(false);
    await window.__galaxyRenderer.waitForGpuIdle();
    const { params, obs } = viewer.getState();
    return { params:{...params}, obs:{...obs} };
  });
  const metadata = {setup, width:960, height:540, results:[]};
  const jobs = [...spec.jobs,{...spec.jobs[0],view_id:'return_external'}];
  for (const {view_id,camera} of jobs) {
    for (const enableDust of [true,false]) {
      const result = await page.evaluate(async ({camera,enableDust}) => {
        const viewer = window.__galaxyViewer;
        viewer.setCameraMode(camera.mode);
        viewer.setCamera({...camera,width:960,height:540});
        viewer.setObs({enableDust});
        await window.__galaxyRenderer.waitForGpuIdle();
        const output = {};
        for (const stage of ['raster','scene']) {
          output[stage] = await viewer.renderSceneLinearB64({width:960,height:540,stage});
        }
        return {params:{...viewer.getState().params},output};
      }, {camera,enableDust});
      assert.deepEqual(result.params,setup.params);
      for (const [stage,{shape,b64}] of Object.entries(result.output)) {
        const name = `${view_id}-${enableDust ? 'dust' : 'clear'}-${stage}.f32`;
        const bytes=Buffer.from(b64,'base64');
        assert.equal(bytes.length,shape.reduce((a,b)=>a*b,4));
        fs.writeFileSync(path.join(from,name),bytes);
        metadata.results.push({view_id,enableDust,stage,shape,name});
      }
    }
  }
  fs.writeFileSync(path.join(from,'ablation.json'),JSON.stringify(metadata,null,2)+'\n');
} finally { await browser.close(); }
