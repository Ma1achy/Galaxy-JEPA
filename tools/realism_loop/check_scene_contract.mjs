import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createRequire } from 'node:module';
const { chromium } = createRequire(process.cwd() + '/web/package.json')('@playwright/test');
const cfg = JSON.parse(fs.readFileSync('configs/realism_checkpoints_s1_s6.json','utf8'));
const camera = cfg.checkpoints.S2.views.find(v => v.id==='s2_faceon_incl22').camera;
const browser = await chromium.launch({channel:'chrome',headless:true,
  args:['--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist']});
try {
  const page = await browser.newPage({viewport:{width:960,height:540}});
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', msg => {if(msg.type()==='error' && /shader|WebGPU|device.lost/i.test(msg.text())) errors.push(msg.text());});
  await page.goto(process.argv[2] ?? 'http://127.0.0.1:5188/', {waitUntil:'networkidle'});
  await page.waitForFunction(() => Boolean(window.__galaxyViewer?.applySceneConditioning));
  const report = await page.evaluate(async (camera) => {
    const v = window.__galaxyViewer;
    v.setGuiVisible(false);
    v.setPreset('spiral');
    v.setObs({enableDeepField:true,deepFieldDensity:.7,enableMilkyWayStars:false,distanceMpc:100,redshiftZ:.023});
    const shape = {width:960,height:540};
    const mono = {...shape,bandIds:['galex.fuv','galex.fuv','galex.fuv']};
    const mixed = {...shape,bandIds:['sdss.g','galex.fuv','jwst.miri.f770w']};
    v.setCamera(camera);
    for (let i = 0; i < 4; i++) await v.renderSceneLinearB64(mixed);
    const first = await v.renderSceneLinearB64(mixed);
    const full = await v.renderSceneLinearB64({...mixed,stage:'scene'});
    const only = await v.renderSceneLinearB64({...mixed,stage:'raster'});
    const monoOnly = await v.renderSceneLinearB64({...mono,stage:'raster'});
    const monoPixels = new Float32Array(Uint8Array.from(atob(monoOnly.b64),ch => ch.charCodeAt(0)).buffer);
    const pixels = shape.width * shape.height;
    const rasterMonoEqual = monoPixels.subarray(0,pixels).every((x,i) => x === monoPixels[i+pixels] && x === monoPixels[i+2*pixels]);
    const initial = JSON.parse(JSON.stringify(v.getState()));
    v.applySceneConditioning({version:1,intrinsic:{}});
    for (let i = 0; i < 2; i++) await v.renderSceneLinearB64({...mixed,stage:'raster'});
    const noop = await v.renderSceneLinearB64({...mixed,stage:'raster'});
    let rejected = false;
    try {v.applySceneConditioning({version:1,intrinsic:{dust:.3,seed:1}});} catch {rejected = true;}
    const afterRejected = JSON.parse(JSON.stringify(v.getState()));
    v.applySceneConditioning({version:1,intrinsic:{arms:4,dust:.6}});
    for (let i = 0; i < 2; i++) await v.renderSceneLinearB64({...mixed,stage:'raster'});
    const changed = await v.renderSceneLinearB64({...mixed,stage:'raster'});
    const replay = await v.renderSceneLinearB64({...mixed,stage:'raster'});
    const actual = v.getState();
    return {shape:only.shape, defaultUnchanged:first.b64===full.b64, skySeparated:only.b64!==full.b64,
      rasterMonoEqual, noOpExact:only.b64===noop.b64, invalidAtomic:rejected && initial.params.dust===afterRejected.params.dust,
      modelChangesImage:only.b64!==changed.b64, replayExact:changed.b64===replay.b64,
      statesSeparated:initial.params.seed===actual.params.seed && JSON.stringify(initial.obs)===JSON.stringify(actual.obs)
        && JSON.stringify(initial.camera)===JSON.stringify(actual.camera),
      applied:actual.params.arms===4 && actual.params.dust===.6};
  }, camera);
  console.log(JSON.stringify({report,errors},null,2));
  assert.deepEqual(errors, []);
  assert.deepEqual(report.shape,[3,540,960]);
  for (const [key,value] of Object.entries(report)) if (key !== 'shape') assert.equal(value, true, key);
  console.log(JSON.stringify(report,null,2));
} finally {
  await browser.close();
}
