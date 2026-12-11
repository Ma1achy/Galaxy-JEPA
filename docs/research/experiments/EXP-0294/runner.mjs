import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const fixture=JSON.parse(fs.readFileSync(path.join(root,'fixture.json')));
const archive=JSON.parse(fs.readFileSync(path.join(root,'evidence/archived-render-state.json'))).stable_hashes;
const expected=JSON.parse(fs.readFileSync(path.join(root,'cpu-results.json'))).results;
const sequence=[['off',undefined,0],['combined','all',0],['dust-only','dust',0],
  ['dust-only-repeat','dust',0],['combined-repeat','all',0],['restore',undefined,0],
  ['active-off',undefined,10],['active-on','all',10]].map(([tag,mode,time])=>({tag,mode,time}));
if(process.argv.includes('--plan')) {
  console.log(JSON.stringify({sequence,fixture:fixture.scene,bands:fixture.bands,size:fixture.size},null,2));
  process.exit(0);
}
const [url,out]=process.argv.slice(2);
if (!out||!/^http:\/\/127\.0\.0\.1:\d+\/$/.test(url))throw Error('Expected loopback URL and new output folder.');
fs.mkdirSync(out);
const {chromium}=createRequire(import.meta.url)('./web/node_modules/@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={browser:browser.version(), fixture:fixture.scene,bands:fixture.bands,size:fixture.size,frames:[],errors:[],runnerComplete:false};
const sha=x=>createHash('sha256').update(x).digest('hex');
const save=()=>fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(report,null,2)+'\n');
let allGates=false;
try {
  const ctx=await browser.newContext({viewport:{width:fixture.size,height:fixture.size},deviceScaleFactor:1});
  await ctx.addInitScript(()=>{
    let callbacks=0;
    window.requestAnimationFrame=()=>++callbacks;
    window.cancelAnimationFrame=()=>{};
  });
  const page=await ctx.newPage();
  page.on('pageerror',e=>report.errors.push(String(e)));
  page.on('console',m=>{
    if(m.type()==='error'&&!m.location().url.endsWith('/favicon.ico'))report.errors.push(m.text());
  });
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device,null,{polling:50,timeout:60000});
  await page.evaluate(({scene,pinned})=>{
    const v=window.__galaxyViewer;
    v.setContinuousRender(false);v.setGuiVisible(false);
    v.setPreset(scene);v.setParams(pinned.params);v.setCamera(pinned.camera);v.setObs(pinned.obs);
  },fixture);
  for(const sample of sequence) {
    const data=await page.evaluate(async ({sample,size,bands})=>{
      const v=window.__galaxyViewer,r=window.__galaxyRenderer,d=r.device;
      v.setParams({ mTime:sample.time, diagnosticMergerGasSheet:sample.mode });
      const pixel=await v.renderSceneLinearB64({
        width:size,height:size,stage:'raster',geometryPolicy:'literal',
        bandIds:bands,bandWavelengthsUm:[.8057,.6567,.53237],
      });
      const tiles=(size/16)**2;
      const rb=d.createBuffer({size:20*tiles,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const enc=d.createCommandEncoder();
      enc.copyBufferToBuffer(r.tileCountsBuf,0,rb,0,8*tiles);
      enc.copyBufferToBuffer(r.tileCapsBuf,0,rb,8*tiles,4*tiles);
      enc.copyBufferToBuffer(r.tileCursorsBuf,0,rb,12*tiles,4*tiles);
      enc.copyBufferToBuffer(r.tileOffsetsBuf,0,rb,16*tiles,4*tiles);
      d.queue.submit([enc.finish()]);
      const digest=async bytes=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))]
        .map(x=>x.toString(16).padStart(2,'0')).join('');
      try {
        await rb.mapAsync(GPUMapMode.READ);
        const mapped=rb.getMappedRange();
        const pressure=[];
        const raw=new Uint32Array(mapped);
        for(let t=0;t<tiles;t++) {
          const cap=raw[2*tiles+t]&0x1fff,cursor=raw[3*tiles+t];
          if(cursor>cap)pressure.push(t);
          if((raw[2*tiles+t]>>>13)!==Math.min(cap,cursor))throw Error('Unexpected stock packed cap '+t);
        }
        const native=r.currentData;
        const state=v.getState();
        const params={...state.params};
        if(params.diagnosticMergerGasSheet===undefined) delete params.diagnosticMergerGasSheet;
        const result={...pixel,pressure,census:Array.from(raw),metaHash:await digest(mapped),
          macroHash:await digest(native.splats),residualHash:await digest(native.residuals),
          baseHash:await digest(r.starfield.baseStarsBuf),
          obsHash:await digest(r.obsU32),lutHash:await digest(r.cachedLut.lut),
          weightsHash:await digest(r.lodWeightsCpu.subarray(0,r.obsU32[60])),
          macroCount:native.count,baseCount:r.currentBaseStarCount,activeSlots:r.obsU32[60],
          budget:[native.resolvedStarLum1e6LsunR,native.absorbedBol1e6Lsun,native.emittedIr1e6Lsun],
          params,camera:state.camera,obs:state.obs,liveFrames:state.lastTelemetry!==null};
        rb.unmap();
        return result;
      } finally {rb.destroy();}
    },{sample,size:fixture.size,bands:fixture.bands});
    const {b64,census,...stats}=data;
    const raw=Buffer.from(b64,'base64');
    const meta=Buffer.from(Uint32Array.from(census).buffer);
    const frame={...sample,...stats,file:sample.tag+'.f32',censusFile:sample.tag+'.u32',rasterSha256:sha(raw)};
    fs.writeFileSync(path.join(out,frame.file),raw);
    fs.writeFileSync(path.join(out,frame.censusFile),meta);
    report.frames.push(frame);
    save();
    assert.equal(frame.metaHash,sha(meta));
    assert.equal(frame.liveFrames,false);
    assert.deepEqual(frame.shape,[3,fixture.size,fixture.size]);
    assert.equal(raw.length,12*fixture.size*fixture.size);
    assert.deepEqual(frame.params,{...fixture.pinned.params,mTime:sample.time,
      ...(sample.mode===undefined?{}:{diagnosticMergerGasSheet:sample.mode})});
    assert.deepEqual(frame.camera,fixture.pinned.camera);
    assert.deepEqual(frame.obs,fixture.pinned.obs);
    assert.equal(frame.lutHash,archive.lutHash);
    const target=expected.find(r=>r.time===sample.time);
    const h=sample.mode==='all'?target.treatment:sample.mode==='dust'?target.dustTreatment:target.controls;
    assert.equal(frame.macroHash,h.macro);
    assert.equal(frame.residualHash,h.residual);
    assert.equal(frame.baseHash,h.base);
    assert.deepEqual(frame.budget,target.integrated);
    assert.equal(frame.macroCount,target.macroCount);
    assert.equal(frame.baseCount,target.baseCount);
    if(sample.time===0) assert.equal(frame.obsHash,archive.obsHash);
    if(sample.tag==='off'||sample.tag==='restore')assert.equal(frame.weightsHash,archive.weightsHash);
    assert.deepEqual(report.errors,[]);
    console.log(sample.tag,frame.rasterSha256,frame.pressure.join(','));
  }
  allGates=true;
} catch (error) {
  report.fatal=String(error);
  throw error;
} finally {
  try {
    await browser.close();
  } catch (error) {
    report.fatal=String(error);
    throw error;
  } finally {
    report.runnerComplete=allGates&&!report.fatal;
    save();
  }
}
