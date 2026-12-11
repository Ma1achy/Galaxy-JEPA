import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
const plan=JSON.parse(readFileSync(resolve(here,'capture-plan.json')));
const {chromium}=createRequire(resolve(here,'stock/web/package.json'))('@playwright/test');
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const out={commit:plan.commit,adapter:null,planSha256:sha(readFileSync(resolve(here,'capture-plan.json'))),frames:{},exactControl:false};
const errs=[], timings={renderAndEncodeWallMs:{},productionDisplaySequence:{}};
const dest=resolve(here,'rasters');
mkdirSync(dest,{recursive:true});
function save(){
  writeFileSync(resolve(here,'capture-manifest.json'),JSON.stringify(out,null,2)+'\n');
  writeFileSync(resolve(here,'timings.json'),JSON.stringify(timings,null,2)+'\n');
}
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
async function open(port){
  const page=await browser.newPage({viewport:{width:1280,height:1280},deviceScaleFactor:1});
  page.on('pageerror', error=>errs.push(error.message));
  page.on('console',msg=>{
    if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico')) errs.push(msg.text());
  });
  await page.addInitScript(()=>{
    const native=window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame=frame=>native(t=>{if(!window.__captureHold)frame(t);});
    window.__captureHold=true;
  });
  await page.goto('http://127.0.0.1:'+port+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer);
  const adapter=await page.evaluate(async ()=>{
    const a=await navigator.gpu.requestAdapter();
    if(!a) throw Error('No WebGPU adapter');
    return {vendor:a.info.vendor, architecture:a.info.architecture, device:a.info.device,
      description:a.info.description,timestamps:a.features.has('timestamp-query'), ua:navigator.userAgent};
  });
  if(out.adapter)assert.deepEqual(adapter,out.adapter);
  out.adapter=adapter;
  return page;
}
async function setup(page,item, reset){
  await page.evaluate(({item,reset})=>{
    const v=window.__galaxyViewer;
    if(reset){
      v.setGuiVisible(false);
      v.setContinuousRender(false);
      v.setPreset(item.preset);
      v.setParams({seed:item.seed,nFgStars:0});
      v.setObs({distanceMpc:item.dist,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
      v.setCameraMode('orbit');
    }
    v.setCamera(item.camera);
  },{item,reset});
}
async function capture(page,item,stage){
  const r=await page.evaluate(async ({width,height,stage,bandIds,bandWavelengthsUm})=>{
    const start=performance.now();
    const capture=await window.__galaxyViewer.renderSceneLinearB64({width,height,stage,bandIds,bandWavelengthsUm});
    return {...capture,wallMs:performance.now()-start};
  },{width:item.camera.width,height:item.camera.height,stage,
     bandIds:plan.bands,bandWavelengthsUm:plan.wavelengths});
  assert.deepEqual(r.shape,[3,item.camera.height,item.camera.width]);
  const data=Buffer.from(r.b64,'base64');
  assert.equal(data.length,3*item.camera.height*item.camera.width*4);
  return {sha256:sha(data),data,shape:r.shape,wallMs:r.wallMs};
}
async function run(branch,port){
  const page=await open(port);
  for(const stage of ['raster','scene']){
    let previous='';
    for(const item of plan.cases.filter(c=>c.stages.includes(stage))){
      const reset=previous!==item.seed;
      await setup(page,item,reset);
      previous=item.seed;
      if(item.camera.zoom!==1) await capture(page,item,stage);
      const result=await capture(page,item,stage), label=item.id+'-'+stage;
      const row=out.frames[label]??={shape:result.shape};
      row[branch]=result.sha256;
      timings.renderAndEncodeWallMs[label]??={};
      timings.renderAndEncodeWallMs[label][branch]=result.wallMs;
      if(branch==='stock-a' || branch==='candidate')
        writeFileSync(resolve(dest,label+'-'+branch+'.f32'),result.data);
      save();
      if(branch!=='candidate'&&stage==='raster'&&item.archivedRasterSha256)
        assert.equal(result.sha256,item.archivedRasterSha256,label+' archived stock gate');
      if(branch==='stock-b')assert.equal(result.sha256,row['stock-a'],label+' independent stock A/A');
      console.log(branch,label,result.sha256,result.wallMs.toFixed(1)+' ms');
    }
  }
  await page.close();
}
async function measure(branch,port){
  const page=await open(port);
  timings.productionDisplaySequence[branch]={};
  for(const label of ['628-z5','628-z48']){
    const item=plan.cases.find(c=>c.id===label);
    await setup(page,item,true);
    const r=await page.evaluate(async camera=>{
      const viewer=window.__galaxyViewer;
      const t=performance.now();
      const stats=await viewer.benchmarkCameraSequence(Array.from({length:5},()=>camera),
        {warmupFrames:2,measureContinuity:false});
      return {totalWallMs:performance.now()-t,stats};
    },item.camera);
    timings.productionDisplaySequence[branch][label]=r;
    save();
  }
  await page.close();
}
try{
  await run('stock-a',process.argv[2]);
  await run('stock-b',process.argv[2]);
  out.exactControl=true;
  save();
  await run('candidate',process.argv[3]);
  await measure('stock-a',process.argv[2]);
  await measure('candidate',process.argv[3]);
  assert.deepEqual(errs,[]);
}finally{
  out.browserErrors=errs;
  save();
  await browser.close();
}
