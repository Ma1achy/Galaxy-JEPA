import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const require=createRequire(path.join(base,'control/web/package.json'));
const {chromium}=require('@playwright/test');
const bytes=fs.readFileSync(path.join(base,'checkpoints.json'));
const check=JSON.parse(bytes);
const width=1920,height=1080,seed=628;
const pathCameras=check.checkpoints.S6.frames.map((frame,index)=>{
  assert.equal(frame.frame_index,index);
  return {...frame.camera,width,height};
});
assert.equal(pathCameras.length,90);
const poseMeta=check.checkpoints.S6.frames.map(frame=>({
  index:frame.frame_index,phase:frame.phase,progress:frame.progress_u,distance:frame.distance_hr,
}));
const keep=[0,15,22,43,44,45,46,68,74,89];
const weak=check.checkpoints.S4.views.filter(view=>['s4_hii_starforming_complex','s4_concave_dust_filament'].includes(view.id))
  .map((view,index)=>({id:view.id,cam:{...view.camera,mode:'orbit',autoPersp:false,persp:[.08,.14][index]}}));
const ports={control:process.argv[2]??'5226',candidate:process.argv[3]??'5227'};
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={host:{chip:os.cpus()[0]?.model,os:os.release()},browser:browser.version(),
  checkpointFileSha256:crypto.createHash('sha256').update(bytes).digest('hex'),frozenCheckpointId:check.checkpoints_sha256,
  resolution:[width,height],seed,pauseNativeAnimation:true,s6Order:poseMeta,errors:[],hardwareTrials:[],canonical:{},pixelParity:{}};
const resultPath=path.join(base,'raw.json');
if(process.env.RESUME==='1'&&fs.existsSync(resultPath)) {
  const previous=JSON.parse(fs.readFileSync(resultPath));
  assert.equal(report.checkpointFileSha256,previous.checkpointFileSha256);
  assert.equal(previous.hardwareTrials.length,4);
  assert.ok(previous.canonical.control&&previous.canonical.candidate);
  assert.deepEqual(previous.errors,[]);
  Object.assign(report,previous,{pixelParity:{}});
}
function save(){fs.writeFileSync(resultPath,JSON.stringify(report,null,2)+'\n');}

async function onFreshPage(variant,task) {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  page.on('pageerror',error=>report.errors.push({variant,message:String(error)}));
  page.on('console',message=>{
    if(message.type()==='error'&&!message.text().includes('404')) report.errors.push({variant,message:message.text()});
  });
  try {
    await page.bringToFront();
    await page.goto(`http://127.0.0.1:${ports[variant]}/`,{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer?.pauseNativeRafForDiagnostics&&window.__galaxyRenderer?.device);
    await page.evaluate(({seed,cam})=>{
      const viewer=window.__galaxyViewer;
      return viewer.pauseNativeRafForDiagnostics().then(()=>{
        viewer.setGuiVisible(false);
        viewer.setContinuousRender(false);
        viewer.setPreset('spiral');
        viewer.setParams({seed});
        viewer.setSurveyPreset('hst_true_halpha');
        viewer.setObs({distanceMpc:100,redshiftZ:.023,viewSurveyMode:'mode_a',autoExposure:false,presentMode:1});
        viewer.setCameraMode(cam.mode);
        viewer.setCamera(cam);
      });
    },{seed,cam:pathCameras[0]});
    return await task(page);
  } finally {
    await page.close();
  }
}
try {
  for (const variant of ['control','candidate','candidate','control'].slice(report.hardwareTrials.length)) {
    const data=await onFreshPage(variant,page=>page.evaluate(async cameras=>{
      const viewer=window.__galaxyViewer;
      const renderer=window.__galaxyRenderer;
      const {params,obs}=viewer.getState();
      await renderer.waitForGpuIdle();
      const received=await renderer.benchmarkCameraSequence(params,cameras,obs,{warmupFrames:8,measureContinuity:false});
      return {frames:received.frames,params,obs};
    },pathCameras));
    assert.equal(data.frames.length,90);
    assert.ok(data.frames.every((frame,index)=>frame.frameIndex===index&&frame.gpu?.subpasses?.rasterTilesMs>0));
    report.hardwareTrials.push({variant,...data});
    console.log('hardware sequence',variant,data.frames.length);
    save();
  }

  for(const variant of ['candidate','control'].filter(variant=>!report.canonical[variant])) {
    const data=await onFreshPage(variant,page=>page.evaluate(async cameras=>{
      const viewer=window.__galaxyViewer;
      const {params,obs}=viewer.getState();
      const frozen=await viewer.recordScriptedRafSequence(cameras,{warmupFrames:8,measureContinuity:true});
      return {params,obs,...frozen};
    },pathCameras));
    assert.equal(data.frames.length,90);
    assert.ok(data.frames.every((frame,index)=>frame.frameIndex===index&&frame.rafDeltaMs>0));
    assert.ok(data.continuity);
    report.canonical[variant]=data;
    console.log('canonical motion and continuity',variant,data.frames.length,data.continuity.maxPopSpikeRatio);
    save();
  }

  for(const variant of ['control','candidate']) {
    report.pixelParity[variant]=await onFreshPage(variant,page=>page.evaluate(async ({cameras,keep,weak,width,height})=>{
      const renderer=window.__galaxyRenderer;
      const viewer=window.__galaxyViewer;
      const {params,obs}=viewer.getState();
      renderer.rebuildModelIfNeeded(params,false);
      const dev=renderer.device;
      const format=renderer.format;
      if(!['bgra8unorm','rgba8unorm','rgba16float'].includes(format)) throw Error('Unexpected target '+format);
      const bytesPixel=format==='rgba16float'?8:4;
      const pixelBytes=width*height*bytesPixel;
      const fgBytes=width*height*16;
      const target=dev.createTexture({size:[width,height,1],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
      const view=target.createView();
      const staging=dev.createBuffer({size:2*fgBytes+pixelBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      async function hash(raw) {
        return [...new Uint8Array(await crypto.subtle.digest('SHA-256',raw))].map(x=>x.toString(16).padStart(2,'0')).join('');
      }
      async function frame(camera,obscfg,capture,weakMode=false) {
        const {enc,activeSplatCount,tsMask}=renderer.encodeSingleDisplayFrame(params,camera,obscfg,view,false,false,false);
        assertUntimed(tsMask);
        const uniform={isPinhole:renderer.obsF32[48],persp:renderer.obsF32[26],presentMode:renderer.obsU32[62]};
        if(weakMode&&(uniform.isPinhole!==0||uniform.persp!==Math.fround(camera.persp)||uniform.presentMode!==2)) {
          throw Error('Weak perspective fixture reached wrong provenance '+JSON.stringify(uniform));
        }
        if(capture) {
          enc.copyBufferToBuffer(renderer.fgEmissionBuf,0,staging,0,fgBytes);
          enc.copyBufferToBuffer(renderer.fgTransBuf,0,staging,fgBytes,fgBytes);
          enc.copyTextureToBuffer({texture:target},{buffer:staging,offset:2*fgBytes,bytesPerRow:width*bytesPixel,rowsPerImage:height},[width,height]);
        }
        dev.queue.submit([enc.finish()]);
        if(!capture) {
          await dev.queue.onSubmittedWorkDone();
          return {activeSplatCount};
        }
        await staging.mapAsync(GPUMapMode.READ);
        const raw=staging.getMappedRange();
        const em=new Float32Array(raw,0,4*width*height);
        let lit=0;
        for(let idx=0;idx<em.length;idx+=4) if(em[idx]>0||em[idx+1]>0||em[idx+2]>0) lit++;
        if(lit<width*height/100) throw Error('Empty raster in parity frame');
        const out={activeSplatCount,lit,format,uniform,
          emission:await hash(new Uint8Array(raw,0,fgBytes)),
          transmission:await hash(new Uint8Array(raw,fgBytes,fgBytes)),
          native:await hash(new Uint8Array(raw,2*fgBytes,pixelBytes))};
        staging.unmap();
        return out;
      }
      function assertUntimed(mask) {if(mask!==0) throw Error('Parity path encoded timestamp queries');}
      const motion=[],active=[],weakResults=[];
      try {
        for(let j=0;j<8;j++) await frame(cameras[0],obs,false);
        for(const [index,cam] of cameras.entries()) {
          const snapshot=await frame(cam,obs,keep.includes(index));
          active.push(snapshot.activeSplatCount);
          if(keep.includes(index)) motion.push({index,...snapshot});
        }
        const weakObs={...obs,presentMode:2};
        for(const {id,cam} of weak) {
          for(let j=0;j<5;j++) await frame(cam,weakObs,false,true);
          const a=await frame(cam,weakObs,true,true);
          const b=await frame(cam,weakObs,true,true);
          weakResults.push({id,cam,exactRepeat:JSON.stringify(a)===JSON.stringify(b),a,b});
        }
        return {params,obs,motion,active,weak:weakResults};
      } finally {
        staging.destroy();
        target.destroy();
      }
    },{cameras:pathCameras,keep,weak,width,height}));
    console.log('motion keyframes and weak-perspective captures',variant,report.pixelParity[variant].motion.length,report.pixelParity[variant].weak.length);
    save();
  }
  const {control,candidate}=report.pixelParity;
  report.motionPixelParity=JSON.stringify(control.motion)===JSON.stringify(candidate.motion);
  report.activeSplatMotionParity=JSON.stringify(control.active)===JSON.stringify(candidate.active);
  report.weakPixelParity=JSON.stringify(control.weak)===JSON.stringify(candidate.weak) &&
    control.weak.every(x=>x.exactRepeat) && candidate.weak.every(x=>x.exactRepeat);
  assert.deepEqual(report.errors,[]);
  if(!report.motionPixelParity||!report.activeSplatMotionParity||!report.weakPixelParity) {
    fs.writeFileSync(path.join(base,'invalid-parity.json'),JSON.stringify(report,null,2)+'\n');
    throw Error('Motion or weak-perspective exactness differs');
  }
} finally {
  save();
  await browser.close();
}
