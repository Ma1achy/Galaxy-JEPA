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
const keep=[0,15,22,44,68,74,89];
const weak=check.checkpoints.S4.views.filter(view=>['s4_hii_starforming_complex','s4_concave_dust_filament'].includes(view.id))
  .map((view,index)=>({id:view.id,cam:{...view.camera,mode:'orbit',autoPersp:false,persp:[.08,.14][index]}}));
const ports={control:process.argv[2]??'5226',candidate:process.argv[3]??'5227',probe:process.argv[4]??'5228'};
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
  for(const [variant, server] of [['A1','control'],['A2','control'],['B','candidate'],['audit','probe']]) {
    report.pixelParity[variant]=await onFreshPage(server,page=>page.evaluate(async ({cameras,keep,width,height,audit})=>{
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
      const tx=Math.ceil(width/16),ty=Math.ceil(height/16),nt=tx*ty;
      const outBytes=2*fgBytes+pixelBytes;
      const statsBytes=16*nt;
      const sidecarBytes=audit?32*nt:0;
      const staging=dev.createBuffer({size:outBytes+statsBytes+sidecarBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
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
          enc.copyBufferToBuffer(renderer.tileCountsBuf,0,staging,outBytes,8*nt);
          enc.copyBufferToBuffer(renderer.tileCapsBuf,0,staging,outBytes+8*nt,4*nt);
          enc.copyBufferToBuffer(renderer.tileOffsetsBuf,0,staging,outBytes+12*nt,4*nt);
          if(audit) enc.copyBufferToBuffer(renderer.fgTransBuf,fgBytes,staging,outBytes+statsBytes,sidecarBytes);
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
        const numbers=new Uint32Array(raw,outBytes,4*nt);
        const caps=numbers.slice(2*nt,3*nt);
        const offsets=numbers.slice(3*nt);
        const seen=caps.map(word=>word>>>13);
        let overflowTiles=0, capacity=0,maxEntry=0,totalRetained=0,peakDemand=0;
        for(let i=0;i<nt;i++) {
          const rawPairs=numbers[i*2]+numbers[i*2+1];
          peakDemand=Math.max(peakDemand,rawPairs);
          if(seen[i]<rawPairs) overflowTiles++;
          if(seen[i]) maxEntry=Math.max(maxEntry,offsets[i]+seen[i]);
          capacity+=caps[i]&8191;
          totalRetained+=seen[i];
        }
        out.retained={overflowTiles,capacity,maxEntry,totalRetained,peakDemand,packed:await hash(new Uint8Array(raw,outBytes,statsBytes))};
        if(audit) {
          const tail=new Float32Array(raw,outBytes+statsBytes,8*nt);
          const sums=Array(8).fill(0);
          for(let i=0;i<tail.length;i++) {
            if(!Number.isInteger(tail[i])||tail[i]<0) throw Error('Invalid audit count');
            sums[i%8]+=tail[i];
          }
          out.audit={wouldSkipQ:sums[2],wouldRejectStockHits:sums[3],totals:sums};
        }
        staging.unmap();

        const entryRead=dev.createBuffer({size:Math.max(4,maxEntry*4),usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        try {
          const entryEncoder=dev.createCommandEncoder();
          entryEncoder.copyBufferToBuffer(renderer.tileEntriesBuf,0,entryRead,0,Math.max(4,maxEntry*4));
          dev.queue.submit([entryEncoder.finish()]);
          await entryRead.mapAsync(GPUMapMode.READ);
          const stored=new Uint32Array(entryRead.getMappedRange());
          const flat=new Uint32Array(totalRetained);
          let cursor=0;
          for(let i=0;i<nt;i++) {
            flat.set(stored.subarray(offsets[i],offsets[i]+seen[i]),cursor);
            cursor+=seen[i];
          }
          out.retained.sortedEntryIdentity=await hash(new Uint8Array(flat.buffer));
          entryRead.unmap();
        } finally {
          entryRead.destroy();
        }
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
        return {params,obs,motion,active};
      } finally {
        staging.destroy();
        target.destroy();
      }
    },{cameras:pathCameras,keep,width,height,audit:variant==="audit"}));
    console.log('motion diagnosis',variant,report.pixelParity[variant].motion.length);
    save();
  }
  assert.deepEqual(report.errors,[]);
} finally {
  save();
  await browser.close();
}
