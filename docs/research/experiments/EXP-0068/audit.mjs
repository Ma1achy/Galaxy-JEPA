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
const check=fs.readFileSync(path.join(base,'checkpoints.json'));
const checkpoints=JSON.parse(check);
const wanted=new Set(['s4_hii_starforming_complex','s5_towards_galactic_centre','s5_inside_arm_nebula_pillars']);
const views=[...checkpoints.checkpoints.S4.views,...checkpoints.checkpoints.S5.views].filter(view=>wanted.has(view.id));
const ports={control:process.argv[2]??'5226',probe:process.argv[3]??'5227'};
const width=1920,height=1080,seed=628;
const out=path.join(base,'results');
fs.mkdirSync(out,{recursive:true});
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={resolution:[width,height],seed,browser:browser.version(),host:{chip:os.cpus()[0]?.model,os:os.release()},
              views:[],errors:[],validated:false,checkpointSha256:crypto.createHash('sha256').update(check).digest('hex')};
const pages={};
function save() {fs.writeFileSync(path.join(out,'raw.json'),JSON.stringify(report,null,2)+'\n');}
function writeEncoded(file,b64) {
  const raw=Buffer.from(b64,'base64');
  fs.writeFileSync(path.join(out,file),raw);
  return {file,bytes:raw.length,sha256:crypto.createHash('sha256').update(raw).digest('hex')};
}
try {
  for(const variant of ['control','probe']) {
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
    page.on('pageerror',error=>report.errors.push({variant,message:String(error)}));
    page.on('console',message=>{
      if(message.type()==='error'&&!message.text().includes('404')) report.errors.push({variant,message:message.text()});
    });
    await page.goto(`http://127.0.0.1:${ports[variant]}/`,{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer?.pauseNativeRafForDiagnostics&&window.__galaxyRenderer?.device);
    await page.evaluate(async seed=>{
      const viewer=window.__galaxyViewer;
      await viewer.pauseNativeRafForDiagnostics();
      viewer.setContinuousRender(false);
      viewer.setGuiVisible(false);
      viewer.setPreset('spiral');
      viewer.setParams({seed});
      viewer.setSurveyPreset('hst_true_halpha');
      viewer.setObs({distanceMpc:100,redshiftZ:.023,viewSurveyMode:'mode_a',autoExposure:false,presentMode:1});
    },seed);
    pages[variant]=page;
  }

  for(const view of views) {
    const result={id:view.id,cam:view.camera,builds:{}};
    for(const variant of ['control','probe']) {
      const measured=await pages[variant].evaluate(async ({cam,width,height,instrumented,seed})=>{
        const renderer=window.__galaxyRenderer;
        const viewer=window.__galaxyViewer;
        viewer.setCameraMode(cam.mode);
        viewer.setCamera(cam);
        const {params,obs}=viewer.getState();
        if (params.seed!==seed||obs.presentMode!==1||obs.autoExposure) throw Error('Unexpected scene settings');
        renderer.rebuildModelIfNeeded(params,false);
        const dev=renderer.device;
        const format=renderer.format;
        const nativeWidth=format==='rgba16float'?8:4;
        if(!['bgra8unorm','rgba8unorm','rgba16float'].includes(format)) throw Error('Unknown format '+format);
        const nTiles=Math.ceil(width/16)*Math.ceil(height/16);
        const fgBytes=16*width*height;
        const nativeBytes=nativeWidth*width*height;
        const nativeOffset=2*fgBytes;
        const rawOffset=nativeOffset+nativeBytes;
        const extraBytes=instrumented?nTiles*32:0;
        const rawBytes=nTiles*12;
        const staging=dev.createBuffer({size:rawOffset+rawBytes+extraBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const target=dev.createTexture({size:[width,height,1],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
        const samples=[];
        async function digest(bytes) {
          return [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
        }
        function base64(bytes) {
          const text=[];
          for(let index=0;index<bytes.length;index+=0x8000) text.push(String.fromCharCode(...bytes.subarray(index,index+0x8000)));
          return btoa(text.join(''));
        }
        try {
          const targetView=target.createView();
          for(let i=0;i<10;i++) {
            const {enc,activeSplatCount,tsMask}=renderer.encodeSingleDisplayFrame(params,cam,obs,targetView,false,false,false);
            if(tsMask!==0) throw Error('Unexpected timestamp commands');
            if(i<8) {
              dev.queue.submit([enc.finish()]);
              await dev.queue.onSubmittedWorkDone();
              continue;
            }
            if(renderer.fgTransBuf.size<fgBytes+extraBytes) throw Error('Undersized diagnostic buffer');
            enc.copyBufferToBuffer(renderer.fgEmissionBuf,0,staging,0,fgBytes);
            enc.copyBufferToBuffer(renderer.fgTransBuf,0,staging,fgBytes,fgBytes);
            enc.copyTextureToBuffer({texture:target},{buffer:staging,offset:nativeOffset,bytesPerRow:width*nativeWidth,rowsPerImage:height},[width,height]);
            enc.copyBufferToBuffer(renderer.tileCountsBuf,0,staging,rawOffset,nTiles*8);
            enc.copyBufferToBuffer(renderer.tileCapsBuf,0,staging,rawOffset+nTiles*8,nTiles*4);
            if(instrumented) enc.copyBufferToBuffer(renderer.fgTransBuf,fgBytes,staging,rawOffset+rawBytes,extraBytes);
            dev.queue.submit([enc.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const mapped=staging.getMappedRange();
            const emission=new Float32Array(mapped,0,4*width*height);
            const transmission=new Float32Array(mapped,fgBytes,4*width*height);
            let nonzero=0;
            const tileOverdraw=new Uint32Array(nTiles);
            const tilesX=Math.ceil(width/16);
            for(let y=0;y<height;y++) {
              for(let x=0;x<width;x++) {
                const j=4*(y*width+x);
                if(emission[j]>0||emission[j+1]>0||emission[j+2]>0) nonzero++;
                const over=transmission[j+3];
                if(!Number.isInteger(over)||over<0||over>4096) throw Error('Corrupt main raster overdraw');
                tileOverdraw[(y>>4)*tilesX+(x>>4)]+=over;
              }
            }
            if(nonzero<width*height/100) throw Error('Unexpected blank scene');
            samples.push({
              activeSplatCount,format,nonzero,
              fgEmission:await digest(new Uint8Array(mapped,0,fgBytes)),
              fgTransmission:await digest(new Uint8Array(mapped,fgBytes,fgBytes)),
              nativeColor:await digest(new Uint8Array(mapped,nativeOffset,nativeBytes)),
              countsAndCaps:base64(new Uint8Array(mapped,rawOffset,rawBytes)),
              tileOverdraw:base64(new Uint8Array(tileOverdraw.buffer)),
              stageCounters:instrumented?base64(new Uint8Array(mapped,rawOffset+rawBytes,extraBytes)):null,
            });
            staging.unmap();
          }
          return {params,obs,samples};
        } finally {
          staging.destroy();
          target.destroy();
        }
      },{cam:view.camera,width,height,instrumented:variant==='probe',seed});

      measured.samples.forEach((sample,index)=>{
        for(const [field,ext] of [['countsAndCaps','counts.u32'],['tileOverdraw','overdraw.u32'],['stageCounters','stages.f32']]) {
          if(sample[field]) sample[field]=writeEncoded(`${view.id}.${variant}.${index}.${ext}`,sample[field]);
        }
      });
      result.builds[variant]=measured;
    }
    const comparable=sample=>[
      sample.activeSplatCount,sample.format,sample.nonzero,sample.fgEmission,sample.fgTransmission,
      sample.nativeColor,sample.countsAndCaps.sha256,sample.tileOverdraw.sha256,
    ];
    const a=result.builds.control.samples.map(comparable);
    const b=result.builds.probe.samples.map(comparable);
    result.prefixExact=JSON.stringify(a)===JSON.stringify(b) && JSON.stringify(a[0])===JSON.stringify(a[1]);
    result.stageRepeat=result.builds.probe.samples[0].stageCounters.sha256===result.builds.probe.samples[1].stageCounters.sha256;
    result.sceneExact=JSON.stringify(result.builds.control.params)===JSON.stringify(result.builds.probe.params)
      && JSON.stringify(result.builds.control.obs)===JSON.stringify(result.builds.probe.obs);
    report.views.push(result);
    save();
    console.log(view.id,'prefix exact',result.prefixExact,'counters repeat',result.stageRepeat);
  }
  assert.equal(report.errors.length,0);
  assert.ok(report.views.every(v=>v.prefixExact&&v.stageRepeat&&v.sceneExact),'Excluded diagnostic, view parity failed');
  report.validated=true;
} finally {
  save();
  await browser.close();
}
