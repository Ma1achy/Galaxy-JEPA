import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const base = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(path.join(base,'control/web/package.json'));
const {chromium}=require('@playwright/test');
const checkpoints=JSON.parse(fs.readFileSync(path.join(base,'checkpoints.json')));
const keep=new Set(['s4_hii_starforming_complex','s4_concave_dust_filament']);
const views=[...checkpoints.checkpoints.S4.views.filter(view=>keep.has(view.id)),...checkpoints.checkpoints.S5.views];
const ports={control:process.argv[2]??'5226',candidate:process.argv[3]??'5227'};
const width=1920;
const height=1080;
const seed=628;
const browser=await chromium.launch({ channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
] });
const report={resolution:[width,height],seed,browser:browser.version(),host:{cpu:os.cpus()[0]?.model,os:os.release()},
              views:[],errors:[],nativeVoteFixture:{},samplesPerBlock:10,warmupPerBlock:4};
const pages={};
const pathOut=path.join(base,'raw.json');
function save() {
  fs.writeFileSync(pathOut,JSON.stringify(report,null,2)+'\n');
}
try {
  for (const variant of ['control','candidate']) {
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
    page.on('pageerror', error=>report.errors.push({variant,message:String(error)}));
    page.on('console', message=>{
      if (message.type()==='error'&&!message.text().includes('404')) report.errors.push({variant,message:message.text()});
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

  for (let i=0;i<views.length;i++) {
    const view=views[i];
    const cam={...view.camera,width,height};
    const order=i%2===0?['control','candidate','candidate','control']:['candidate','control','control','candidate'];
    const result={id:view.id,cam,order,blocks:[]};
    for (const variant of order) {
      const page=pages[variant];
      const block=await page.evaluate(async ({cam,seed})=>{
        const renderer=window.__galaxyRenderer;
        const viewer=window.__galaxyViewer;
        viewer.setCameraMode(cam.mode);
        viewer.setCamera(cam);
        const {params,obs}=viewer.getState();
        if (params.seed!==seed||obs.presentMode!==1||obs.autoExposure) throw Error('Unexpected observation');
        const measurement=await renderer.benchmarkCameraSequence(params,Array(10).fill(cam),obs,{warmupFrames:4});
        return {params,obs,frames:measurement.frames};
      },{cam,seed});
      assert.equal(block.frames.length,10);
      for (const frame of block.frames) assert.ok(frame.gpu?.subpasses?.rasterTilesMs>0);
      result.blocks.push({variant,...block});
      if (report.errors.length) throw Error(JSON.stringify(report.errors));
    }
    report.views.push(result);
    console.log('timing',view.id,result.order.join(','));
    save();
  }

  // All large image copies and the actual compute-mask fixtures occur after
  // all timed blocks, so transfer, mapping, and fixtures add no timing samples.
  for (const view of report.views) {
    view.pixelHashes={};
    for (const variant of ['control','candidate']) {
      const hashes=await pages[variant].evaluate(async ({cam,width,height})=>{
        const renderer=window.__galaxyRenderer;
        const viewer=window.__galaxyViewer;
        viewer.setCameraMode(cam.mode);
        viewer.setCamera(cam);
        const {params,obs}=viewer.getState();
        await renderer.benchmarkCameraSequence(params,[cam],obs,{warmupFrames:4});
        const dev=renderer.device;
        const format=renderer.format;
        const nativePixelBytes=format==='rgba16float'?8:4;
        if (!['rgba16float','bgra8unorm','rgba8unorm'].includes(format)) throw Error('Unknown render format '+format);
        const nativeSize=nativePixelBytes*width*height;
        const fgSize=16*width*height;
        const staging=dev.createBuffer({size:2*fgSize+nativeSize,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const target=dev.createTexture({size:[width,height,1],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
        async function sha(bytes) {
          return [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
        }
        const exact=[];
        try {
          const targetView=target.createView();
          for (let i=0;i<2;i++) {
            const {enc,activeSplatCount,tsMask}=renderer.encodeSingleDisplayFrame(params,cam,obs,targetView,false,false,false);
            if(tsMask!==0) throw Error('Exact run used timestamp slots');
            enc.copyBufferToBuffer(renderer.fgEmissionBuf,0,staging,0,fgSize);
            enc.copyBufferToBuffer(renderer.fgTransBuf,0,staging,fgSize,fgSize);
            enc.copyTextureToBuffer({texture:target},{buffer:staging,offset:2*fgSize,bytesPerRow:width*nativePixelBytes,rowsPerImage:height},[width,height]);
            dev.queue.submit([enc.finish()]);
            await staging.mapAsync(GPUMapMode.READ);
            const mapped=staging.getMappedRange();
            const emission=new Float32Array(mapped,0,4*width*height);
            let nonzero=0;
            for (let p=0;p<emission.length;p+=4) if (emission[p]>0||emission[p+1]>0||emission[p+2]>0) nonzero++;
            if(nonzero<width*height/100) throw Error('Degenerate synthetic output');
            exact.push({activeSplatCount,nonzero,format,
              fgEmission:await sha(new Uint8Array(mapped,0,fgSize)),
              fgTransmission:await sha(new Uint8Array(mapped,fgSize,fgSize)),
              nativeColor:await sha(new Uint8Array(mapped,2*fgSize,nativeSize)),
            });
            staging.unmap();
          }
        } finally {
          staging.destroy();
          target.destroy();
        }
        return exact;
      },{cam:view.cam,width,height});
      view.pixelHashes[variant]=hashes;
    }
    view.nativeExact=JSON.stringify(view.pixelHashes.control)===JSON.stringify(view.pixelHashes.candidate);
    console.log('pixel parity',view.id,view.nativeExact);
    save();
  }

  const expected=[0,0,0,1,1,0,1,0,1,0,1,0,1,0,0,0,0,1,0,0,1,1,0,0];
  for (const variant of ['control','candidate']) {
    const code=fs.readFileSync(path.join(base,variant+'-votes.wgsl'),'utf8');
    const results=await pages[variant].evaluate(async code=>{
      const renderer=window.__galaxyRenderer;
      const dev=renderer.device;
      const shader=dev.createShaderModule({code});
      const compile=await shader.getCompilationInfo();
      const errors=compile.messages.filter(message=>message.type==='error');
      if(errors.length) throw Error(JSON.stringify(errors.map(m=>m.message)));
      const pipeline=await dev.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'main'}});
      const size=4*3*8;
      const answers=dev.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const staging=dev.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
      try {
        const group=dev.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0, resource:{buffer:answers}}]});
        const encoder=dev.createCommandEncoder();
        const pass=encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,group);
        pass.dispatchWorkgroups(8);
        pass.end();
        encoder.copyBufferToBuffer(answers,0,staging,0,size);
        dev.queue.submit([encoder.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const summary=Array.from(new Uint32Array(staging.getMappedRange()));
        staging.unmap();
        return summary;
      } finally {
        answers.destroy();
        staging.destroy();
      }
    },code);
    report.nativeVoteFixture[variant]=results;
    assert.deepEqual(results,expected);
  }
  save();
  assert.deepEqual(report.errors,[]);
  assert.ok(report.views.every(view=>view.nativeExact),'Non-identical native rendering');
} finally {
  save();
  await browser.close();
}
