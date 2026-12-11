import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {mkdirSync,readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
const load=x=>JSON.parse(readFileSync(resolve(here,x)));
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=createRequire(resolve(here,'web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const reference=load('exp0130-reference.json');
const {settings}=reference;
const parent=load('exp0131-reference.json').runs[0].cases;
const patches={
  stock:{},
  'deep-field-off':{enableDeepField:false,deepFieldDensity:0},
  'stellar-shell-off':{enableMilkyWayStars:false},
  'ifn-off':{cirrusStrength:0},
  'all-sky-off':{enableDeepField:false,deepFieldDensity:0,enableMilkyWayStars:false,cirrusStrength:0},
};
const out={commit:reference.commit,settings,patches,runs:[]};
const dest=resolve(here,'snapshots');
mkdirSync(dest,{recursive:true});
try {
  const forward=['deep-field-off','stellar-shell-off','ifn-off','all-sky-off'];
  for(const [replica, order] of [[1,forward],[2,[...forward].reverse()]]) {
    const page=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1});
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    page.on('console',msg=>{
      if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico')) errors.push(msg.text());
    });
    await page.addInitScript(()=>{
      const native=window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame=cb=>native(t=>{if(!window.__hold)cb(t);});
      window.__hold=true;
    });
    await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device);
    const pinned=await page.evaluate(settings=>{
      const v=window.__galaxyViewer;
      v.setPreset(settings.preset);
      v.setSurveyPreset(settings.survey);
      v.setObs(settings.observation);
      v.setCamera(settings.camera);
      const state=v.getState();
      return JSON.parse(JSON.stringify({params:state.params,obs:state.obs,camera:state.camera}));
    },settings);
    assert.deepEqual(pinned,reference.runs[0].pinned);
    const run={replica,pinned,order,cases:{}};
    const comparisons=['stock-a','stock-b',...order,'stock-restore'];
    let stockRasterHash;
    for(const label of comparisons){
      const variant=label.startsWith('stock-')?'stock':label;
      const result=await page.evaluate(async ({settings,pinned,patch,doTiming})=>{
        const v=window.__galaxyViewer;
        const r=window.__galaxyRenderer;
        v.setObs({...pinned.obs,...patch});
        const optimal=f=>({...pinned.camera,azDeg:20+f*.65,inclDeg:34+Math.sin(f*.2)*3});
        const fixed=optimal(13);
        const flags=[];
        const original=r.encodeTileRadiativePasses;
        r.encodeTileRadiativePasses=function(...args){
          const [extVolume,volumetric,godRay,spikes,autoExposure]=args.slice(9,14);
          flags.push({extVolume,volumetric,godRay,spikes,autoExposure});
          return original.apply(this,args);
        };
        const frames={};
        try {
          v.setCamera(fixed);
          const opts={width:fixed.width,height:fixed.height};
          for(const stage of ['raster','scene']){
            await v.renderSceneLinearB64({...opts,stage});
            flags.length=0;
            frames[stage]=await v.renderSceneLinearB64({...opts,stage});
            if(flags.length!==1)throw Error('Expected one native pass selection record');
            frames[stage].passes=flags[0];
          }
          const state=v.getState();
          const {width,height}=fixed;
          const format=r.format;
          if(format!=='bgra8unorm'&&format!=='rgba8unorm')
            throw Error('Unexpected display format '+format);
          const gpuTarget=r.device.createTexture({size:[width,height],format,
            usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
          const targetView=gpuTarget.createView();
          const bytesPerRow=Math.ceil(width*4/256)*256;
          const staging=r.device.createBuffer({size:bytesPerRow*height,
            usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
          for(let i=0;i<3;i++){
            flags.length=0;
            const {enc}=r.encodeSingleDisplayFrame(state.params,fixed,state.obs,targetView,false,false,false);
            if(i===2)enc.copyTextureToBuffer({texture:gpuTarget},{buffer:staging,bytesPerRow},[width,height]);
            r.device.queue.submit([enc.finish()]);
            await r.device.queue.onSubmittedWorkDone();
          }
          if(flags.length!==1)throw Error('Expected one display pass selection record');
          await staging.mapAsync(GPUMapMode.READ);
          const rawDisplay=new Uint8Array(staging.getMappedRange());
          const rgba=new Uint8ClampedArray(width*height*4);
          let lit=0;
          for(let y=0;y<height;y++){
            for(let x=0;x<width;x++){
              const i=y*bytesPerRow+x*4;
              const j=(y*width+x)*4;
              rgba[j]=rawDisplay[i+(format==='bgra8unorm'?2:0)];
              rgba[j+1]=rawDisplay[i+1];
              rgba[j+2]=rawDisplay[i+(format==='bgra8unorm'?0:2)];
              rgba[j+3]=rawDisplay[i+3];
              if(rgba[j]||rgba[j+1]||rgba[j+2])lit++;
            }
          }
          staging.unmap();
          staging.destroy();
          gpuTarget.destroy();
          if(lit<10_000)throw Error('Display snapshot is blank');
          const target=new OffscreenCanvas(width,height);
          target.getContext('2d').putImageData(new ImageData(rgba,width,height),0,0);
          const blob=await target.convertToBlob({type:'image/png'});
          const png=new Uint8Array(await blob.arrayBuffer());
          let raw='';
          for(let i=0;i<png.length;i+=0x8000)raw+=String.fromCharCode(...png.subarray(i,i+0x8000));
          const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
            s=>s.toString(16).padStart(2,'0')).join('');
          frames.display={rgbaSha256:await hash(rgba),width:fixed.width,height:fixed.height,
            b64:btoa(raw),lit,format,passes:flags[0]};
        } finally {
          r.encodeTileRadiativePasses=original;
        }
        let timing=null;
        if(doTiming){
          const cameras=Array.from({length:settings.frames},(_,i)=>optimal(i+settings.warmup));
          timing=await v.benchmarkCameraSequence(cameras,{warmupFrames:settings.warmup,measureContinuity:false});
        }
        return {fixed,frames,timing,obsAfter:JSON.parse(JSON.stringify(v.getState().obs))};
      },{settings,pinned,patch:patches[variant],doTiming:label!=='stock-b'});
      const entry=run.cases[label]={fixed:result.fixed,frames:{},timing:result.timing,obsAfter:result.obsAfter};
      for(const [stage,{b64,...record}] of Object.entries(result.frames)){
        const data=Buffer.from(b64,'base64');
        entry.frames[stage]={...record,sha256:sha(data)};
        if(replica===1&&label!=='stock-b'&&label!=='stock-restore'){
          const suffix=stage==='display'?'.png':'.f32';
          writeFileSync(resolve(dest,label+'-'+stage+suffix),data);
        }
      }
      const fr=entry.frames;
      console.log(replica,label,fr.raster.sha256,fr.scene.sha256,fr.display.rgbaSha256);
      if(variant==='stock')assert.deepEqual(fr,parent['stock-a'].frames,'EXP-0131 stock fingerprint drifted');
      if(variant==='all-sky-off')assert.deepEqual(fr,parent['sky-off'].frames,'EXP-0131 all-off fingerprint drifted');
      if(variant==='stock'){
        if(!stockRasterHash)stockRasterHash=fr.raster.sha256;
        assert.deepEqual(fr,run.cases['stock-a'].frames,'Stock A/A and restoration must be byte-identical');
      }else{
        assert.equal(fr.raster.sha256,stockRasterHash,'Ablation unexpectedly changed native raster');
        assert.notEqual(fr.display.rgbaSha256,run.cases['stock-a'].frames.display.rgbaSha256);
        assert.notEqual(fr.scene.sha256,run.cases['stock-a'].frames.scene.sha256);
      }
      if(out.runs.length)assert.deepEqual(fr,out.runs[0].cases[label].frames,'Independent replay drifted');
      // Run permit checks from actual renderer invocation, not only intended flags.
      for(const [stage,rec] of Object.entries(fr)){
        assert.equal(rec.passes.extVolume,true);
        assert.equal(rec.passes.volumetric,true);
        assert.equal(rec.passes.godRay,stage!=='raster');
        assert.equal(rec.passes.spikes,stage==='display');
      }
    }
    assert.deepEqual(errors,[]);
    out.runs.push(run);
    writeFileSync(resolve(here,'sky-components.json'),JSON.stringify(out,null,2)+'\n');
    await page.close();
  }
}finally{
  await browser.close();
}
