import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';
import {gunzipSync} from 'node:zlib';

const base=path.dirname(fileURLToPath(import.meta.url));
const require=createRequire(path.join(base,'control/web/package.json'));
const {chromium}=require('@playwright/test');
const checkpointBytes=fs.readFileSync(path.join(base,'checkpoints.json'));
const spec=JSON.parse(checkpointBytes);
const frames=spec.checkpoints.S6.frames;
assert.equal(frames.length,90);
const width=1920,height=1080,seed=628;
const cams=frames.map((frame,i)=>{
  assert.equal(frame.frame_index,i);
  return {...frame.camera,width,height};
});
const keep=[0,15,22,43,44,45,46,68,74,89];
const ports={control:process.argv[2]??'5226',capture:process.argv[3]??'5227'};
const out=path.join(base,'results');
fs.mkdirSync(out,{recursive:true,mode:0o700});
const sha=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');

const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={schema:1,host:{chip:os.cpus()[0]?.model,os:os.release()},browser:browser.version(),
  seed,width,height,checkpointSha256:sha(checkpointBytes),frozenCheckpointId:spec.checkpoints_sha256,
  cameras:frames.map(f=>({index:f.frame_index,phase:f.phase,distance:f.distance_hr})),
  sourceHead:fs.readFileSync(path.join(base,'source-head.txt'),'utf8').trim(),keep,errors:[],variants:{}};

function save(){fs.writeFileSync(path.join(out,'raw.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});}
async function run(variant) {
  const capture=variant==='cursor';
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  page.on('pageerror',e=>report.errors.push({variant,message:String(e).slice(0,500)}));
  page.on('console',m=>{
    if(m.type()==='error'&&!m.text().includes('404')) report.errors.push({variant,message:m.text().slice(0,500)});
  });
  await page.exposeBinding('saveSyntheticArtifact',(source,index,kind,b64,rawSha)=>{
    assert.equal(source.frame,source.page.mainFrame());
    assert.ok(Number.isInteger(index)&&index>=0&&index<90);
    assert.ok(['metadata','sorted','pixels-gz'].includes(kind));
    assert.ok(kind==='metadata'||keep.includes(index));
    assert.ok(kind==='sorted'||capture);
    assert.match(rawSha,/^[a-f0-9]{64}$/);
    assert.ok(typeof b64==='string'&&b64.length<48*1024*1024);
    const buffer=Buffer.from(b64,'base64');
    const bytes=kind==='pixels-gz'?gunzipSync(buffer):buffer;
    assert.equal(sha(bytes),rawSha);
    if(kind==='metadata') assert.equal(bytes.length,Math.ceil(width/16)*Math.ceil(height/16)*20);
    if(kind==='pixels-gz') assert.ok([4,8].includes(bytes.length/(width*height)));
    if(kind==='sorted') assert.equal(bytes.length%4,0);
    const suffix={metadata:'tile-arrays.u32',sorted:'sorted.u32','pixels-gz':'native.raw.gz'}[kind];
    const file=`${variant}.${String(index).padStart(2,'0')}.${suffix}`;
    fs.writeFileSync(path.join(out,file),buffer,{mode:0o600});
    return {file,bytes:buffer.length,decodedBytes:bytes.length,sha256:rawSha};
  });
  try {
    await page.bringToFront();
    await page.goto(`http://127.0.0.1:${ports[capture?'capture':'control']}/`,{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer?.pauseNativeRafForDiagnostics&&window.__galaxyRenderer?.device);
    return await page.evaluate(async ({cams,keep,width,height,seed,capture})=>{
      const r=window.__galaxyRenderer;
      const viewer=window.__galaxyViewer;
      await viewer.pauseNativeRafForDiagnostics();
      viewer.setContinuousRender(false);
      viewer.setGuiVisible(false);
      viewer.setPreset('spiral');
      viewer.setParams({seed});
      viewer.setSurveyPreset('hst_true_halpha');
      viewer.setObs({distanceMpc:100,redshiftZ:.023,viewSurveyMode:'mode_a',autoExposure:false,presentMode:1});
      viewer.setCameraMode('fly');
      viewer.setCamera(cams[0]);
      const {params,obs}=viewer.getState();
      if(params.seed!==seed||obs.presentMode!==1||obs.autoExposure) throw Error('Unexpected synthetic configuration');
      r.rebuildModelIfNeeded(params,false);
      const device=r.device;
      const format=r.format;
      if(!['rgba8unorm','bgra8unorm','rgba16float'].includes(format)) throw Error('Unexpected native format');
      const pixelWidth=format==='rgba16float'?8:4;
      const imageBytes=pixelWidth*width*height, fgSize=16*width*height;
      const tx=Math.ceil(width/16),ty=Math.ceil(height/16),tiles=tx*ty;
      const dataBytes=tiles*20;
      const target=device.createTexture({size:[width,height,1],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
      const targetView=target.createView();
      const meta=device.createBuffer({size:dataBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const images=device.createBuffer({size:2*fgSize+(capture?2:1)*imageBytes,
        usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const results=[];
      async function digest(bytes) {
        return [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
      }
      function b64(bytes) {
        const text=[];
        for(let i=0;i<bytes.length;i+=0x8000) text.push(String.fromCharCode(...bytes.subarray(i,i+0x8000)));
        return btoa(text.join(''));
      }
      async function recordFile(index,kind,bytes,compress=false) {
        const checksum=await digest(bytes);
        const coded=compress?new Uint8Array(await new Response(new Blob([bytes]).stream()
          .pipeThrough(new CompressionStream('gzip'))).arrayBuffer()):bytes;
        return window.saveSyntheticArtifact(index,kind,b64(coded),checksum);
      }
      function copyDisplay(enc,offset) {
        enc.copyTextureToBuffer({texture:target},{buffer:images,offset,bytesPerRow:width*pixelWidth,rowsPerImage:height},[width,height]);
      }
      async function readSorted(index,counts) {
        const cap=counts.subarray(2*tiles,3*tiles);
        const offsets=counts.subarray(3*tiles,4*tiles);
        let end=0,length=0;
        for(let i=0;i<tiles;i++) {
          const kept=cap[i]>>>13;
          if(kept>0) end=Math.max(end,offsets[i]+kept);
          length+=kept;
        }
        if(end===0) return {total:0,prefixWords:0,artifact:await recordFile(index,'sorted',new Uint8Array())};
        const stage=device.createBuffer({size:end*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        try {
          const enc=device.createCommandEncoder();
          enc.copyBufferToBuffer(r.tileEntriesBuf,0,stage,0,end*4);
          device.queue.submit([enc.finish()]);
          await stage.mapAsync(GPUMapMode.READ);
          const raw=new Uint32Array(stage.getMappedRange());
          const exact=new Uint32Array(length);
          let offset=0;
          for(let i=0;i<tiles;i++) {
            const len=cap[i]>>>13;
            exact.set(raw.subarray(offsets[i],offsets[i]+len),offset);
            offset+=len;
          }
          if(offset!==length) throw Error('Malformed packed ranges');
          stage.unmap();
          return {total:length,prefixWords:end,artifact:await recordFile(index,'sorted',new Uint8Array(exact.buffer))};
        } finally {
          stage.destroy();
        }
      }

      function encode(cam) {
        const d=r.encodeSingleDisplayFrame(params,cam,obs,targetView,false,false,false);
        if(d.tsMask!==0||r.obsU32[62]!==1||r.obsF32[48]!==1) throw Error('Expected untimed native pinhole frame');
        return d;
      }
      try {
        for(let i=0;i<8;i++) {
          const d=encode(cams[0]);
          device.queue.submit([d.enc.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        for(let index=0;index<cams.length;index++) {
          const saveFrame=keep.includes(index);
          const {enc,activeSplatCount}=encode(cams[index]);
          const frame={index,activeSplatCount,submittedSlots:r.obsU32[60]};
          if(saveFrame) {
            enc.copyBufferToBuffer(r.fgEmissionBuf,0,images,0,fgSize);
            enc.copyBufferToBuffer(r.fgTransBuf,0,images,fgSize,fgSize);
            copyDisplay(enc,2*fgSize);
          }
          if(capture||saveFrame) {
            enc.copyBufferToBuffer(r.tileCountsBuf,0,meta,0,8*tiles);
            enc.copyBufferToBuffer(r.tileCapsBuf,0,meta,8*tiles,4*tiles);
            enc.copyBufferToBuffer(r.tileOffsetsBuf,0,meta,12*tiles,4*tiles);
          }
          if(capture) {
            enc.copyBufferToBuffer(r.tileCursorsBuf,0,meta,16*tiles,4*tiles);
            if(saveFrame) copyDisplay(enc,2*fgSize+imageBytes);
          }
          device.queue.submit([enc.finish()]);
          let counts;
          if(capture||saveFrame) {
            await meta.mapAsync(GPUMapMode.READ);
            counts=new Uint32Array(meta.getMappedRange().slice(0));
            meta.unmap();
            const bytes=new Uint8Array(counts.buffer);
            frame.sharedTileMetadataSha256=await digest(bytes.subarray(0,16*tiles));
            if(capture) frame.cursorArrays=await recordFile(index,'metadata',bytes);
          } else {
            await device.queue.onSubmittedWorkDone();
          }
          if(saveFrame) {
            await images.mapAsync(GPUMapMode.READ);
            const bytes=new Uint8Array(images.getMappedRange());
            frame.fgEmissionSha256=await digest(bytes.subarray(0,fgSize));
            frame.fgTransmissionSha256=await digest(bytes.subarray(fgSize,2*fgSize));
            const decoded=bytes.slice(2*fgSize,2*fgSize+imageBytes);
            frame.nativeSha256=await digest(decoded);
            if(capture) {
              frame.nativeAfterCursorCopySha256=await digest(bytes.subarray(2*fgSize+imageBytes));
              if(frame.nativeSha256!==frame.nativeAfterCursorCopySha256) throw Error('Cursor read changed same-frame native output');
              frame.nativeBytes=await recordFile(index,'pixels-gz',decoded,true);
            }
            images.unmap();
            frame.sorted=await readSorted(index,counts);
          }
          results.push(frame);
        }
      } finally {
        meta.destroy();
        images.destroy();
        target.destroy();
      }
      return {results,resolution:[width,height],frozenParams:params,observation:obs,format,tiles:[tx,ty],
        maxTilePairs:r.maxTilePairs,cursorReadback:capture};
    },{cams,keep,width,height,seed,capture});
  } finally {
    await page.close();
  }
}

try {
  for(const name of ['stock-A1','cursor','stock-A2']){
    report.variants[name]=await run(name);
    assert.equal(report.variants[name].results.length,90);
    assert.deepEqual(report.errors,[]);
    console.log(name,'90 frozen frames');
    save();
  }
} finally {
  save();
  await browser.close();
}
