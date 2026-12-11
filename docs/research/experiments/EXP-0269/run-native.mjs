import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { checkRecords, preflight } from './preflight.mjs';

const root=path.dirname(fileURLToPath(import.meta.url));
const fixture=JSON.parse(fs.readFileSync(path.join(root,'fixture.json')));
const [url,out]=process.argv.slice(2);
if (!out||!/^http:\/\/127\.0\.0\.1:\d+\/$/.test(url)) throw Error('Expected loopback URL and fresh output folder.');
fs.mkdirSync(out);
const code=fs.readFileSync(path.join(root,'observer.resolved.wgsl'),'utf8');
const sha=b=>createHash('sha256').update(b).digest('hex');
const {chromium}=createRequire(import.meta.url)('./web/node_modules/@playwright/test');
const boot=await chromium.launch({ channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const summary={captures:[],errors:[],browser:boot.version()};
const persist=()=>fs.writeFileSync(path.join(out,'manifest.json'),JSON.stringify(summary,null,2)+'\n');
function binary(file,b64) {
  const bytes=Buffer.from(b64,'base64');
  fs.writeFileSync(path.join(out,file),bytes);
  return {file,sha256:sha(bytes),bytes:bytes.length};
}
const u32=b64=>new Uint32Array(Uint8Array.from(Buffer.from(b64,'base64')).buffer);
const size=fixture.size;
const side=size/16;
try {
  const ctx=await boot.newContext({viewport:{width:size,height:size},deviceScaleFactor:1});
  await ctx.addInitScript(()=>{
    let blocked=0;
    window.requestAnimationFrame=()=>++blocked;
    window.cancelAnimationFrame=()=>{};
    window.__exp0269Snapshot=async(includeBounds,side)=>{
      const r=window.__galaxyRenderer, d=r.device;
      const tiles=side*side, slots=r.obsU32[60], nativePairs=r.maxTilePairs;
      const entryWords=Math.min(nativePairs,tiles*4096);
      const metaBytes=20*tiles;
      const optionalBytes=includeBounds?16*slots:0;
      const rb=d.createBuffer({size:metaBytes+4*entryWords+optionalBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      function b64(bytes) {
        let s='';
        for(let j=0;j<bytes.length;j+=0x8000)s+=String.fromCharCode(...bytes.subarray(j,j+0x8000));
        return btoa(s);
      }
      try {
        const enc=d.createCommandEncoder();
        enc.copyBufferToBuffer(r.tileCountsBuf,0,rb,0,8*tiles);
        enc.copyBufferToBuffer(r.tileCapsBuf,0,rb,8*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileCursorsBuf,0,rb,12*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileOffsetsBuf,0,rb,16*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileEntriesBuf,0,rb,metaBytes,4*entryWords);
        if(includeBounds)enc.copyBufferToBuffer(r.tileBoundsBuf,0,rb,metaBytes+4*entryWords,optionalBytes);
        d.queue.submit([enc.finish()]);
        await rb.mapAsync(GPUMapMode.READ);
        const mapped=rb.getMappedRange();
        const metadata=new Uint32Array(mapped,0,5*tiles);
        const words=new Uint32Array(mapped,metaBytes,entryWords);
        const caps=metadata.subarray(2*tiles,3*tiles);
        const offsets=metadata.subarray(4*tiles,5*tiles);
        const n=caps.map(c=>c>>>13);
        const survivors=new Uint32Array(2*tiles+n.reduce((x,y)=>x+y,0));
        let cur=2*tiles;
        for(let t=0;t<tiles;t++) {
          if(n[t]>4096||offsets[t]+n[t]>words.length)throw Error('Invalid native raster tile '+t);
          survivors[2*t]=cur;
          survivors[2*t+1]=n[t];
          survivors.set(words.subarray(offsets[t],offsets[t]+n[t]),cur);
          cur+=n[t];
        }
        const digest=async bytes=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))]
          .map(v=>v.toString(16).padStart(2,'0')).join('');
        return {
          layout:{width:side,height:side,activeSlots:slots,nativePairs},
          meta:b64(new Uint8Array(mapped,0,metaBytes)),
          bounds:optionalBytes?b64(new Uint8Array(mapped,metaBytes+4*entryWords,optionalBytes)):null,
          survivors:b64(new Uint8Array(survivors.buffer)),
          completeNativeHash:await digest(new Uint8Array(mapped,0,metaBytes+4*entryWords)),
          macroHash:await digest(r.currentData.splats),residualHash:await digest(r.currentData.residuals),
        };
      } finally {rb.destroy();}
    };
  });
  const page=await ctx.newPage();
  page.on('pageerror',e=>summary.errors.push(String(e)));
  page.on('console',m=>{if(m.type()==='error'&&!m.location().url.endsWith('/favicon.ico'))summary.errors.push(m.text());});
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device,null,{polling:50,timeout:60000});
  const pixel=await page.evaluate(async ({scene,pinned,size,bands})=>{
    const v=window.__galaxyViewer;
    v.setContinuousRender(false); v.setGuiVisible(false);
    v.setPreset(scene);v.setParams(pinned.params);v.setCamera(pinned.camera);v.setObs(pinned.obs);
    const result=await v.renderSceneLinearB64({width:size,height:size,stage:'raster',geometryPolicy:'literal',
      bandIds:bands,bandWavelengthsUm:[.8057,.6567,.53237]});
    const {params,camera,obs,lastTelemetry}=v.getState();
    return {...result,params,camera,obs,liveFrames:lastTelemetry!==null};
  },fixture);
  assert.deepEqual(pixel.shape,[3,size,size]);
  assert.equal(pixel.liveFrames,false);
  for(const key of ['params','camera','obs'])assert.deepEqual(pixel[key],fixture.pinned[key]);

  const before=await page.evaluate(side=>window.__exp0269Snapshot(true,side),side);
  assert.equal(before.macroHash,fixture.samples.A.macroHash);
  assert.equal(before.residualHash,fixture.samples.A.residualHash);
  const sample={tag:'antennae-clock-fixed-endpoint-0',layout:before.layout, nativeBefore:before.completeNativeHash,
    macroHash:before.macroHash,residualHash:before.residualHash,
    metadata:binary('native-meta.u32',before.meta), bounds:binary('native-bounds.u32',before.bounds),
    survivors:binary('native-survivors.u32',before.survivors), raster:binary('native-raster.f32',pixel.b64)};
  summary.captures.push(sample);
  persist();
  assert.equal(sample.metadata.sha256,fixture.samples.A.pressure.metadataHash);
  const census=u32(before.meta);
  const plan=preflight(before.layout,census);
  assert.equal(plan.kind,'ready');
  sample.descriptors=plan.descriptors;
  sample.preflightControls={
    capIneligible:preflight(before.layout,census,{records:1}),
    unsupported:preflight({...before.layout,activeSlots:0x80001},census),
  };
  persist();
  const collected=await page.evaluate(async ({shader,descriptor,marker,records,activeSlots,tileCount})=>{
    const r=window.__galaxyRenderer,d=r.device;
    const module=d.createShaderModule({code:shader});
    const compiler=await module.getCompilationInfo();
    if(compiler.messages.some(e=>e.type==='error'))throw Error(JSON.stringify(compiler.messages.map(e=>e.message)));
    const pipe=await d.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'observe_eligible'}});
    const owned=[];
    const buffer=(size,usage)=>{
      const b=d.createBuffer({size,usage});
      owned.push(b);
      return b;
    };
    try {
      const mark=buffer(marker.length*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
      const desc=buffer(descriptor.length*4,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST);
      const payload=buffer(records*8,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
      const counts=buffer(tileCount*8,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
      const rb=buffer((records+tileCount)*8,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST);
      d.queue.writeBuffer(mark,0,Uint32Array.from(marker));
      d.queue.writeBuffer(desc,0,Uint32Array.from(descriptor));
      const bind=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:
        [r.obsBuf,r.tileBoundsBuf,mark,desc,payload,counts].map((b,binding)=>({binding,resource:{buffer:b}}))});
      const enc=d.createCommandEncoder();
      const pass=enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0,bind);
      pass.dispatchWorkgroups(Math.ceil(activeSlots/64));
      pass.end();
      enc.copyBufferToBuffer(payload,0,rb,0,records*8);
      enc.copyBufferToBuffer(counts,0,rb,records*8,tileCount*8);
      d.queue.submit([enc.finish()]);
      await rb.mapAsync(GPUMapMode.READ);
      const mapped=new Uint32Array(rb.getMappedRange());
      const result={records:Array.from(mapped.subarray(0,records*2)),counts:Array.from(mapped.subarray(records*2))};
      rb.unmap();
      return result;
    } finally {for(const b of owned)b.destroy();}
  },{shader:code,descriptor:Array.from(plan.words),marker:Array.from(plan.markers),
    records:plan.recordCount,activeSlots:before.layout.activeSlots,tileCount:plan.descriptors.length});
  const rawRecords=Uint32Array.from(collected.records);
  const rawCounts=Uint32Array.from(collected.counts);
  sample.records= binary('observed-exchange.u32',Buffer.from(rawRecords.buffer).toString('base64'));
  sample.observerCounts=Array.from(rawCounts);
  Object.assign(sample,checkRecords(plan,u32(before.bounds),rawCounts,rawRecords));
  persist();
  const after=await page.evaluate(side=>window.__exp0269Snapshot(false,side),side);
  sample.nativeAfter=after.completeNativeHash;
  sample.exactNoWrite=before.completeNativeHash===sample.nativeAfter;
  persist();
  assert.equal(sample.kind,'observed');
  assert.deepEqual(before.survivors,after.survivors);
  assert.equal(sample.exactNoWrite,true);
  assert.deepEqual(summary.errors,[]);
  console.log(sample.tag,sample.descriptors.length,plan.recordCount,sample.exactNoWrite);
} finally {persist(); await boot.close();}
