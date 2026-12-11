import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const require=createRequire(path.join(base,'control/web/package.json'));
const {chromium}=require('@playwright/test');
const shader=fs.readFileSync(path.join(base,'collector.wgsl'),'utf8');
const checkBytes=fs.readFileSync(path.join(base,'checkpoints.json'));
const check=JSON.parse(checkBytes);
const prior=JSON.parse(fs.readFileSync(path.join(base,'EXP-0077-summary.json'),'utf8'));
const origin=JSON.parse(fs.readFileSync(path.join(base,'provenance.json'),'utf8'));
const snapshot=9,width=1920,height=1080,seed=628,limit=4096;
const targets=[4020,4019];
const order=check.checkpoints.S6.frames.slice(0,snapshot+1);
assert.ok(order.every((f,i)=>f.frame_index===i));
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
assert.equal(sha(shader),origin.collector_sha256);
assert.deepEqual(targets,origin.target_tiles);

const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={schema:1,seed,snapshot,width,height,checkpointSha256:sha(checkBytes),source:origin,
  errors:[],validation:false};
const out=path.join(base,'results');
fs.mkdirSync(out,{recursive:true,mode:0o700});
try {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  page.on('pageerror',err=>report.errors.push(String(err).slice(0,600)));
  page.on('console',message=>{
    if(message.type()==='error'&&!message.text().includes('404')) report.errors.push(message.text().slice(0,600));
  });
  await page.goto(process.argv[2]??'http://127.0.0.1:5226/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer?.pauseNativeRafForDiagnostics&&window.__galaxyRenderer?.device);
  report.browser=browser.version();
  const result=await page.evaluate(async ({width,height,seed,targets,limit,cameras,code})=>{
    const viewer=window.__galaxyViewer;
    const r=window.__galaxyRenderer;
    await viewer.pauseNativeRafForDiagnostics();
    viewer.setGuiVisible(false);
    viewer.setContinuousRender(false);
    viewer.setPreset('spiral');
    viewer.setParams({seed});
    viewer.setSurveyPreset('hst_true_halpha');
    viewer.setObs({distanceMpc:100,redshiftZ:.023,viewSurveyMode:'mode_a',autoExposure:false,presentMode:1});
    viewer.setCameraMode('fly');
    viewer.setCamera(cameras[0]);
    const {params,obs}=viewer.getState();
    if(params.seed!==seed||obs.presentMode!==1||obs.autoExposure) throw Error('Unexpected synthetic scene');
    r.rebuildModelIfNeeded(params,false);
    const dev=r.device;
    const format=r.format;
    if(!['rgba8unorm','bgra8unorm','rgba16float'].includes(format))throw Error('Unknown native format');
    const pixelSize=format==='rgba16float'?8:4;
    const fgBytes=16*width*height;
    const nativeBytes=width*height*pixelSize;
    const target=dev.createTexture({
      size:[width,height,1],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC,
    });
    const targetView=target.createView();
    const tx=Math.ceil(width/16),ty=Math.ceil(height/16),nt=tx*ty;
    if((targets.some(t=>t>=nt)))throw Error('Requested tile outside viewport');
    async function sha(bytes) {
      return [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    }
    function createMap(size){return dev.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});}
    async function nativeFingerprint(){
      const infoBytes=20*nt;
      const stage=createMap(2*fgBytes+nativeBytes+infoBytes);
      try {
        const command=dev.createCommandEncoder();
        command.copyBufferToBuffer(r.fgEmissionBuf,0,stage,0,fgBytes);
        command.copyBufferToBuffer(r.fgTransBuf,0,stage,fgBytes,fgBytes);
        command.copyTextureToBuffer({texture:target},{buffer:stage,offset:2*fgBytes,bytesPerRow:width*pixelSize,rowsPerImage:height},[width,height]);
        const start=2*fgBytes+nativeBytes;
        command.copyBufferToBuffer(r.tileCountsBuf,0,stage,start,8*nt);
        command.copyBufferToBuffer(r.tileCapsBuf,0,stage,start+8*nt,4*nt);
        command.copyBufferToBuffer(r.tileOffsetsBuf,0,stage,start+12*nt,4*nt);
        command.copyBufferToBuffer(r.tileCursorsBuf,0,stage,start+16*nt,4*nt);
        dev.queue.submit([command.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const raw=stage.getMappedRange();
        const floats=new Float32Array(raw,0,4*width*height);
        let lit=0;
        for(let i=0;i<floats.length;i+=4) if(floats[i]>0||floats[i+1]>0||floats[i+2]>0)lit++;
        if(!lit) throw Error('Blank native scene');
        const bytes=new Uint8Array(raw);
        const meta=new Uint32Array(raw,start,5*nt);
        const wanted=targets.map(id=>{
          const packed=meta[2*nt+id];
          return {id,rawMulti:meta[2*id],rawSingle:meta[2*id+1],allocated:packed&8191,
            retained:packed>>>13,offset:meta[3*nt+id],cursor:meta[4*nt+id]};
        });
        const fingerprint={lit,format,emission:await sha(bytes.subarray(0,fgBytes)),
          transmission:await sha(bytes.subarray(fgBytes,2*fgBytes)),
          native:await sha(bytes.subarray(2*fgBytes,start)),
          allTileMeta:await sha(bytes.subarray(start)),targets:wanted};
        stage.unmap();
        return fingerprint;
      } finally {
        stage.destroy();
      }
    }

    async function stockRanges(rows) {
      const n=rows.reduce((sum,e)=>sum+e.retained,0);
      const stage=createMap(4*n);
      try {
        const enc=dev.createCommandEncoder();
        let pos=0;
        for (const row of rows) {
          enc.copyBufferToBuffer(r.tileEntriesBuf,4*row.offset,stage,4*pos,4*row.retained);
          pos+=row.retained;
        }
        dev.queue.submit([enc.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const all=Array.from(new Uint32Array(stage.getMappedRange()));
        stage.unmap();
        let i=0;
        return rows.map(row=>{
          const words=all.slice(i,i+row.retained);
          i+=row.retained;
          return {id:row.id,words};
        });
      } finally {
        stage.destroy();
      }
    }

    let submittedSlots=0,activeSplatCount=0;
    const prep=[...Array(8).fill(cameras[0]),...cameras];
    for(const cam of prep){
      const native=r.encodeSingleDisplayFrame(params,cam,obs,targetView,false,false,false);
      if(native.tsMask!==0||r.obsU32[62]!==1||r.obsF32[48]!==1)throw Error('Expected untimed native stock frame');
      submittedSlots=r.obsU32[60];
      activeSplatCount=native.activeSplatCount;
      dev.queue.submit([native.enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }

    const before=await nativeFingerprint();
    if(before.targets.some(t=>t.cursor<=t.allocated||t.cursor>limit))throw Error('Requested fixture outside bounded overflow range');
    const originalWords=await stockRanges(before.targets);

    const module=dev.createShaderModule({code});
    const messages=(await module.getCompilationInfo()).messages.map(m=>({line:m.lineNum,type:m.type,message:m.message}));
    if(messages.some(m=>m.type==='error'))throw Error(JSON.stringify(messages));
    const settings=dev.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    const countBuf=dev.createBuffer({size:16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST});
    const bytesPerRecord=16;
    const payloadSize=2*limit*bytesPerRecord;
    const payload=dev.createBuffer({size:payloadSize,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const read=createMap(payloadSize+16);
    const notes=[];
    try {
      for(const entry of ['collect_stock_traversal','collect_inverse']) {
        const pipeline=await dev.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:entry}});
        const group=dev.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
          {binding:0,resource:{buffer:r.obsBuf}},{binding:1,resource:{buffer:r.tileBoundsBuf}},
          {binding:2,resource:{buffer:r.tileCountsBuf}},{binding:3,resource:{buffer:r.tileCapsBuf}},
          {binding:4,resource:{buffer:r.splatsBuf}},{binding:5,resource:{buffer:settings}},
          {binding:6,resource:{buffer:payload}},{binding:7,resource:{buffer:countBuf}},
        ]});
        for(const reverse of [false,true]){
          dev.pushErrorScope('validation');
          dev.queue.writeBuffer(settings,0,new Uint32Array([targets[0],targets[1],Number(reverse),limit]));
          dev.queue.writeBuffer(countBuf,0,new Uint32Array(4));
          const enc=dev.createCommandEncoder();
          const pass=enc.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0,group);
          const groupX=Math.ceil(submittedSlots/64);
          const groupY=entry==='collect_inverse'?2:1;
          pass.dispatchWorkgroups(groupX,groupY);
          pass.end();
          enc.copyBufferToBuffer(countBuf,0,read,0,16);
          enc.copyBufferToBuffer(payload,0,read,16,payloadSize);
          dev.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const raw=new Uint32Array(read.getMappedRange());
          const counters=Array.from(raw.subarray(0,4));
          if(counters[2]||counters[3]||counters.some(n=>n>limit))throw Error('Collector output exceeded bounded scratch');
          const recorded=targets.map((id,i)=>({
            id,counter:counters[i],
            records:Array.from(raw.subarray(4+i*limit*4,4+i*limit*4+counters[i]*4)),
          }));
          read.unmap();
          const err=await dev.popErrorScope();
          if(err)throw Error(err.message);
          notes.push({entry,reverse,groupX,groupY,counters,recorded});
        }
      }
      const after=await nativeFingerprint();
      const finalWords=await stockRanges(after.targets);
      return {before,after,originalWords,finalWords,notes,submittedSlots,activeSplatCount,messages,
        memory:{payloadSize,countersBytes:16,uniformBytes:16,collectorReadbackBytes:payloadSize+16}};
    } finally {
      [settings,countBuf,payload,read,target].forEach(b=>b.destroy());
    }
  },{width,height,seed,targets,limit,cameras:order.map(f=>({...f.camera,width,height})),code:shader});

  const bytesOf=arr=>Buffer.from(Uint32Array.from(arr).buffer);
  function store(name,arr) {
    assert.match(name,/^[a-z0-9._-]+$/);
    const raw=bytesOf(arr);
    fs.writeFileSync(path.join(out,name),raw,{mode:0o600});
    return {name,bytes:raw.length,sha256:sha(raw)};
  }
  function stockRank(sample) {
    let h=(Math.imul(sample,747796405)+2891336453)>>>0;
    h=Math.imul((h>>>((h>>>28)+4))^h,277803737)>>>0;
    return ((h^(h>>>22))&65535);
  }

  report.nativeBefore=result.before;
  report.nativeAfter=result.after;
  report.memory=result.memory;
  report.submittedSlots=result.submittedSlots;
  report.activeSplatCount=result.activeSplatCount;
  report.wgslDiagnostics=result.messages;
  report.originalStock=result.originalWords.map(r=>({id:r.id,...store(`stock-${r.id}.u32`,r.words)}));
  report.collections=[];
  const stockByTile=new Map(result.originalWords.map(row=>[row.id,row.words]));
  const canonical=new Map();
  for(const {entry,reverse,groupX,groupY,counters,recorded} of result.notes) {
    const rows=[];
    for(const item of recorded) {
      const match=result.before.targets.find(t=>t.id===item.id);
      const records=[];
      for(let i=0;i<item.records.length;i+=4)records.push(item.records.slice(i,i+4));
      assert.equal(records.length,item.counter);
      assert.equal(item.counter,match.cursor);
      assert.ok(records.every(([word,rank,sample,pool])=>stockRank(sample)===rank&&(pool===0||pool===1)&&word!==0xffffffff));
      const key=a=>a[0]&0x7ffff;
      const ordered=records.toSorted((a,b)=>key(a)-key(b));
      assert.equal(new Set(ordered.map(key)).size,ordered.length);
      const words=ordered.map(x=>x[0]).toSorted((a,b)=>a-b);
      const eligibleSet=new Set(words);
      const stock=stockByTile.get(item.id);
      assert.ok(stock.every((word,i)=>eligibleSet.has(word)&&(i===0||stock[i-1]<word)));
      const byPool=[0,0];
      for(const row of ordered) byPool[row[3]]++;
      const canonicalSha=sha(bytesOf(ordered.flat()));
      const packedSha=sha(bytesOf(words));
      if(canonical.has(item.id)) {
        assert.deepEqual(canonical.get(item.id),[canonicalSha,packedSha,byPool]);
      } else {
        canonical.set(item.id,[canonicalSha,packedSha,byPool]);
        store(`eligible-${item.id}.u32`,ordered.flat());
        store(`packed-${item.id}.u32`,words);
      }
      rows.push({id:item.id,eligible:item.counter,byPool,canonicalSha,packedSha,rawArrivalSha:sha(bytesOf(item.records)),
         ...store(`${entry}-${reverse?'reverse':'forward'}-${item.id}.u32`,item.records)});
    }
    report.collections.push({entry,reverse,groupX,groupY,counters,rows});
  }
  assert.deepEqual(result.before,result.after);
  assert.deepEqual(result.originalWords,result.finalWords);
  for(const now of result.before.targets) {
    const expected=prior.frames[snapshot].active_overflow_tiles.find(t=>t.id===now.id);
    assert.ok(expected);
    assert.deepEqual(
      [now.rawMulti,now.rawSingle,now.allocated,now.retained,now.cursor],
      [expected.raw_multi,expected.raw_single_pool,expected.allocated,expected.retained,expected.cursor],
    );
  }
  assert.deepEqual(report.errors,[]);
  report.validation=true;
  console.log('Native frame',snapshot,'stock bytes preserved;',report.collections.length,'eligible record comparisons per tile');
  for(const row of result.before.targets) {
    console.log('tile',row.id,'allocated',row.allocated,'cursor',row.cursor,'eligible pools',canonical.get(row.id)[2]);
  }
} catch (err) {
  report.errors.push(String(err).slice(0,1000));
  throw err;
} finally {
  fs.writeFileSync(path.join(out,'raw.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});
  await browser.close();
}
