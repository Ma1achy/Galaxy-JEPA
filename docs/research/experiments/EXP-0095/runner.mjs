import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const require=createRequire(path.join(base,'control/web/package.json'));
const {chromium}=require('@playwright/test');
const check=JSON.parse(fs.readFileSync(path.join(base,'checkpoints.json'),'utf8'));
const shapes=JSON.parse(fs.readFileSync(path.join(base,'fixtures.json'),'utf8'));
const prev=JSON.parse(fs.readFileSync(path.join(base,'input/exp0092-raw.json'),'utf8'));
const expectedSource=fs.readFileSync(path.join(base,'shader-source.sha256'),'utf8').trim().split('\n');
const shaders=['collector.wgsl','select-and-stage.wgsl','validate-sort-commit.wgsl']
  .map(n=>fs.readFileSync(path.join(base,n),'utf8'));
const width=1920,height=1080,seed=628,frame=9;
const sha=b=>crypto.createHash('sha256').update(b).digest('hex');
assert.ok(prev.validation&&prev.snapshot===frame);
for(const line of expectedSource) {
  const [expected,file]=line.split('  ');
  assert.equal(sha(fs.readFileSync(path.join(base,'control',file))),expected,file);
}
assert.equal(sha(shaders[0]),prev.source.collector_sha256);
const cams=check.checkpoints.S6.frames.slice(0,frame+1).map((f,i)=>{
  assert.equal(f.frame_index,i);return {...f.camera,width,height};
});

const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const report={validation:false,seed,frame,width,height,errors:[],shaders:shaders.map(sha)};
const out=path.join(base,'results');
fs.mkdirSync(out,{recursive:true,mode:0o700});
try {
  const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
  page.on('pageerror',e=>report.errors.push(String(e).slice(0,700)));
  page.on('console',m=>{
    if(m.type()==='error'&&!m.text().includes('404')) report.errors.push(m.text().slice(0,700));
  });
  await page.goto(process.argv[2]??'http://127.0.0.1:5226/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer?.pauseNativeRafForDiagnostics&&window.__galaxyRenderer?.device);
  report.browser=browser.version();
  const result=await page.evaluate(async ({cams,shapes,shaders,width,height,seed})=>{
    const r=window.__galaxyRenderer,v=window.__galaxyViewer;
    await v.pauseNativeRafForDiagnostics();
    v.setGuiVisible(false); v.setContinuousRender(false); v.setPreset('spiral'); v.setParams({seed});
    v.setSurveyPreset('hst_true_halpha');
    v.setObs({distanceMpc:100,redshiftZ:.023,viewSurveyMode:'mode_a',autoExposure:false,presentMode:1});
    v.setCameraMode('fly');v.setCamera(cams[0]);
    const {params,obs}=v.getState();
    if(params.seed!==seed||obs.presentMode!==1||obs.autoExposure) throw Error('Unexpected frame lock');
    r.rebuildModelIfNeeded(params,false);
    const dev=r.device;
    async function hash(bytes) {
      return [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    }
    function makeData(data,usage) {
      const values=Uint32Array.from(data);
      const buffer=dev.createBuffer({size:values.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
      dev.queue.writeBuffer(buffer,0,values);
      return buffer;
    }
    function readBuffer(size){return dev.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});}
    async function makePipeline(code,entry){
      const module=dev.createShaderModule({code});
      const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error');
      if(errors.length)throw Error(JSON.stringify(errors.map(e=>[e.lineNum,e.message])));
      return dev.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:entry}});
    }
    const target=dev.createTexture({size:[width,height,1],format:r.format,usage:GPUTextureUsage.RENDER_ATTACHMENT});
    const view=target.createView();
    const ntx=Math.ceil(width/16),nty=Math.ceil(height/16),nt=ntx*nty;
    const fbBytes=width*height*16;
    const capture=readBuffer(2*fbBytes);
    const ids=shapes[0].tiles.map(t=>t.id);
    const idSet=new Set(ids);
    const coords=id=>[id%ntx,Math.floor(id/ntx)];
    let submittedSlots=0,activeSplatCount=0;
    for(const camera of [...Array(8).fill(cams[0]),...cams]){
      const {enc,activeSplatCount:n,tsMask}=r.encodeSingleDisplayFrame(params,camera,obs,view,false,false,false);
      if(tsMask!==0||r.obsU32[62]!==1||r.obsF32[48]!==1)throw Error('Expected untimed native Mode A pinhole frame');
      submittedSlots=r.obsU32[60];
      activeSplatCount=n;
      dev.queue.submit([enc.finish()]);
      await dev.queue.onSubmittedWorkDone();
    }

    const metaRead=readBuffer(20*nt);
    let meta;
    try {
      const enc=dev.createCommandEncoder();
      enc.copyBufferToBuffer(r.tileCountsBuf,0,metaRead,0,8*nt);
      enc.copyBufferToBuffer(r.tileCapsBuf,0,metaRead,8*nt,4*nt);
      enc.copyBufferToBuffer(r.tileOffsetsBuf,0,metaRead,12*nt,4*nt);
      enc.copyBufferToBuffer(r.tileCursorsBuf,0,metaRead,16*nt,4*nt);
      dev.queue.submit([enc.finish()]);
      await metaRead.mapAsync(GPUMapMode.READ);
      meta=new Uint32Array(metaRead.getMappedRange().slice(0));
      metaRead.unmap();
    } finally {
      metaRead.destroy();
    }
    const localMeta=(id)=>({
      id,xy:coords(id),rawMulti:meta[2*id],rawSingle:meta[2*id+1],cap:meta[2*nt+id]&8191,
      retained:meta[2*nt+id]>>>13,offset:meta[3*nt+id],cursor:meta[4*nt+id],
    });
    const tiles=ids.map(localMeta);
    for(const [i,t] of tiles.entries()){
      const e=shapes[0].tiles[i];
      if(t.cap!==e.cap||t.cursor!==e.cursor||t.rawMulti!==e.rawMulti||t.rawSingle!==e.rawSingle||
         t.retained!==t.cap||t.cursor<=t.cap||t.offset*4+4*t.cap>r.tileEntriesBuf.size) {
        throw Error('Actual stock tile is not the observed pressure fixture');
      }
    }
    const byOffset=tiles.toSorted((a,b)=>a.offset-b.offset);
    if(byOffset[0].offset+byOffset[0].cap>byOffset[1].offset)throw Error('Overlapping two target ranges');
    const adjacent=new Set();
    for(const id of ids){
      const [tx,ty]=coords(id);
      for(let y=ty-1;y<=ty+1;y++)for(let x=tx-1;x<=tx+1;x++){
        if(x<0||x>=ntx||y<0||y>=nty)continue;
        const n=y*ntx+x;
        if(!idSet.has(n)&&localMeta(n).cursor<=localMeta(n).cap) adjacent.add(n);
      }
    }
    const neighborMeta=[...adjacent].sort((a,b)=>a-b).map(localMeta);
    if(!neighborMeta.length)throw Error('No adjacent no-overflow control tile');

    const inputWords=await (async()=>{
      const sum=tiles.reduce((a,t)=>a+t.retained,0);
      const stage=readBuffer(sum*4);
      try {
        const enc=dev.createCommandEncoder();let k=0;
        for(const tile of tiles){
          enc.copyBufferToBuffer(r.tileEntriesBuf,tile.offset*4,stage,k*4,tile.retained*4);
          k+=tile.retained;
        }
        dev.queue.submit([enc.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const read=Array.from(new Uint32Array(stage.getMappedRange()));
        stage.unmap();
        let pos=0;
        return tiles.map(tile=>{const words=read.slice(pos,pos+tile.retained);pos+=tile.retained;return words;});
      } finally {stage.destroy();}
    })();

    const replay=await makePipeline(shaders[0],'collect_inverse');
    const LIMIT=4096;
    async function verifyFreshRecords(){
      const arg=makeData([ids[0],ids[1],0,LIMIT],GPUBufferUsage.UNIFORM);
      const counter=makeData([0,0,0,0],GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
      const list=dev.createBuffer({size:2*LIMIT*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const stage=readBuffer(16+list.size);
      try {
        const bind=dev.createBindGroup({layout:replay.getBindGroupLayout(0),entries:[
          {binding:0,resource:{buffer:r.obsBuf}},{binding:1,resource:{buffer:r.tileBoundsBuf}},
          {binding:2,resource:{buffer:r.tileCountsBuf}},{binding:3,resource:{buffer:r.tileCapsBuf}},
          {binding:4,resource:{buffer:r.splatsBuf}},{binding:5,resource:{buffer:arg}},
          {binding:6,resource:{buffer:list}},{binding:7,resource:{buffer:counter}},
        ]});
        const enc=dev.createCommandEncoder();
        const pass=enc.beginComputePass();
        pass.setPipeline(replay);pass.setBindGroup(0,bind);
        pass.dispatchWorkgroups(Math.ceil(submittedSlots/64),2);
        pass.end(); enc.copyBufferToBuffer(counter,0,stage,0,16);enc.copyBufferToBuffer(list,0,stage,16,list.size);
        dev.queue.submit([enc.finish()]);await stage.mapAsync(GPUMapMode.READ);
        const words=new Uint32Array(stage.getMappedRange());
        if(words[2]||words[3])throw Error('Truncated live candidate check');
        const verified=[];
        for(const [index,id] of ids.entries()) {
          const wanted=shapes[0].tiles[index];
          if(wanted.cursor!==words[index])throw Error('Fresh cursor count disagrees');
          const rows=[];
          for(let j=0;j<words[index];j++){
            const k=4+index*LIMIT*4+j*4;
            rows.push([...words.subarray(k,k+4)]);
          }
          rows.sort((a,b)=>(a[0]&0x7ffff)-(b[0]&0x7ffff));
          const digest=await hash(new Uint8Array(Uint32Array.from(rows.flat()).buffer));
          if(digest!==wanted.fullRecordSha256)throw Error('Fresh actual eligible set changed '+id);
          verified.push({id,eligible:rows.length,sha256:digest});
        }
        stage.unmap();
        return verified;
      } finally{[arg,counter,list,stage].forEach(b=>b.destroy());}
    }
    const eligible=await verifyFreshRecords();

    async function snapshot(raster){
      const enc=dev.createCommandEncoder();
      if(raster) {
        const pass=enc.beginComputePass();
        pass.setPipeline(r.rasterTilesPipe);
        pass.setBindGroup(0,r.rasterBg);
        pass.dispatchWorkgroups(ntx,nty,1);
        pass.end();
      }
      enc.copyBufferToBuffer(r.fgEmissionBuf,0,capture,0,fbBytes);
      enc.copyBufferToBuffer(r.fgTransBuf,0,capture,fbBytes,fbBytes);
      dev.queue.submit([enc.finish()]);
      await capture.mapAsync(GPUMapMode.READ);
      const bytes=capture.getMappedRange().slice(0);
      capture.unmap();
      return bytes;
    }

    function commitNativeList(words) {
      for(const [i,t] of tiles.entries()){
        const row=words[i];
        if(row.length!==t.cap||row.some((x,j)=>j>0&&row[j-1]>=x))throw Error('Unsafe packed writeback list');
        dev.queue.writeBuffer(r.tileEntriesBuf,t.offset*4,Uint32Array.from(row));
      }
    }
    function tileData(image,id){
      const source=new Uint32Array(image);
      const [tx,ty]=coords(id);
      const values=[];
      for(const offset of [0,fbBytes/4]){
        for(let y=ty*16;y<Math.min(ty*16+16,height);y++){
          const start=offset+4*(y*width+tx*16);
          const stop=start+4*Math.min(16,width-tx*16);
          values.push(...source.subarray(start,stop));
        }
      }
      return values;
    }
    async function pairedDelta(a,b,selected){
      const orig=new Uint32Array(a),updated=new Uint32Array(b);
      const ar=new Float32Array(a),br=new Float32Array(b);
      const permuted=new Set(selected);
      const outside={pixels:0,words:0};
      const onscreen={l1:[0,0,0],sumOld:[0,0,0],sumNew:[0,0,0],pixels:0};
      for(let y=0;y<height;y++)for(let x=0;x<width;x++){
        const i=4*(y*width+x);
        const hit=permuted.has((y>>4)*ntx+(x>>4));
        if(!hit){
          let k=0;
          for(let j=0;j<4;j++){
            k+=Number(orig[i+j]!==updated[i+j])+Number(orig[fbBytes/4+i+j]!==updated[fbBytes/4+i+j]);
          }
          outside.words+=k;if(k)outside.pixels++;
        } else {
          onscreen.pixels++;
          for(let j=0;j<3;j++){
            onscreen.sumOld[j]+=ar[i+j];onscreen.sumNew[j]+=br[i+j];onscreen.l1[j]+=Math.abs(ar[i+j]-br[i+j]);
          }
        }
      }
      return {outside,inside:onscreen};
    }
    const baseline=await snapshot(false);
    const checkUnmodified=await snapshot(true);
    const baselineHash=await hash(new Uint8Array(baseline));
    if(baselineHash!==await hash(new Uint8Array(checkUnmodified)))throw Error('Raster-only control changed stock pixels');

    const stagePipe=await makePipeline(shaders[1],'select_and_stage');
    const commitPipe=await makePipeline(shaders[2],'validate_sort_commit');
    async function exactRepair(shape,original){
      const desc=[],records=[],words=[],offsets=[];
      for(const [i,t] of shape.tiles.entries()){
        const initial=original[i];
        if(initial.length!==t.cap)throw Error('Wrong pressure-stock preimage length');
        const recOffset=records.length/5;
        const dst=words.length;
        desc.push(recOffset,t.cursor,t.cursor,t.cap,t.rawMulti,t.rawSingle,dst,0);
        records.push(...t.records);
        words.push(...initial,0x11aa11aa,0x22bb22bb);
        offsets.push(dst);
      }
      const a=makeData(desc,GPUBufferUsage.STORAGE),b=makeData(records,GPUBufferUsage.STORAGE);
      const output=makeData(words,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
      const telemetry=dev.createBuffer({size:32,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
      const stage=dev.createBuffer({size:words.length*4,usage:GPUBufferUsage.STORAGE});
      const flags=dev.createBuffer({size:8,usage:GPUBufferUsage.STORAGE});
      const read=readBuffer(words.length*4+32);
      try {
        const bindings=[
          dev.createBindGroup({layout:stagePipe.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:a}},{binding:1,resource:{buffer:b}},
            {binding:2,resource:{buffer:output}},{binding:3,resource:{buffer:telemetry}},{binding:4,resource:{buffer:stage}},
          ]}),
          dev.createBindGroup({layout:commitPipe.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:a}},{binding:2,resource:{buffer:output}},
            {binding:3,resource:{buffer:telemetry}},{binding:4,resource:{buffer:stage}},{binding:5,resource:{buffer:flags}},
          ]}),
        ];
        const enc=dev.createCommandEncoder();
        for(const [i,pipe] of [stagePipe,commitPipe].entries()){
          const pass=enc.beginComputePass();
          pass.setPipeline(pipe);pass.setBindGroup(0,bindings[i]);pass.dispatchWorkgroups(2);pass.end();
        }
        enc.copyBufferToBuffer(output,0,read,0,words.length*4);
        enc.copyBufferToBuffer(telemetry,0,read,words.length*4,32);
        dev.queue.submit([enc.finish()]);await read.mapAsync(GPUMapMode.READ);
        const got=new Uint32Array(read.getMappedRange());
        const rows=[];
        for(const [i,t] of shape.tiles.entries()){
          const at=offsets[i],row=Array.from(got.subarray(at,at+t.cap));
          const status=Array.from(got.subarray(words.length+4*i,words.length+4*i+4));
          if(status[0]!==1||status[1]!==t.quota[0]||status[3]!==t.quota[1]||
             row.some((x,j)=>x!==t.expected[j])||got[at+t.cap]!==0x11aa11aa||got[at+t.cap+1]!==0x22bb22bb) {
             throw Error('Actual staged repair disagrees with independent CPU oracle');
          }
          rows.push({id:t.id,words:row,status});
        }
        read.unmap();
        return rows;
      } finally {[a,b,output,telemetry,stage,flags,read].forEach(b=>b.destroy());}
    }

    const cases=[];
    let restoredHash=null;
    let runError=null;
    try {
      for(const shape of shapes) {
        const beforeWords=shape.tiles.map((t,i)=>t.initial??inputWords[i]);
        const repair=await exactRepair(shape,beforeWords);
        commitNativeList(beforeWords);
        const before=await snapshot(true);
        const beforeDelta=await pairedDelta(baseline,before,ids);
        if(beforeDelta.outside.words)throw Error('Stock perturbation changed a non-target tile');
        commitNativeList(repair.map(t=>t.words));
        const after=await snapshot(true);
        const afterDelta=await pairedDelta(baseline,after,ids);
        if(afterDelta.outside.words)throw Error('Repair changed a non-target tile');
        const within=await pairedDelta(before,after,ids);
        const neighbors=[];
        for(const t of neighborMeta){
          const original=tileData(baseline,t.id),actual=tileData(after,t.id);
          if(original.some((w,i)=>w!==actual[i]))throw Error('Non-overflow neighbor mismatch');
          const f=new Float32Array(Uint32Array.from(actual).buffer);
          const total=[0,0,0];
          for(let i=0;i<f.length/2;i+=4)for(let j=0;j<3;j++)total[j]+=f[i+j];
          neighbors.push({id:t.id,emittedBandSums:total,signedBandDelta:[0,0,0],exactBytes:true});
        }
        cases.push({name:shape.name,beforeWords,repair,beforeDelta,afterDelta,within,neighbors,
          beforeTilePixels:tiles.map(t=>tileData(before,t.id)),afterTilePixels:tiles.map(t=>tileData(after,t.id))});
      }
    } catch(error) {
      runError=String(error);
    } finally {
      commitNativeList(inputWords);
      const restored=await snapshot(true);
      restoredHash=await hash(new Uint8Array(restored));
      capture.destroy();
      target.destroy();
    }
    return {submittedSlots,activeSplatCount,tiles,neighborMeta,eligible,inputWords,baselineHash,
      restoredHash,originalRasterControl:true,cases,runError};
  },{cams,shapes,shaders,width,height,seed});

  function write(name,array){
    const buffer=Buffer.from(Uint32Array.from(array).buffer);
    fs.writeFileSync(path.join(out,name),buffer,{mode:0o600});
    return {file:name,sha256:sha(buffer),bytes:buffer.length};
  }
  report.cases=result.cases.map((r,index)=>({
    name:r.name,beforeDelta:r.beforeDelta,afterDelta:r.afterDelta,within:r.within,neighbors:r.neighbors,
    beforeLists:r.beforeWords.map((w,t)=>write(`case-${index}-before-list-${t}.u32`,w)),
    finalLists:r.repair.map((t,i)=>({id:t.id,status:t.status,...write(`case-${index}-repair-list-${i}.u32`,t.words)})),
    beforePixels:r.beforeTilePixels.map((w,t)=>write(`case-${index}-before-pixels-${t}.u32`,w)),
    afterPixels:r.afterTilePixels.map((w,t)=>write(`case-${index}-after-pixels-${t}.u32`,w)),
  }));
  report.native={submittedSlots:result.submittedSlots,activeSplatCount:result.activeSplatCount,tiles:result.tiles,
    adjacentNonOverflow:result.neighborMeta,eligible:result.eligible,baselineHash:result.baselineHash,
    restoredHash:result.restoredHash,originalRasterControl:result.originalRasterControl,
    originalWords:result.inputWords.map((words,i)=>write(`stock-original-list-${i}.u32`,words)),runError:result.runError};
  assert.equal(result.runError,null);
  assert.equal(result.restoredHash,result.baselineHash);
  assert.equal(report.cases.length,shapes.length);
  for(let i=1;i<report.cases.length;i++){
    assert.deepEqual(report.cases[i].afterPixels.map(t=>t.sha256),report.cases[0].afterPixels.map(t=>t.sha256));
    assert.deepEqual(report.cases[i].finalLists.map(t=>t.sha256),report.cases[0].finalLists.map(t=>t.sha256));
  }
  assert.deepEqual(report.errors,[]);
  report.validation=true;
  console.log('Exact native-shaped staged repair across',report.cases.length,'stock input orders,',
              report.native.adjacentNonOverflow.length,'adjacent non-overflow tiles preserved and stock restored.');
} catch (error) {
  report.errors.push(String(error).slice(0,1000));
  throw error;
} finally {
  fs.writeFileSync(path.join(out,'raw.json'),JSON.stringify(report,null,2)+'\n',{mode:0o600});
  await browser.close();
}
