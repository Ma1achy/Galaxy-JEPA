import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';

const {chromium}=createRequire(resolve('candidate/web/package.json'))('@playwright/test');
const plan=JSON.parse(readFileSync('native-plan.json'));
const expected=JSON.parse(readFileSync('expected.json'));
assert.equal(expected.exact,true);
const [stock,candidate]=process.argv.slice(2).map(p=>'http://127.0.0.1:'+p+'/');
const option='?tileOverflow=deterministic';
const matrix=[
  ['stock',stock,false,false],
  ['default-off',candidate,false,true],
  ['opt-no-request',candidate+option,true,false],
  ['status-requests',candidate+option,true,true],
  ['fault-control',candidate+option,true,true],
];
const rows={},errors=[],output={rows,errors,exact:false};
const save=()=>writeFileSync(process.env.FILTER?'native-partial.json':'native.json',JSON.stringify(output,null,2)+'\n');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist',
]});
try{
 for(const [label,url,opt,request] of matrix){
  if(process.env.FILTER&&!label.includes(process.env.FILTER))continue;
  const page=await browser.newPage({viewport:{width:1000,height:900}});
  page.on('pageerror',e=>errors.push(label+' '+String(e)));
  page.on('console',m=>{
    if(m.type()==='error'&&!m.location().url.endsWith('/favicon.ico'))errors.push(label+' '+m.text());
    if(m.type()==='warning'&&m.text().includes('overflow unavailable'))errors.push(label+' '+m.text());
  });
  await page.addInitScript(readback=>{
    const raf=window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame=cb=>raf(t=>{if(!window.__hold)cb(t);});window.__hold=true;
    if(readback){
      const create=GPUDevice.prototype.createBuffer;
      GPUDevice.prototype.createBuffer=function(opts){
        if(opts.usage&GPUBufferUsage.STORAGE)opts={...opts,usage:opts.usage|GPUBufferUsage.COPY_SRC};
        return create.call(this,opts);
      };
    }
  },opt&&request);
  try{
    await page.goto(url,{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device,undefined,{polling:50});
    const row=await page.evaluate(async({plan,opt,request,label})=>{
      const v=window.__galaxyViewer,r=window.__galaxyRenderer,d=r.device;
      const pool=r.packedTileOverflow;
      const need=(ok,msg)=>{if(!ok)throw Error(msg);};
      need(Boolean(pool)===opt,'Wrong native pool state');
      v.setGuiVisible(false);v.setContinuousRender(false);v.setPreset(plan.preset);
      v.setParams({seed:plan.seed,nFgStars:0,...plan.parameterPatch});v.setObs(plan.observation);
      v.setCameraMode(plan.camera.mode);v.setCamera(plan.camera);
      const {width:w,height:h}=plan.camera, tiles=Math.ceil(w/16)*Math.ceil(h/16),capBytes=tiles*4;
      const stamp=[],seenMeta=[],counts={statusCopies:0,frameEncodes:0,otherSubmissions:0};
      const tags=new WeakMap(),commands=new WeakMap();
      const originalFinish=GPUCommandEncoder.prototype.finish;
      const originalCopy=GPUCommandEncoder.prototype.copyBufferToBuffer;
      const originalSubmit=d.queue.submit;
      const originalPass=r.encodeTileRadiativePasses;
      const U=GPUBufferUsage;
      let action=null;
      function synchronously(k,fn){
        need(action===null,'Re-entrant client action');
        action=k;
        try{return fn();}finally{action=null;}
      }
      GPUCommandEncoder.prototype.finish=function(...args){
        const result=originalFinish.apply(this,args);
        if(tags.has(this))commands.set(result,tags.get(this));
        return result;
      };
      GPUCommandEncoder.prototype.copyBufferToBuffer=function(src,from,dst,to,size){
        if(pool&&src===pool.dispatch){
          need(from===32&&to===0&&size===32,'Unexpected overflow status copy bytes');
          tags.set(this,{kind:'read-status',label:action});counts.statusCopies++;
        }
        return originalCopy.call(this,src,from,dst,to,size);
      };
      d.queue.submit=function(cmds){
        for(const cmd of cmds){
          const s=commands.get(cmd);
          if(s)stamp.push({...s,order:stamp.length});
          else counts.otherSubmissions++;
        }
        return originalSubmit.call(this,cmds);
      };
      r.encodeTileRadiativePasses=function(enc,...args){
        const result=originalPass.call(this,enc,...args);
        counts.frameEncodes++;
        tags.set(enc,{kind:'frame',label:action});
        if(opt&&request){
          const m=d.createBuffer({size:2*capBytes,usage:U.COPY_DST|U.MAP_READ});
          enc.copyBufferToBuffer(r.tileCapsBuf,0,m,0,capBytes);
          enc.copyBufferToBuffer(r.tileCursorsBuf,0,m,capBytes,capBytes);
          seenMeta.push({label:action,m});
        }
        return result;
      };

      const read=(label)=>synchronously(label,()=>v.readTileOverflowStatus());
      const frame=(label,stage)=>synchronously(label,()=>v.renderSceneLinearB64({
        width:w,height:h,stage,geometryPolicy:'literal',
      }));
      const statuses={},results={},metadata={};
      const bytes=async raw=>Uint8Array.from(atob((await raw).b64),c=>c.charCodeAt(0));
      const hash=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),
        x=>x.toString(16).padStart(2,'0')).join('');
      d.pushErrorScope('validation');
      try{
        if(request)statuses.cold=await read('cold');
        results['raster1']=await frame('raster1','raster');
        if(label==='status-requests'){
          // Intentionally request the three reads without waiting for any frame
          // or status Promise to finish mapping. The queue must fix ownership.
          const p1=frame('raster2','raster'),s1=read('raster2');
          const p2=frame('scene1','scene'),s2=read('scene1');
          const p3=frame('scene2','scene'),s3=read('scene2');
          statuses.scene2=await s3;statuses.scene1=await s2;statuses.raster2=await s1;
          results.scene2=await p3;results.scene1=await p2;results.raster2=await p1;

          // Keep compiled record/staged capacities; make the eligible native
          // destination interval deliberately smaller than the observed frame.
          d.queue.writeBuffer(pool.limits,0,new Uint32Array([256,1<<20,1<<20,1]));
          const tooMany=frame('small-logical-cap','scene'),cap=read('small-logical-cap');
          statuses.capacity=await cap;results.capacity=await tooMany;
          d.queue.writeBuffer(pool.limits,0,new Uint32Array([256,1<<20,1<<20,r.maxTilePairs]));

          const rejected=d.createCommandEncoder();
          need(pool.encode(rejected,pool.previous,65_537)===false,'Host viewport path accepted illegal worklist extent');
          d.queue.submit([rejected.finish()]);
          statuses.viewport=await read('viewport');
        }else{
          results.raster2=await frame('raster2','raster');
          if(opt){
            results.scene1=await frame('scene1','scene');
            if(label==='fault-control'){
              // Change one collected rank through real compute before the
              // selector. Do not forge the native planner, gate or readback.
              const shader=d.createShaderModule({code:`@group(0) @binding(0) var<storage,read_write> records:array<u32>;
                @compute @workgroup_size(1) fn inject() { records[1] ^= 1u; }`});
              const mutate=await d.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint:'inject'}});
              const bg=d.createBindGroup({layout:mutate.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:pool.records}}]});
              const encode=pool.encode;
              let injected=0;
              pool.encode=function(enc,...args){
                let stage=0;
                const pass=enc.beginComputePass;
                enc.beginComputePass=function(...desc){
                  if(stage++===2){
                    const p=pass.call(this);
                    p.setPipeline(mutate);p.setBindGroup(0,bg);p.dispatchWorkgroups(1);p.end();injected++;
                  }
                  return pass.apply(this,desc);
                };
                try{return encode.call(this,enc,...args);}finally{enc.beginComputePass=pass;}
              };
              try{
                const f=frame('rank-fault','scene'),s=read('rank-fault');
                statuses.rankFault=await s;results.rankFault=await f;
              }finally{pool.encode=encode;}
              need(injected===1,'Rank fault did not run once');
            }else results.scene2=await frame('scene2','scene');
          }
          if(request&&label==='default-off')statuses.after=await read('default-after');
        }
        for(const {label,m} of seenMeta){
          await m.mapAsync(GPUMapMode.READ);
          const v=new Uint32Array(m.getMappedRange()),c=v.subarray(0,tiles),x=v.subarray(tiles);
          let pressureTiles=0,eligibleRecords=0,stagedWords=0;
          for(let i=0;i<tiles;i++){
            if(x[i]>c[i]){pressureTiles++;eligibleRecords+=x[i];stagedWords+=c[i];}
          }
          metadata[label]={pressureTiles,eligibleRecords,stagedWords,capsSha:await hash(c),cursorSha:await hash(x)};
          m.unmap();m.destroy();
        }
        const invalid=await d.popErrorScope();need(!invalid,invalid?.message);
        const imageHashes={};
        for(const [label,result] of Object.entries(results))imageHashes[label]=await hash(await bytes(result));
        return {statuses,stamp,counts,metadata,imageHashes};
      }finally{
        GPUCommandEncoder.prototype.finish=originalFinish;
        GPUCommandEncoder.prototype.copyBufferToBuffer=originalCopy;
        d.queue.submit=originalSubmit;r.encodeTileRadiativePasses=originalPass;
      }
    },{plan,opt,request,label});
    assert.equal(row.imageHashes.raster2,plan.native.none.rawOrdinaryHash,label+' matched stock no-pressure raster');
    if(label==='opt-no-request'||label==='status-requests'){
      assert.equal(row.imageHashes.scene2,expected.rows['packed-live'].pressure.planar);
    }
    if(label==='stock'||label==='default-off'||label==='opt-no-request')assert.equal(row.counts.statusCopies,0);
    if(label==='default-off'){
      assert.deepEqual(row.statuses,{
        cold:{kind:'unavailable',reason:'disabled'},after:{kind:'unavailable',reason:'disabled'},
      });
    }
    function compareDemand(observed,independent,clipped=false){
      const keys=['pressureTiles','eligibleRecords','stagedWords'];
      for(const key of keys){
        const wanted=clipped&&key==='eligibleRecords'?2:independent[key];
        assert.equal(observed[key],wanted,key+' matches actual caps/cursors or cap sentinel');
      }
      assert.equal(observed.countsClipped,clipped);
    }
    if(label==='status-requests'){
      writeFileSync('status-before-oracle.json',JSON.stringify(row,null,2)+'\n');
      assert.deepEqual(row.statuses.cold,{kind:'unavailable',reason:'not-rendered'});
      assert.deepEqual(row.statuses.raster2,{kind:'no-pressure'});
      assert.equal(row.metadata.raster2.pressureTiles,0);
      for(const s of ['scene1','scene2']){
        const actual=row.metadata[s],status=row.statuses[s];
        if(actual.pressureTiles===0){assert.deepEqual(status,{kind:'no-pressure'});continue;}
        assert.equal(status.kind,'applied');
        assert.equal(status.committedTiles,actual.pressureTiles);
        compareDemand(status.demand,actual);
      }
      assert.equal(row.statuses.scene2.kind,'applied');
      assert.equal(row.statuses.scene2.committedTiles,31);
      assert.deepEqual(row.stamp.filter(x=>x.label==='raster2'||x.label==='scene1'||x.label==='scene2')
        .map(({kind,label})=>[kind,label]),
         ['raster2','scene1','scene2'].flatMap(l=>[['frame',l],['read-status',l]]));
      const cap=row.statuses.capacity;
      assert.equal(cap.kind,'cap-ineligible');assert.equal(cap.reason,'planner');
      compareDemand(cap.demand,row.metadata['small-logical-cap']);
      assert.deepEqual(row.statuses.viewport,{kind:'cap-ineligible',reason:'viewport'});
      assert.equal(row.counts.statusCopies,4);
    }
    if(label==='fault-control'){
      assert.equal(row.statuses.rankFault.kind,'gate-invalid');
      compareDemand(row.statuses.rankFault.demand,row.metadata['rank-fault']);
      assert.equal(row.counts.statusCopies,1);
    }
    rows[label]=row;save();
    console.log(label,row.counts.statusCopies,row.imageHashes.scene2??'-',JSON.stringify(row.statuses));
  }finally{await page.close();}
 }
 assert.deepEqual(errors,[]);
 output.exact=!process.env.FILTER;
}finally{save();await browser.close();}
