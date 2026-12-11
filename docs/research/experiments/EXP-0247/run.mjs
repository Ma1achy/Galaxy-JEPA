import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {createRequire} from 'node:module';
const [dependencyRoot,port]=process.argv.slice(2);
const {chromium}=createRequire(resolve(dependencyRoot,'package.json'))('@playwright/test');
const hash=b=>createHash('sha256').update(b).digest('hex');
const digestPath=name=>hash(readFileSync(name));
for(const line of readFileSync('source.sha256','utf8').trim().split('\n')){
  const [value,path]=line.split(/\s+/);assert.equal(digestPath(path),value);
}
const fixtures=JSON.parse(readFileSync('fixtures.json'));
for(const row of Object.values(fixtures)){
  for(const {path,sha256} of Object.values(row.paths))assert.equal(digestPath(path),sha256);
}
const include=readFileSync('splat-types.wgsl','utf8');
const sourceFiles={
  stock:'tile-sort.wgsl',short:'cohorts/short.wgsl',large:'cohorts/remaining.wgsl',route:'classify.wgsl',
};
const sources=Object.fromEntries(Object.entries(sourceFiles).map(([tag,file])=>[tag,readFileSync(file,'utf8')
  .replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/gm,include)]));
const out={exact:false,parity:{},timing:{},fixtureSha:digestPath('fixtures.json')};
const save=()=>writeFileSync('native.json',JSON.stringify(out,null,2)+'\n');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist',
]});
try{
  const page=await browser.newPage();
  await page.goto('http://127.0.0.1:'+port+'/');
  const cases=Object.entries(fixtures);
  for(const stage of ['parity','timing']){
    for(const [label,c] of cases){
      if(stage==='timing'&&label==='bounds')continue;
      const result=await page.evaluate(async({c,sources,stage})=>{
        const assert=(ok,msg)=>{if(!ok)throw Error(msg);};
        const gpu=await navigator.gpu.requestAdapter();
        assert(gpu,'No WebGPU adapter');
        const tsSupported=gpu.features.has('timestamp-query');
        const device=await gpu.requestDevice({requiredFeatures:tsSupported?['timestamp-query']:[]});
        const limits=device.limits;
        assert(c.n<=limits.maxComputeWorkgroupsPerDimension,'Native tile dispatch limit');
        assert(c.entries*8<=limits.maxStorageBufferBindingSize,'Native tile entry binding limit');
        assert(c.entries*8<=limits.maxBufferSize,'Native tile entry buffer limit');
        assert(limits.maxComputeInvocationsPerWorkgroup>=256&&limits.maxComputeWorkgroupStorageSize>=16384,'Native sort workgroup limits');
        device.pushErrorScope('validation');
        device.pushErrorScope('out-of-memory');
        const usage=GPUBufferUsage;
        const buf=(size,flags)=>device.createBuffer({size,usage:flags});
        const put=(data,flags)=>{
          const b=buf(data.byteLength,flags|usage.COPY_DST);
          device.queue.writeBuffer(b,0,data);
          return b;
        };
        async function content(path){
          const r=await fetch(path);assert(r.ok,path+' fetch '+r.status);return await r.arrayBuffer();
        }
        const h=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),
          x=>x.toString(16).padStart(2,'0')).join('');
        const arrays=new Uint32Array(await content(c.paths.arrays.path));
        const inputEntries=await content(c.paths.entries.path);
        assert(await h(inputEntries)===c.paths.entries.sha256,'Browser entries checksum');
        assert(await h(arrays)===c.paths.arrays.sha256,'Browser arrays checksum');
        const obsData=new Float32Array(64);
        obsData[34]=c.n; // ObsUniform tile_cfg.z (34 × 4 bytes).
        const obs=put(obsData,usage.UNIFORM);
        const routerCfg=put(new Uint32Array([c.n,0,0,0]),usage.UNIFORM);
        const offsets=put(arrays.subarray(0,c.n),usage.STORAGE);
        const cursors=put(arrays.subarray(c.n,2*c.n),usage.STORAGE);
        const rawCaps=arrays.subarray(2*c.n);
        const stockCaps=put(rawCaps,usage.COPY_SRC);
        const stockEntries=put(inputEntries,usage.COPY_SRC);
        const caps=buf(stockCaps.size,usage.STORAGE|usage.COPY_SRC|usage.COPY_DST);
        const entries=buf(stockEntries.size,usage.STORAGE|usage.COPY_SRC|usage.COPY_DST);
        const header=new Uint32Array([0,1,1,0xb9bd8bb1,0,1,1,0xa87ab607]);
        const jobBase=new Uint32Array(8+c.n+7).fill(0xba4374d7);
        jobBase.set(header);
        const base=put(jobBase,usage.COPY_SRC);
        const jobs=buf(base.size,usage.STORAGE|usage.INDIRECT|usage.COPY_DST|usage.COPY_SRC);
        const programs={};
        for(const [tag,code] of Object.entries(sources)){
          const module=device.createShaderModule({code});
          const info=await module.getCompilationInfo();
          assert(!info.messages.some(m=>m.type==='error'),tag+' '+JSON.stringify(info.messages.map(m=>m.message)));
          const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:tag==='route'?'route':'main'}});
          const resources=tag==='route'?[routerCfg,caps,jobs]:[obs,offsets,cursors,caps,entries,...tag==='stock'?[]:[jobs]];
          const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
            entries:resources.map((buffer,binding)=>({binding,resource:{buffer}}))});
          programs[tag]={pipeline,group};
        }
        const prep=(e,route)=>{
          e.copyBufferToBuffer(stockCaps,0,caps,0,caps.size);
          e.copyBufferToBuffer(stockEntries,0,entries,0,entries.size);
          if(route)e.copyBufferToBuffer(base,0,jobs,0,jobs.size);
        };
        const run=(e,tag,timestamps)=>{
          const work=e.beginComputePass({timestampWrites:timestamps});
          const {pipeline,group}=programs[tag];work.setPipeline(pipeline);work.setBindGroup(0,group);
          if(tag==='stock')work.dispatchWorkgroups(c.n);
          else if(tag==='route')work.dispatchWorkgroups(Math.ceil(c.n/64));
          else work.dispatchWorkgroupsIndirect(jobs,tag==='short'?0:16);
          work.end();
        };
        function checkRouter(v){
          const v32=new Uint32Array(v);
          const small=v32[0],large=v32[4];
          assert(small===c.short&&large===c.n-c.short,'Wrong router split');
          for(const i of [1,2,3,5,6,7])assert(v32[i]===header[i],'Router changed header guard '+i);
          for(let i=c.n+8;i<v32.length;i++)assert(v32[i]===jobBase[i],'Router wrote beyond tile list');
          const seen=new Uint8Array(c.n);
          for(let i=0;i<c.n;i++){
            const key=v32[8+i];
            assert(key<c.n&&!seen[key]++,'Router duplicate or out of range '+key);
            assert((rawCaps[key]<=128)===(i<small),'Router assigned wrong width');
          }
          assert(seen.every(x=>x===1),'Router lost tile IDs');
          return {small,large,tailWords:v32.length-c.n-8};
        }
        async function capture(label,route,reset=true){
          const e=device.createCommandEncoder();
          if(reset)prep(e,route);
          route?['route','short','large'].forEach(tag=>run(e,tag)):run(e,'stock');
          const bufs=[entries,caps,...route?[jobs]:[]];
          const pending=bufs.map(b=>{
            const out=buf(b.size,usage.COPY_DST|usage.MAP_READ);
            e.copyBufferToBuffer(b,0,out,0,b.size);return out;
          });
          device.queue.submit([e.finish()]);
          const reads=await Promise.all(pending.map(async b=>{
            await b.mapAsync(GPUMapMode.READ);
            const raw=b.getMappedRange().slice();b.unmap();b.destroy();return raw;
          }));
          const counts=[await h(reads[0]),await h(reads[1])];
          assert(counts[0]===c.afterEntriesSha,label+' complete native entries mismatch '+counts[0]);
          assert(counts[1]===c.afterCapsSha,label+' complete native caps mismatch '+counts[1]);
          return {counts,route:route?checkRouter(reads[2]):null};
        }
        const captures={},times=[];
        if(stage==='parity'){
          for(const [label,route] of [['stock-a',false],['stock-b',false],['merged',true],['restored',false]]){
            captures[label]=await capture(label,route);
          }
        }else{
          assert(tsSupported,'Timestamp-query unavailable');
          const order=Array.from({length:5},()=>[false,true,true,false]).flat();
          const query=device.createQuerySet({type:'timestamp',count:order.length*6});
          const e=device.createCommandEncoder();
          const encode=(merged,index)=>{
            prep(e,merged);
            if(merged){
              ['route','short','large'].forEach((tag,stage)=>{
                const pos=6*index+2*stage;
                run(e,tag,index<0?undefined:{
                  querySet:query,beginningOfPassWriteIndex:pos,endOfPassWriteIndex:pos+1,
                });
              });
            }else{
              run(e,'stock',index<0?undefined:{
                querySet:query,beginningOfPassWriteIndex:6*index,endOfPassWriteIndex:6*index+5,
              });
            }
          };
          [false,true,true,false].forEach(opt=>encode(opt,-1));
          order.forEach(encode);
          const size=8*6*order.length;
          const saved=buf(size,usage.QUERY_RESOLVE|usage.COPY_SRC);
          const mapped=buf(size,usage.COPY_DST|usage.MAP_READ);
          e.resolveQuerySet(query,0,6*order.length,saved,0);
          e.copyBufferToBuffer(saved,0,mapped,0,size);
          device.queue.submit([e.finish()]);
          await mapped.mapAsync(GPUMapMode.READ);
          const stamp=new BigUint64Array(mapped.getMappedRange());
          for(const [index,merged] of order.entries()){
            const mark=Array.from(stamp.subarray(6*index,6*index+6),v=>v);
            const diff=(x,y)=>Number(mark[y]-mark[x]);
            const total=diff(0,5);
            assert(Number.isSafeInteger(total)&&total>0,'Timestamp total unavailable');
            times.push({merged,total,router:merged?diff(0,1):null,
              short:merged&&c.short?diff(2,3):null,large:merged&&c.short<c.n?diff(4,5):null});
          }
          mapped.unmap();
          captures['merged-after']=await capture('merged-after',true);
          captures['restore-after']=await capture('restore-after',false);
        }
        const oom=await device.popErrorScope(),invalid=await device.popErrorScope();
        assert(!oom&&!invalid,oom?.message??invalid?.message);
        const adapter={vendor:gpu.info.vendor,architecture:gpu.info.architecture,
          device:gpu.info.device,description:gpu.info.description,tsSupported};
        device.destroy();
        return {adapter,captures,times};
      },{c,sources,stage});
      out[stage][label]=result;
      console.log(stage,label,result.captures[stage==='parity'?'merged':'merged-after'].counts[0],result.times.length);
      save();
    }
  }
  out.exact=true;
}finally{save();await browser.close();}
