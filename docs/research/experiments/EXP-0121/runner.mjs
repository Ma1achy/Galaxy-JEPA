import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const dir=path.dirname(fileURLToPath(import.meta.url));
const read=file=>fs.readFileSync(path.join(dir,file));
const report=JSON.parse(read('report.json'));
const rows=report.minimal_gpu_fixtures;
const worst=report.worst_reachable_packed_case;
rows.push({...worst.packed_root,u_loc:worst.u_loc,detail:report.math.packed_detail,
  stock_cpu:worst.stock_gain,candidate_cpu:worst.candidate_gain});
const shaders=['stock','candidate'].map(x=>read('probe/web/'+x+'.wgsl').toString());
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=createRequire(path.join(dir,'probe/web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
try{
  const page=await browser.newPage();
  await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
  const captured=await page.evaluate(async ({rows,shaders})=>{
    const adapter=await navigator.gpu.requestAdapter();
    if(!adapter)throw new Error('No WebGPU adapter');
    const device=await adapter.requestDevice();
    const bytes=new ArrayBuffer(rows.length*32);
    const f=new Float32Array(bytes);
    const u=new Uint32Array(bytes);
    for(const [i,s] of rows.entries()){
      f.set([...s.u_loc,s.detail],8*i);
      u[8*i+4]=s.phaseSeed;
    }
    const iv=device.createBuffer({size:bytes.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    device.queue.writeBuffer(iv,0,bytes);
    const runs=[];
    for(const source of shaders){
      const module=device.createShaderModule({code:source});
      const info=await module.getCompilationInfo();
      if(info.messages.some(x=>x.type==='error'))throw new Error(info.messages.map(x=>x.message).join('\n'));
      const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
      for(let iteration=0;iteration<2;iteration++){
        const size=rows.length*16;
        const ov=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
        const readback=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const bg=device.createBindGroup({layout:pipe.getBindGroupLayout(0),
          entries:[{binding:0,resource:{buffer:iv}},{binding:1,resource:{buffer:ov}}]});
        const enc=device.createCommandEncoder();
        const pass=enc.beginComputePass();
        pass.setPipeline(pipe);pass.setBindGroup(0,bg);
        pass.dispatchWorkgroups(Math.ceil(rows.length/64));pass.end();
        enc.copyBufferToBuffer(ov,0,readback,0,size);
        device.queue.submit([enc.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        runs.push(Array.from(new Uint32Array(readback.getMappedRange())));
        readback.unmap();ov.destroy();readback.destroy();
      }
    }
    const a=adapter.info;
    return {runs,adapter:{vendor:a.vendor,architecture:a.architecture,device:a.device,description:a.description}};
  },{rows,shaders});
  const [a,aa,b,bb]=captured.runs;
  assert.deepEqual(a,aa,'Stock A/A');
  assert.deepEqual(b,bb,'Candidate A/A');
  const fl=words=>new Float32Array(new Uint32Array(words).buffer);
  const av=fl(a),bv=fl(b);
  let fixed=0,unchanged=0,maxCpuDrift=0;
  const samples=rows.map((row,i)=>{
    const s=4*i;
    assert.equal(av[s+2],row.detail);
    assert.equal(a[s+2],b[s+2]);assert.equal(a[s+3],b[s+3]);
    assert(Number.isFinite(av[s])&&Number.isFinite(bv[s]));
    assert(bv[s]>=0&&bv[s+1]>=0);
    if(row.detail<=1)assert(av[s]>=0);
    if(av[s]<0){
      assert.equal(b[s],0);assert.equal(b[s+1],0);fixed++;
    }else{
      assert.equal(a[s],b[s]);assert.equal(a[s+1],b[s+1]);unchanged++;
    }
    maxCpuDrift=Math.max(maxCpuDrift,Math.abs(av[s]-row.stock_cpu),Math.abs(bv[s]-row.candidate_cpu));
    return {...row,stockGain:av[s],candidateGain:bv[s],stockEmission:av[s+1],candidateEmission:bv[s+1]};
  });
  assert(fixed>0&&unchanged>0&&maxCpuDrift<6e-5);
  const hashRun=words=>sha(new Uint8Array(new Uint32Array(words).buffer));
  const result={mode:'orthographic local normalized coordinate parity micro-kernel, no whole-scene raster or external data',
    adapter:captured.adapter,stockSha256:hashRun(a),candidateSha256:hashRun(b),
    stockRegularControls:unchanged,fixedNegativeControls:fixed,maxAbsoluteCpuDrift:maxCpuDrift,
    shaderSha256:shaders.map(sha),samples};
  console.log(JSON.stringify(result,null,2));
}finally{await browser.close();}
