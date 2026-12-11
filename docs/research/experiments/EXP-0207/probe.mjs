const digest=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
  x=>x.toString(16).padStart(2,'0')).join('');
const names=['brute','bvh4','csr16','fixed16','fixed24','fixed32','forcedCsrOverflow'];
const timed=[1,2,3,4,5];
const batches={points:32,diffuse_full:4};
const rounds=10;
async function read(name) {
  const r=await fetch('./'+name);
  if(!r.ok)throw Error('Missing '+name);
  return r.arrayBuffer();
}
const decode=raw=>JSON.parse(new TextDecoder().decode(raw));

window.runFiniteOwner=async ()=>{
  const bounds=decode(await read('boundary.json'));
  const layout=decode(await read('timing-layout.json'));
  const fixture=await read('timing-inputs.bin');
  if (await digest(fixture)!==bounds.fixture_sha || layout.sha256!==bounds.fixture_sha)
    throw Error('Fixture bytes differ from pinned EXP-0201');
  const offsets=layout.parts;
  for(const [name,p] of Object.entries(offsets)) {
    if((p.offset%256)!==0 || await digest(fixture.slice(p.offset,p.offset+p.bytes))!==p.sha256)
      throw Error('Bad aligned fixture part '+name);
  }
  const adapter=await navigator.gpu?.requestAdapter();
  if(!adapter)throw Error('No WebGPU adapter');
  if(!adapter.features.has('timestamp-query'))throw Error('Native timestamps unavailable');
  const gpu=await adapter.requestDevice({requiredFeatures:['timestamp-query']});
  const errors=[];
  gpu.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  gpu.pushErrorScope('validation');
  const rawShader=await read('kernel.wgsl');
  const module=gpu.createShaderModule({code:new TextDecoder().decode(rawShader)});
  const compiler=(await module.getCompilationInfo()).messages.map(m=>({type:m.type,message:m.message,line:m.lineNum}));
  if(compiler.some(x=>x.type==='error'))throw Error(JSON.stringify(compiler));
  const bgl=gpu.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}},
    {binding:2,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
  ]});
  const pipelineLayout=gpu.createPipelineLayout({bindGroupLayouts:[bgl]});
  const pipelines=await Promise.all(names.map((_,i)=>gpu.createComputePipelineAsync({
    layout:pipelineLayout,compute:{module,entryPoint:'run',constants:{MODE:i}},
  })));
  const create=(bytes,usage)=>gpu.createBuffer({size:bytes,usage});
  const upload=(bytes,usage)=>{
    const b=gpu.createBuffer({size:bytes.byteLength,usage,mappedAtCreation:true});
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes));b.unmap();
    return b;
  };
  const shared=upload(fixture,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
  const part=name=>offsets[name].offset/4;
  const common={
    6:'owner_aabb_min',7:'owner_aabb_max',8:'owner_eye_local_peak',
    9:'owner_world_to_local_row0',10:'owner_world_to_local_row1',11:'owner_world_to_local_row2',
    12:'bvh4_node_lo',13:'bvh4_node_hi',14:'bvh4_node_meta',15:'bvh4_owner_ids',
    16:'covariance_tile16_offsets',17:'covariance_tile16_owner_ids',18:'covariance_tile16_counts_for_overflow',
    19:'covariance_tile16_fixed16',20:'covariance_tile16_fixed24',21:'covariance_tile16_fixed32',
  };
  function setup(name){
    const n=offsets[name+'_ray_dir_lo'].shape[0];
    const abi=new ArrayBuffer(144);
    const u=new Uint32Array(abi);
    const f=new Float32Array(abi);
    u.set([n,offsets.owner_native_slot.shape[0],part(name+'_ray_dir_lo'),
      part(name+'_ray_end_xy0'),part(name+'_tile16_ids')]);
    for(const [word,key] of Object.entries(common))u[Number(word)]=part(key);
    f.set(bounds.eye,32);
    const cfg=upload(abi,GPUBufferUsage.UNIFORM);
    const bytes=n*16;
    const output=create(bytes,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
    const bg=gpu.createBindGroup({layout:bgl,entries:[
      {binding:0,resource:{buffer:shared}},{binding:1,resource:{buffer:cfg}},
      {binding:2,resource:{buffer:output}},
    ]});
    const dispatch=Math.ceil(n/64);
    return {name,n,bytes,bg,dispatch,output,cfg};
  }
  function invoke(enc,job,mode,repeat=1,querySet=null,slot=0) {
    const timing=querySet?{timestampWrites:{querySet,
      beginningOfPassWriteIndex:slot*2,endOfPassWriteIndex:slot*2+1}}:{};
    const pass=enc.beginComputePass(timing);
    pass.setPipeline(pipelines[mode]);pass.setBindGroup(0,job.bg);
    for(let i=0;i<repeat;i++)pass.dispatchWorkgroups(job.dispatch);
    pass.end();
  }
  async function gpuBytes(buffer,bytes) {
    const rb=create(bytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    const enc=gpu.createCommandEncoder();
    enc.copyBufferToBuffer(buffer,0,rb,0,bytes);
    gpu.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out=rb.getMappedRange().slice(0);rb.unmap();rb.destroy();
    return out;
  }
  async function capture(job,mode) {
    const enc=gpu.createCommandEncoder();invoke(enc,job,mode);gpu.queue.submit([enc.finish()]);
    return gpuBytes(job.output,job.bytes);
  }
  function maskView(name) {
    const p=offsets[name+'_q6_expected_owner_mask'];
    return new Uint32Array(fixture,p.offset,p.bytes/4);
  }
  function tauView(name) {
    const p=offsets[name+'_q6_expected_tau_v'];
    return new Float64Array(fixture,p.offset,p.bytes/8);
  }
  function compare(job,bytes,cross,mode){
    const loHi=maskView(job.name), expectedTau=tauView(job.name);
    const u=new Uint32Array(bytes), f=new Float32Array(bytes);
    const ref=cross?new Uint32Array(cross):null;
    const surface=new Map();
    for(const a of bounds.groups[job.name]) {
      const words=surface.get(a.ray)||[0,0];
      words[a.ordinal>>>5]=(words[a.ordinal>>>5]|(1<<(a.ordinal&31)))>>>0;
      surface.set(a.ray,words);
    }
    const diff=[];
    const diffBrute=[];
    const routes=[0,0,0,0];
    let maxTau=0,sumTau=0;
    for(let i=0;i<job.n;i++){
      const p=i*4;
      const allow=surface.get(i)||[0,0];
      for(let word=0;word<2;word++){
        const d=(u[p+word]^loHi[i*2+word])>>>0;
        if((d&~allow[word])!==0)throw Error(`${job.name}: ${names[mode]} changed a non-boundary bit at ray ${i}`);
        if(d!==0)diff.push([i,word,d]);
        if(ref){
          const d2=(u[p+word]^ref[p+word])>>>0;
          if((d2&~allow[word])!==0)throw Error(`${job.name}: ${names[mode]} differs from device brute at ${i}`);
          if(d2!==0)diffBrute.push([i,word,d2]);
        }
      }
      const tau=f[p+2];
      const err=Math.abs(tau-expectedTau[i]);
      if(!Number.isFinite(tau)||tau<0||err>3e-6+2e-5*Math.abs(expectedTau[i]))
        throw Error(`${job.name}: ${names[mode]} tau mismatch at ray ${i}: ${tau}, expected ${expectedTau[i]}`);
      maxTau=Math.max(maxTau,err);
      sumTau+=err;
      if(u[p+3]>2)throw Error('Unexpected route flag '+u[p+3]);
      routes[u[p+3]]++;
    }
    const outOfView=job.name==='points'?76:0;
    if(routes[1]!== (mode>=2?outOfView:0))throw Error('Unexpected off-view fallback');
    const natural=job.name==='points'?2702:29184;
    const overflow=mode===3?natural:mode===6?job.n-outOfView:0;
    if(routes[2]!==overflow)throw Error('Unexpected overflow routing '+routes[2]);
    return {maxTau,meanTau:sumTau/job.n,tangentVsF64:diff,tangentVsDeviceBrute:diffBrute,routes};
  }
  const stages=[];
  const validated=[];
  for(const group of Object.keys(batches)){
    const job=setup(group);
    const brute=await capture(job,0);
    const defaultBytes=await capture(job,1);
    const validation=[];
    for(let mode=0;mode<names.length;mode++){
      const raw=mode===0?brute:mode===1?defaultBytes:await capture(job,mode);
      validation.push({mode:names[mode],sha:await digest(raw),...compare(job,raw,brute,mode)});
    }
    const before=await digest(defaultBytes);
    const afterAlternate=await digest(await capture(job,1));
    if(before!==afterAlternate)throw Error('Pre-timing A/B/A restoring BVH4 failed');
    validated.push({group,job,before,afterAlternate,validation});
  }
  const fixtureBeforeTiming=await digest(await gpuBytes(shared,fixture.byteLength));
  if(fixtureBeforeTiming!==bounds.fixture_sha)throw Error('Read-only fixture changed before timing');
  for(const {group,job,before,afterAlternate,validation} of validated){
    const warm=gpu.createCommandEncoder();
    for(let r=0;r<2;r++)for(const mode of timed)invoke(warm,job,mode,batches[group]);
    gpu.queue.submit([warm.finish()]);await gpu.queue.onSubmittedWorkDone();
    const stamps=gpu.createQuerySet({type:'timestamp',count:rounds*timed.length*2});
    const qBytes=rounds*timed.length*16;
    const qBuffer=create(qBytes,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC);
    const qRead=create(qBytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);
    const positions=[];
    // Same batch and shaders per round. Rotate starting position and reverse
    // the second block so each mode occupies each ordinal twice.
    for(let round=0;round<rounds;round++){
      const enc=gpu.createCommandEncoder();
      const base=round<timed.length?timed:[...timed].reverse();
      const shift=round%timed.length;
      const order=base.slice(shift).concat(base.slice(0,shift));
      for(const mode of order){
        invoke(enc,job,mode,batches[group],stamps,positions.length);
        positions.push({round,mode:names[mode]});
      }
      gpu.queue.submit([enc.finish()]);
      await gpu.queue.onSubmittedWorkDone();
    }
    const resolve=gpu.createCommandEncoder();
    resolve.resolveQuerySet(stamps,0,positions.length*2,qBuffer,0);
    resolve.copyBufferToBuffer(qBuffer,0,qRead,0,qBytes);
    gpu.queue.submit([resolve.finish()]);await qRead.mapAsync(GPUMapMode.READ);
    const ticks=new BigUint64Array(qRead.getMappedRange());
    const rawTimings=positions.map((p,i)=>{
      const start=ticks[i*2],end=ticks[i*2+1];
      if(end<=start)throw Error('Non-positive GPU timestamp duration');
      return {...p,start:start.toString(),end:end.toString(),nsPerDispatch:Number(end-start)/batches[group]};
    });
    qRead.unmap();qRead.destroy();qBuffer.destroy();stamps.destroy();
    const restored=await capture(job,1);
    const after=await digest(restored);
    if(before!==after)throw Error('A/B/A restoring BVH4 failed');
    job.output.destroy();job.cfg.destroy();
    stages.push({group,rays:job.n,dispatchesPerPass:batches[group],before,afterAlternate,after,validation,rawTimings});
  }
  const fixtureAfter=await digest(await gpuBytes(shared,fixture.byteLength));
  if(fixtureAfter!==bounds.fixture_sha)throw Error('Read-only fixture changed on device');
  const validation=await gpu.popErrorScope();
  if(validation)errors.push(validation.message);
  if(errors.length)throw Error(JSON.stringify(errors));
  const info=gpu.adapterInfo;
  const device={vendor:info.vendor,architecture:info.architecture,device:info.device,description:info.description};
  gpu.destroy();
  return {device,agent:navigator.userAgent,errors,compiler,shader:await digest(rawShader),
    fixtureBefore:bounds.fixture_sha,fixtureBeforeTiming,fixtureAfter,stages};
};
