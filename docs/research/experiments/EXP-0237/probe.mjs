const sha=async b=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',b)),
  v=>v.toString(16).padStart(2,'0')).join('');
const text=b=>new TextDecoder().decode(b);
const names=['obs','projected','offsets','caps','entries','counts','volume','lights','projected_clear'];
async function read(file,expected){
  const response=await fetch('./'+file,{cache:'no-store'});
  if(!response.ok)throw Error('Missing '+file);
  const b=await response.arrayBuffer();
  if(expected && (b.byteLength!==expected.bytes||await sha(b)!==expected.sha256))
    throw Error('Wrong bytes '+file);
  return b;
}
const encoded=b=>{
  const v=new Uint8Array(b), pieces=[];
  for(let i=0;i<v.length;i+=16384)pieces.push(String.fromCharCode(...v.subarray(i,i+16384)));
  return btoa(pieces.join(''));
};
window.runAligned=async encodeOutputs=>{
  const plan=JSON.parse(text(await read('plan.json')));
  const type=await read('types.wgsl'),shader=await read('raster.wgsl');
  if(await sha(type)!==plan.shader_hashes['types.wgsl']||await sha(shader)!==plan.shader_hashes['raster.wgsl'])
    throw Error('Wrong locked shaders');
  const code=text(type)+'\n'+text(shader);
  const adapter=await navigator.gpu?.requestAdapter();
  if(!adapter)throw Error('Missing GPU');
  const dev=await adapter.requestDevice();
  const errors=[];
  dev.addEventListener('uncapturederror',e=>errors.push(e.error.message));
  dev.pushErrorScope('validation');
  const usage=GPUBufferUsage;
  const alloc=(size,flags)=>dev.createBuffer({size,usage:flags});
  const compile=async()=>{
    const module=dev.createShaderModule({code});
    const messages=(await module.getCompilationInfo()).messages.map(m=>[m.type,m.lineNum,m.message]);
    if(messages.some(x=>x[0]==='error'))throw Error(JSON.stringify(messages));
    return dev.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
  };
  const bindData={};
  const custody={};
  for(const label of plan.views){
    const buffers={};
    const readback={};
    for(const k of names){
      const rec=plan.buffers[label][k];
      const bytes=await read(rec.basename,rec);
      const b=dev.createBuffer({size:rec.bytes,usage:usage.COPY_SRC|((k==='obs'||k==='volume')?usage.UNIFORM:usage.STORAGE),
                                mappedAtCreation:true});
      new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes));b.unmap();
      buffers[k]=b;readback[k]=[b,rec];
    }
    let offset=0;
    const staged=alloc(Object.values(readback).reduce((n,[b])=>n+b.size,0),usage.COPY_DST|usage.MAP_READ);
    const encoder=dev.createCommandEncoder();
    for(const [b] of Object.values(readback)){encoder.copyBufferToBuffer(b,0,staged,offset,b.size);offset+=b.size;}
    dev.queue.submit([encoder.finish()]);
    await staged.mapAsync(GPUMapMode.READ);
    const map=staged.getMappedRange();
    offset=0;custody[label]={};
    for(const [k,[b,rec]] of Object.entries(readback)){
      const check=await sha(map.slice(offset,offset+b.size));offset+=b.size;
      if(check!==rec.sha256)throw Error('Wrong native upload '+rec.basename);
      custody[label][k]=check;
    }
    staged.unmap();staged.destroy();
    bindData[label]=buffers;
  }
  const texture=dev.createTexture({size:[1,1,1],dimension:'3d',format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING});
  const textureView=texture.createView({dimension:'3d'});
  const sampler=dev.createSampler({magFilter:'linear',minFilter:'linear',mipmapFilter:'nearest'});
  const [w,h]=plan.viewport;
  const planeBytes=w*h*16;
  async function capture(label,branch,p,clear=false){
    const a=bindData[branch];
    const emission=alloc(planeBytes,usage.STORAGE|usage.COPY_SRC);
    const transmission=alloc(planeBytes,usage.STORAGE|usage.COPY_SRC);
    const staged=alloc(2*planeBytes,usage.COPY_DST|usage.MAP_READ);
    const resources=[a.obs,a[clear?'projected_clear':'projected'],a.offsets,a.caps,a.entries,emission,transmission,
                     a.counts,textureView,sampler,a.volume,a.lights];
    const bind=dev.createBindGroup({layout:p.getBindGroupLayout(0),entries:resources.map(
      (r,binding)=>({binding,resource:r instanceof GPUBuffer?{buffer:r}:r}))});
    const encoder=dev.createCommandEncoder();
    const pass=encoder.beginComputePass();
    pass.setPipeline(p);pass.setBindGroup(0,bind);pass.dispatchWorkgroups(Math.ceil(w/16),Math.ceil(h/16));pass.end();
    encoder.copyBufferToBuffer(emission,0,staged,0,planeBytes);
    encoder.copyBufferToBuffer(transmission,0,staged,planeBytes,planeBytes);
    dev.queue.submit([encoder.finish()]);
    await staged.mapAsync(GPUMapMode.READ);
    const map=staged.getMappedRange();
    const em=map.slice(0,planeBytes),tr=map.slice(planeBytes);
    staged.unmap();staged.destroy();emission.destroy();transmission.destroy();
    const result={label,emissionSHA:await sha(em),transmissionSHA:await sha(tr)};
    if(encodeOutputs && !label.includes('restored')){result.emission=encoded(em);result.transmission=encoded(tr);}
    return result;
  }
  const p=await compile();
  const cases=[];
  cases.push(await capture('crossing_A','crossing',p));
  cases.push(await capture('fixed_order_A','fixed_order',p));
  cases.push(await capture('crossing_clear','crossing',p,true));
  cases.push(await capture('fixed_order_clear','fixed_order',p,true));
  const restored=await compile();
  cases.push(await capture('crossing_restored','crossing',restored));
  cases.push(await capture('fixed_order_restored','fixed_order',restored));
  if(JSON.stringify(cases.map(x=>x.label))!==JSON.stringify(plan.run_order))throw Error('Unexpected replay sequence');
  for(const [a,b] of [[0,4],[1,5]]){
    for(const k of ['emissionSHA','transmissionSHA']){
      if(cases[a][k]!==cases[b][k])throw Error('Unexpected A/restoration or clear control difference '+a+' '+b+' '+k);
    }
  }
  if(cases[2].transmissionSHA!==cases[3].transmissionSHA)throw Error("Clear transmission differs");
  const validation=await dev.popErrorScope();
  if(validation)errors.push(validation.message);
  if(errors.length)throw Error(JSON.stringify(errors));
  const a=dev.adapterInfo;
  const result={adapter:{vendor:a.vendor,architecture:a.architecture,device:a.device,description:a.description},
                agent:navigator.userAgent,shaderHashes:plan.shader_hashes,custody,captures:cases};
  dev.destroy();
  return result;
};
