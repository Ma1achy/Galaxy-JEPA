import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const shader=(deferred)=>`
@group(0) @binding(0) var<uniform> config: vec4<u32>;
@group(0) @binding(1) var<storage,read_write> totals: array<f32>;

@compute @workgroup_size(256,1,1)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>,
        @builtin(local_invocation_index) lane: u32,
        @builtin(workgroup_id) group: vec3<u32>) {
  var key=invocation.x+1u;
  var result=0.0;
  let keep = config.x == 3u || (config.x == 1u && group.x % 2u == 0u) ||
      (config.x == 2u && lane % 2u == 0u);
  let q_max_k=select(-1.0, 1e8, keep);
  for(var j=0u;j<80u;j+=1u) {
    key=key*1664525u+1013904223u;
    let x=f32(key&255u)*0.0078125-1.0;
    let y=f32((key>>12u)&255u)*0.0078125-1.0;
    let o_tilde=vec3<f32>(x,y,0.125*x);
    let d_tilde=vec3<f32>(1.0+x,0.5*y,1.125-0.25*x);
    let sqrt_d_v_norm2=sqrt(dot(vec3<f32>(x,y,1),vec3<f32>(x,y,1)));
    let dt_norm2=max(dot(d_tilde,d_tilde),1e-12);
    ${deferred?'':'let inv_dt_norm=inverseSqrt(dt_norm2);'}
    let t_star=-dot(o_tilde,d_tilde)/dt_norm2;
    let u_loc=o_tilde+t_star*d_tilde;
    ${deferred?'':'let chord_len=sqrt_d_v_norm2*inv_dt_norm;'}
    let q_perp=dot(u_loc,u_loc);
    if (q_perp<=q_max_k) {
      ${deferred?'let inv_dt_norm=inverseSqrt(dt_norm2); let chord_len=sqrt_d_v_norm2*inv_dt_norm;':''}
      result+=chord_len/(1.0+q_perp);
    }
  }
  totals[invocation.x]=result;
}
`;

export async function runCompilerProbe(page,base) {
  const sources=[shader(false),shader(true)];
  fs.writeFileSync(path.join(base,'compiler-control.wgsl'),sources[0]);
  fs.writeFileSync(path.join(base,'compiler-candidate.wgsl'),sources[1]);
  const output=await page.evaluate(async sources=>{
    const dev=window.__galaxyRenderer.device;
    const groups=256;
    const outputBytes=groups*256*4;
    const timings=[];
    const results=dev.createBuffer({size:outputBytes,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
    const mappable=dev.createBuffer({size:outputBytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const mode=dev.createBuffer({size:16,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
    const query=dev.createQuerySet({type:'timestamp',count:2});
    const resolved=dev.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
    const timestamp=dev.createBuffer({size:16,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try {
      const pipelines=[];
      for(const code of sources) {
        const module=dev.createShaderModule({code});
        const info=await module.getCompilationInfo();
        const issues=info.messages.filter(x=>x.type==='error');
        if(issues.length) throw Error(JSON.stringify(issues.map(x=>x.message)));
        const pipeline=await dev.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'main'}});
        const bind=dev.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
          {binding:0,resource:{buffer:mode}},{binding:1,resource:{buffer:results}},
        ]});
        pipelines.push({pipeline,bind});
      }
      async function dispatch(build,writeHash) {
        const {pipeline,bind}=pipelines[build];
        const command=dev.createCommandEncoder();
        const pass=command.beginComputePass({timestampWrites:{querySet:query,beginningOfPassWriteIndex:0,endOfPassWriteIndex:1}});
        pass.setPipeline(pipeline);
        pass.setBindGroup(0,bind);
        pass.dispatchWorkgroups(groups);
        pass.end();
        command.resolveQuerySet(query,0,2,resolved,0);
        command.copyBufferToBuffer(resolved,0,timestamp,0,16);
        if(writeHash) command.copyBufferToBuffer(results,0,mappable,0,outputBytes);
        dev.queue.submit([command.finish()]);
        await timestamp.mapAsync(GPUMapMode.READ);
        const ticks=new BigUint64Array(timestamp.getMappedRange());
        const elapsed=Number(ticks[1]-ticks[0])/1e6;
        timestamp.unmap();
        if(!writeHash) return elapsed;
        await mappable.mapAsync(GPUMapMode.READ);
        const raw=mappable.getMappedRange();
        const hash=[...new Uint8Array(await crypto.subtle.digest('SHA-256',raw))].map(x=>x.toString(16).padStart(2,'0')).join('');
        const total=new Float32Array(raw).reduce((a,b)=>a+b,0);
        mappable.unmap();
        return {hash,total};
      }
      for(const [index,label] of ['all_miss','half_workgroups_hit','half_lanes_hit','all_hit'].entries()) {
        dev.queue.writeBuffer(mode,0,new Uint32Array([index,0,0,0]));
        const groups=[];
        for(let i=0;i<8;i++) {
          const order=(i+index)%2===0?[0,1,1,0]:[1,0,0,1];
          const samples=[];
          for(const variant of order) samples.push({variant,ms:await dispatch(variant,false)});
          if(i>=2) groups.push(samples);
        }
        const control=await dispatch(0,true);
        const candidate=await dispatch(1,true);
        timings.push({label,groups,control,candidate});
      }
    } finally {
      query.destroy();
      for(const buf of [results,mappable,mode,resolved,timestamp]) buf.destroy();
    }
    return timings;
  },sources);
  for(const row of output) {
    assert.deepEqual(row.control,row.candidate,'Compiler probe pixels unequal');
    if (row.label==='all_miss') assert.equal(row.control.total,0);
    else assert.ok(row.control.total>0);
  }
  return output;
}
