import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath} from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const require=createRequire(import.meta.url);
const {chromium}=require('@playwright/test');
const shader=fs.readFileSync(path.join(base,'repair.wgsl'),'utf8');
const fixtureBytes=fs.readFileSync(path.join(base,'fixtures.json'));
const fixtures=JSON.parse(fixtureBytes);
const sha=input=>crypto.createHash('sha256').update(input).digest('hex');
const server=http.createServer((req,res)=>{
  if (req.url==='/') {
    res.setHeader('Content-Type','text/html; charset=UTF-8');
    res.end('<!doctype html><title>Synthetic tile repair fixture</title>');
  } else {
    res.writeHead(404).end();
  }
});
await new Promise((resolve,reject)=>{
  server.once('error',reject);
  server.listen(0,'127.0.0.1',resolve);
});
const report={schema:1,shaderSha256:sha(shader),fixturesSha256:sha(fixtureBytes),tests:[],failures:[]};
let browser;
const summaryPath=path.join(base,'webgpu.json');
try {
  browser=await chromium.launch({channel:'chrome',headless:true,args:[
    '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
  ]});
  const page=await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`,{waitUntil:'load'});
  report.browser=browser.version();
  const execution=await page.evaluate(async ({shader,fixtures})=>{
    const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
    if(!adapter) throw Error('WebGPU adapter unavailable');
    const device=await adapter.requestDevice();
    const reflection=device.createShaderModule({code:shader});
    const diagnostics=(await reflection.getCompilationInfo()).messages.map(r=>({
      type:r.type,line:r.lineNum,message:r.message,
    }));
    const errors=diagnostics.filter(r=>r.type==='error');
    if(errors.length) throw Error(JSON.stringify(errors));
    const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:reflection,entryPoint:'repair'}});
    const results=[];
    try {
      for(const {seed,descriptors,records,stock,cases} of fixtures) {
        device.pushErrorScope('validation');
        const makeData=(data,usage)=> {
          const array=Uint32Array.from(data);
          const buffer=device.createBuffer({size:array.byteLength,usage:usage|GPUBufferUsage.COPY_DST});
          device.queue.writeBuffer(buffer,0,array);
          return buffer;
        };
        const a=makeData(descriptors,GPUBufferUsage.STORAGE);
        const b=makeData(records,GPUBufferUsage.STORAGE);
        const c=makeData(stock,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC);
        const status=device.createBuffer({size:cases.length*16,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});
        const staging=device.createBuffer({
          size:stock.length*4+cases.length*16,
          usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ,
        });
        try {
          const bind=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
            {binding:0,resource:{buffer:a}},{binding:1,resource:{buffer:b}},
            {binding:2,resource:{buffer:c}},{binding:3,resource:{buffer:status}},
          ]});
          const command=device.createCommandEncoder();
          const pass=command.beginComputePass();
          pass.setPipeline(pipeline);
          pass.setBindGroup(0,bind);
          pass.dispatchWorkgroups(cases.length);
          pass.end();
          command.copyBufferToBuffer(c,0,staging,0,stock.length*4);
          command.copyBufferToBuffer(status,0,staging,stock.length*4,cases.length*16);
          device.queue.submit([command.finish()]);
          await staging.mapAsync(GPUMapMode.READ);
          const values=new Uint32Array(staging.getMappedRange());
          results.push({seed,output:Array.from(values.subarray(0,stock.length)),
            metrics:Array.from(values.subarray(stock.length))});
          staging.unmap();
        } finally {
          [a,b,c,status,staging].forEach(x=>x.destroy());
        }
        const err=await device.popErrorScope();
        if(err) throw Error(err.message);
      }
      return {adapter:{
        vendor:adapter.info.vendor,architecture:adapter.info.architecture,device:adapter.info.device,
        maxShared:device.limits.maxComputeWorkgroupStorageSize,
      },diagnostics,results};
    } finally {
      device.destroy();
    }
  },{shader,fixtures});
  report.adapter=execution.adapter;
  report.diagnostics=execution.diagnostics;
  const retainedByFixture=new Map();
  for(let j=0;j<fixtures.length;j++){
    const f=fixtures[j],measured=execution.results[j];
    assert.equal(f.seed,measured.seed);
    assert.equal(f.stock.length,measured.output.length);
    for(let t=0;t<f.cases.length;t++){
      const c=f.cases[t];
      const source=f.stock.slice(c.offset,c.offset+c.capacity);
      const payload=measured.output.slice(c.offset,c.offset+c.capacity);
      const sorted=payload.toSorted((a,b)=>a-b);
      const telemetry=measured.metrics.slice(4*t,4*t+4);
      let error=null;
      try {
        assert.equal(telemetry[0],c.status);
        assert.deepEqual(measured.output.slice(c.offset+c.capacity,c.offset+c.capacity+2),[0x76543210,0x12345678]);
        if(c.status===1) {
          assert.deepEqual(sorted,c.expected_sorted);
          assert.deepEqual([telemetry[1],telemetry[3]],c.expected_pool_counts);
          assert.ok(telemetry[2]>=1&&telemetry[2]<=9);
          if(retainedByFixture.has(c.name)) assert.deepEqual(sorted,retainedByFixture.get(c.name));
          else retainedByFixture.set(c.name,sorted);
        } else {
          assert.deepEqual(payload,source,'Fallback modified original stock words');
          if(c.status===2&&c.minimum_reason) assert.equal(telemetry[1]&c.minimum_reason,c.minimum_reason);
        }
      } catch(e) {
        error=e.message;
        report.failures.push({case:c.name,schedule:f.seed,error});
      }
      report.tests.push({case:c.name,schedule:f.seed,eligible:c.n,cursor:c.cursor,cap:c.capacity,
        telemetry,ok:error===null,initial:source,output:payload});
    }
  }
} catch(error) {
  report.failures.push({error:String(error)});
  throw error;
} finally {
  fs.writeFileSync(summaryPath,JSON.stringify(report,null,2)+'\n');
  if(browser) await browser.close();
  await new Promise(resolve=>server.close(resolve));
}
console.log(`${report.tests.length} tile/schedule checks; ${report.failures.length} failures`);
assert.deepEqual(report.failures,[]);
