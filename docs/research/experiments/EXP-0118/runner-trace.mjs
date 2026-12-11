import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base=fileURLToPath(new URL('.',import.meta.url));
const read=name=>JSON.parse(fs.readFileSync(path.join(base,name)));
const sky=read('reference-manifest.json');
const reference=read('exp0115-reference.json');
const donor=reference.targets.find(row=>row.slot===3418);
const side=sky.side;
const pose=[5,48];
const original=read('output-manifest.json');
const tracePixels=read('trace-pixels.json');
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=createRequire(path.join(base,'control/web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const out={head:reference.head,seed:628,root:3418,bandIds:sky.filters,side,cases:{}};
try{
 for(const [branch,port] of [['stock',process.argv[2]],['probe',process.argv[3]]]){
  const page=await browser.newPage({viewport:{width:side,height:side},deviceScaleFactor:1});
  const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('console',msg=>{
    if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico'))errors.push(msg.text());
  });
  await page.addInitScript(()=>{
    const native=window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame=frame=>native(t=>{if(!window.__exp0118Hold)frame(t);});
    window.__exp0118Hold=true;
  });
  await page.goto('http://127.0.0.1:'+port+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer);
  await page.evaluate(camera=>{
    const v=window.__galaxyViewer;
    v.setGuiVisible(false); v.setContinuousRender(false); v.setPreset('spiral');
    v.setParams({seed:628,nFgStars:0});
    v.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
    v.setCameraMode('orbit'); v.setCamera(camera);
  },sky.camera);
  async function raster(config,inspect,px=[]){
    return page.evaluate(async ({config,side,filters,inspect,px})=>{
      const r=window.__galaxyRenderer;
      const v=window.__galaxyViewer;
      window.__exp0118Configuration=config;
      const res=await v.renderSceneLinearB64({
        width:side,height:side,stage:'raster',bandIds:filters,bandWavelengthsUm:[.6567,.6567,.8057],
      });
      if(!inspect)return res;
      const witness=window.__exp0118Witness;
      const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
        x=>x.toString(16).padStart(2,'0')).join('');
      const {rootBytes,ownersBytes,...w}=witness;
      const rootSha256=await hash(rootBytes);
      const ownersSha256=await hash(ownersBytes);
      const device=r.device;
      const blockCopies=[
        [r.splatsBuf,witness.dynStart*16,witness.dynCount*16],
        [r.lodWeightsBuf,witness.dynStart,witness.dynCount],
        [r.tileCountsBuf,0,(side/16)**2*2],
        [r.tileCapsBuf,0,(side/16)**2],
        [r.bandLutBuf,0,331*4],
      ];
      const ids=[w.root,...w.children.map(x=>x.slot)];
      for(const id of ids){
        blockCopies.push([r.projPrimsBuf,id*20,20],[r.tileBoundsBuf,id*4,4]);
      }
      for(const i of px){
        blockCopies.push([r.fgEmissionBuf,i*4,4],[r.fgTransBuf,i*4,4]);
      }
      const bytes=blockCopies.reduce((n,b)=>n+b[2]*4,0);
      const buffer=device.createBuffer({size:bytes,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
      const encoder=device.createCommandEncoder();
      let offset=0;
      for(const [source,start,words] of blockCopies){
        encoder.copyBufferToBuffer(source,start*4,buffer,offset,words*4);
        offset+=words*4;
      }
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const gpu=new Uint32Array(buffer.getMappedRange()).slice();
      buffer.unmap(); buffer.destroy();
      offset=0;
      const segments=blockCopies.map(([, ,words])=>{
        const data=gpu.subarray(offset,offset+words);
        offset+=words;
        return data;
      });
      const [dynamic,weights,counts,caps,lut,...projected]=segments;
      const asBytes=arr=>new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);
      const dynamicSha256=await hash(asBytes(dynamic));
      const weightSha256=await hash(asBytes(weights));
      const countSha256=await hash(asBytes(counts));
      const capSha256=await hash(asBytes(caps));
      const lutSha256=await hash(asBytes(lut));
      const compiledLutSha=await hash(asBytes(r.cachedLut.lut));
      const compiledLutKey=r.lastLutKey;
      const lutWords=Array.from(lut);
      const dynamicWeights=new Float32Array(weights.buffer,weights.byteOffset,weights.length);
      const projectedEach=ids.map((id,i)=>({
        id,projection:Array.from(projected[2*i]),bounds:Array.from(projected[2*i+1]),
      }));
      for(const child of w.children){
        const row=dynamic.subarray(child.index*16,(child.index+1)*16);
        if(row[3]!==child.populationWord || row[15]!==child.seedId ||
            dynamicWeights[child.index]!==child.weight)throw new Error('GPU child ownership does not match scheduled bytes');
      }
      const geometry={persp:r.obsF32[26],pinhole:r.obsF32[48],scalePx:r.obsF32[11]};
      const trace=px.map((pixel,i)=>{
        const off=2*(ids.length+i);
        return {pixel,emission:Array.from(new Float32Array(new Uint32Array(projected[off]).buffer)),
                      transmission:Array.from(new Float32Array(new Uint32Array(projected[off+1]).buffer))};
      });
      return {...res,trace,witness:w,rootSha256,ownersSha256,dynamicSha256,weightSha256,countSha256,capSha256,lutSha256,compiledLutSha,compiledLutKey,lutWords,projectedEach,geometry};
    },{config,side,filters:sky.filters,inspect,px});
  }
  const far=await raster(null,false);
  const farId=sha(Buffer.from(far.b64,'base64'));
  if(branch==='probe')assert.equal(farId,out.stockFarSha256);
  out[branch+'FarSha256']=farId;
  for(const zoom of pose){
    const cam={...sky.camera,zoom,panGal:donor.xyz};
    await page.evaluate(cam=>window.__galaxyViewer.setCamera(cam),cam);
    await raster(null,false);
    const c=out.cases[zoom]??={camera:cam, captures:{}};
    const cpu=donor.rows.find(row=>row.zoom===zoom);
    const modes=branch==='stock'?
      [['stock',0],['stock-repeat',0]]:
      [['nominal',0],['family-off',1],['parent',2],['continuum-y',3],['nebular-y',4],['restore',0]];
    let parity;
    for(const [id,mode] of modes){
      const config={mode,root:3418,expectedFade:cpu.fade};
      const result=await raster(branch==='stock'?null:config,branch==='probe',tracePixels[zoom]);
      const {b64,witness,trace,...meta}=result;
      const raw=Buffer.from(b64,'base64');
      const digest=sha(raw);
      assert.equal(digest,original.cases[zoom].captures[id].sha256);
      assert.equal(meta.shape.join(),`3,${side},${side}`);
      if(id==='stock-repeat'||id==='nominal'||id==='restore')
        assert.equal(digest,c.captures.stock.sha256,`disabled control z${zoom} ${id}`);
      if(branch==='probe'){
        assert.equal(meta.rootSha256,reference.baseMacroSha256);
        assert.equal(meta.ownersSha256,cpu.ownersSha);
        assert.equal(meta.dynamicSha256,cpu.packedSha);
        assert.equal(meta.weightSha256,cpu.weightsSha);
        assert.equal(meta.lutSha256,meta.compiledLutSha);
        if(!out.lutWords){
          out.lutWords=meta.lutWords;
          fs.writeFileSync(path.join(base,'live-lut.json'),JSON.stringify({words:meta.lutWords,
            sha:meta.lutSha256,key:meta.compiledLutKey})+'\n');
        }
        assert.deepEqual(meta.lutWords,out.lutWords);
        delete meta.lutWords;
        assert.equal(witness.children.length,cpu.retainedPositiveOwnerChildCount);
        assert.equal(witness.owner,donor.anchorId);
        assert.equal(witness.fNeb,donor.spectrum.neb);
        assert.ok(Math.abs(witness.ownedLr-cpu.C)<1e-12);
        assert.equal(meta.geometry.persp,0);assert.equal(meta.geometry.pinhole,0);
        const proj=meta.projectedEach[0].projection;
        const s=Math.max(0,Math.min(1,((proj[19]>>>24)/16-3.6)/2.2));
        assert.ok(Math.abs((1-.94*s*s*(3-2*s))-cpu.fade)<1e-10);
        const geometry={
          ...meta,
          projectedEach:meta.projectedEach.map(({id,bounds,projection})=>
            ({id,bounds,projection:[...projection.slice(0,16),projection[19]]})),
        };
        parity??=geometry;
        assert.deepEqual(geometry,parity);
      }

      c.captures[id]={sha256:digest,witness,...meta,trace};
      console.log(branch,zoom,id,digest,witness?.children.length);
    }
  }
  assert.deepEqual(errors,[]);
  await page.close();
 }
}finally{await browser.close();}
fs.writeFileSync(path.join(base,'trace-manifest.json'),JSON.stringify(out,null,2)+'\n');
