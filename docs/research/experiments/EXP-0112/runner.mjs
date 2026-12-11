import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base=fileURLToPath(new URL('.',import.meta.url));
const read=name=>JSON.parse(fs.readFileSync(path.join(base,name)));
const sky=read('reference-manifest.json');
const near=read('exp0110-reference.json');
const sched=read('exp0109-reference.json');
const macro=read('root-reference.json').expected_root_sha256_by_seed['628'];
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=createRequire(path.join(base,'probe/web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const out={seed:628,purpose:'source-local continuum r-band debit over an archived native raster',
  bands:sky.filters, oldFarControlSha256:sky.captures.control['628'], cases:{}};
const side=sky.side;
try{
  const page=await browser.newPage({viewport:{width:side,height:side},deviceScaleFactor:1});
  const errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('console',msg=>{
    if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico'))errors.push(msg.text());
  });
  await page.addInitScript(()=>{
    const native=window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame=frame=>native(t=>{if(!window.__exp0112Hold)frame(t);});
    window.__exp0112Hold=true;
  });
  await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer);
  await page.evaluate(camera=>{
    const v=window.__galaxyViewer;
    v.setGuiVisible(false); v.setContinuousRender(false); v.setPreset('spiral');
    v.setParams({seed:628,nFgStars:0});
    v.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
    v.setCameraMode('orbit'); v.setCamera(camera);
  },sky.camera);
  async function raster(config,inspect){
    return page.evaluate(async ({config,side,filters,inspect})=>{
      const r=window.__galaxyRenderer;
      const v=window.__galaxyViewer;
      window.__exp0112Configuration=config;
      const res=await v.renderSceneLinearB64({
        width:side,height:side,stage:'raster',bandIds:filters,bandWavelengthsUm:[.6567,.6567,.8057],
      });
      if(!inspect)return res;
      const witness=window.__exp0112Witness;
      const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
        x=>x.toString(16).padStart(2,'0')).join('');
      const roots=r.currentData.splats;
      const rootSha256=await hash(new Uint8Array(roots.buffer,roots.byteOffset,roots.byteLength));
      const device=r.device;
      const blockCopies=[
        [r.splatsBuf,witness.dynStart*16,witness.dynCount*16],
        [r.lodWeightsBuf,witness.dynStart,witness.dynCount],
        [r.tileCountsBuf,0,(side/16)**2*2],
        [r.tileCapsBuf,0,(side/16)**2],
      ];
      const ids=[witness.slot,...witness.ownedChildren.map(x=>x.id)];
      for(const id of ids){
        blockCopies.push([r.projPrimsBuf,id*20,20],[r.tileBoundsBuf,id*4,4]);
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
      const [dynamic,weights,counts,caps,...projected]=segments;
      const asBytes=arr=>new Uint8Array(arr.buffer,arr.byteOffset,arr.byteLength);
      const dynamicSha256=await hash(asBytes(dynamic));
      const weightSha256=await hash(asBytes(weights));
      const countSha256=await hash(asBytes(counts));
      const capSha256=await hash(asBytes(caps));
      const dynamicWeights=new Float32Array(weights.buffer,weights.byteOffset,weights.length);
      const projectedEach=ids.map((id,i)=>({
        id,projection:Array.from(projected[2*i]),bounds:Array.from(projected[2*i+1]),
      }));
      for(const child of witness.ownedChildren){
        const row=dynamic.subarray(child.index*16,(child.index+1)*16);
        if(row[3]!==child.populationWord || row[15]!==child.seedId ||
            dynamicWeights[child.index]!==child.weight)throw new Error('GPU child ownership does not match scheduled bytes');
      }
      const geometry={persp:r.obsF32[26],pinhole:r.obsF32[48],scalePx:r.obsF32[11]};
      return {...res,witness,rootSha256,dynamicSha256,weightSha256,countSha256,capSha256,projectedEach,geometry};
    },{config,side,filters:sky.filters,inspect});
  }
  const far=await raster(null,false);
  out.farControlSha256=sha(Buffer.from(far.b64,'base64'));
  if(out.farControlSha256!==out.oldFarControlSha256) {
    fs.writeFileSync(path.join(base,'failed-far-control.f32'),Buffer.from(far.b64,'base64'));
  }
  assert.equal(out.farControlSha256,out.oldFarControlSha256);

  for(const pose of near.targets){
    const {slot,zoom,camera}=pose;
    const name=slot+'-z'+zoom;
    await page.evaluate(camera=>window.__galaxyViewer.setCamera(camera),camera);
    await raster(null,false);
    if(slot===3423){
      const warm=await raster(null,false);
      assert.equal(sha(Buffer.from(warm.b64,'base64')),near.captures[name].stock.sha256);
      continue;
    }
    const priorRoot=sched.targets.find(v=>v.slot===slot);
    const prior=priorRoot.rows.find(row=>row.zoom===zoom);
    const c=out.cases[name]={slot,zoom,camera,prior,captures:{}};
    let witnessParity;
    let nominalProjection;
    for(const [stage,mode] of [
      ['nominal',0],['all-off',1],['stock-parent-only',2],['unfaded-parent-only',3],
      ['balanced',4],...(zoom===36?[['half-debit-stress',5]]:[]),['restore',0],
    ]){
      const result=await raster({mode,slot,expectedFade:prior.kept_parent_fraction},true);
      const {b64,witness,...other}=result;
      const raw=Buffer.from(b64,'base64');
      const digest=sha(raw);
      assert.equal(other.shape.join(),`3,${side},${side}`);
      assert.equal(other.rootSha256,macro);
      assert.equal(other.dynamicSha256,prior.dynamic_sha256);
      assert.equal(other.weightSha256,prior.weights_sha256);
      assert.equal(other.geometry.persp,0);
      assert.equal(other.geometry.pinhole,0);
      assert.equal(witness.ownerAnchor,priorRoot.anchor);
      assert.equal(witness.ownedChildren.length,prior.child_positive_weight_count);
      assert.ok(Math.abs(witness.parentBudget-priorRoot.parentLum)<1e-10);
      assert.ok(Math.abs(witness.childrenBudget-prior.weighted_child_Lr)<1e-10);
      const projectionControl = {
        ...other,
        projectedEach:other.projectedEach.map(({id,projection,bounds})=>({
          id,bounds,projection:[...projection.slice(0,16),projection[19]],
        })),
      };
      witnessParity??=projectionControl;
      assert.deepEqual(projectionControl,witnessParity,'Geometry, tile counts/capacities or packed schedule changed');
      nominalProjection??=other.projectedEach;
      const spectral=words=>new Float32Array(new Uint32Array(words.slice(16,19)).buffer);
      for(const [i,entry] of other.projectedEach.entries()){
        const nominal=spectral(nominalProjection[i].projection);
        const factor=mode===0?1:(i===0?witness.gpuProjectedParentMultiplier:witness.gpuChildScale);
        const actual=spectral(entry.projection);
        for(let b=0;b<3;b++)assert.equal(actual[b],Math.fround(nominal[b]*factor));
      }
      const projection=other.projectedEach[0].projection;
      const rawLog=(projection[19]>>>24)/16;
      const t=Math.max(0,Math.min(1,(rawLog-3.6)/2.2));
      const gpuFade=1-.94*t*t*(3-2*t);
      assert.ok(Math.abs(gpuFade-prior.kept_parent_fraction)<1e-10);
      if(stage==='nominal'||stage==='restore')assert.equal(digest,near.captures[name].stock.sha256);
      if(zoom===4 && stage==='stock-parent-only')assert.equal(digest,near.captures[name].stock.sha256);
      // The relocated after-sort projected-flux multiplication rounds in a
      // different order from the EXP-0110 in-integrand fade for changed modes.
      if(zoom===4) {
        c.archiveOmitSha256=near.captures[name].omit.sha256;
        c.archiveNoFadeSha256=near.captures[name]['no-fade'].sha256;
      }
      if(stage!=='restore')fs.writeFileSync(path.join(base,name+'-'+stage+'.f32'),raw);
      c.captures[stage]={sha256:digest,witness,...other};
      console.log(name,stage,digest,witness.ownedChildren.length,witness.gpuParentScale,witness.gpuChildScale);
    }
  }
  assert.deepEqual(errors,[]);
  await page.close();
}finally{await browser.close();}
fs.writeFileSync(path.join(base,'output-manifest.json'),JSON.stringify(out,null,2)+'\n');
