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
  async function raster(config,inspect,maxPairs){
    return page.evaluate(async ({config,side,filters,inspect,maxPairs})=>{
      const r=window.__galaxyRenderer;
      const v=window.__galaxyViewer;
      window.__exp0112Configuration=config;
      const originalLimit=r.maxTilePairs;
      let res;
      try {
        if(maxPairs!==undefined){
          if(!Number.isInteger(maxPairs)||maxPairs<1||maxPairs>originalLimit)throw Error('Invalid test limit');
          r.maxTilePairs=maxPairs;
        }
        res=await v.renderSceneLinearB64({
          width:side,height:side,stage:'raster',bandIds:filters,bandWavelengthsUm:[.6567,.6567,.8057],
        });
      } finally {
        r.maxTilePairs=originalLimit;
      }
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
        [r.tileOffsetsBuf,0,(side/16)**2],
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
      const [dynamic,weights,counts,caps,tileOffsets,...projected]=segments;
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
      // EXP-0110 specifies the packed coordinate convention and retained-count layout.
      const tilesPerSide=side/16;
      const unpack=word=>(word&65535)-32768;
      const support=projectedEach.map(({id,bounds})=>{
        const tiles=[];
        for(let y=Math.max(unpack(bounds[0]>>>16),0);y<=Math.min(unpack(bounds[1]>>>16),tilesPerSide-1);y++){
          for(let x=Math.max(unpack(bounds[0]),0);x<=Math.min(unpack(bounds[1]),tilesPerSide-1);x++)tiles.push(y*tilesPerSide+x);
        }
        return {id,tiles};
      });
      const selectedTiles=[...new Set(support.flatMap(row=>row.tiles))].sort((a,b)=>a-b);
      const retained=selectedTiles.filter(tile=>(caps[tile]>>>13)>0).map(tile=>({
        tile, size:caps[tile]>>>13, start:tileOffsets[tile],
      }));
      const entryWords=retained.reduce((sum,row)=>sum+row.size,0);
      const lists=new Map();
      if(entryWords>0){
        const staging=device.createBuffer({size:entryWords*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
        const command=device.createCommandEncoder();
        let wordOffset=0;
        for(const row of retained){
          command.copyBufferToBuffer(r.tileEntriesBuf,row.start*4,staging,wordOffset*4,row.size*4);
          wordOffset+=row.size;
        }
        device.queue.submit([command.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const entries=new Uint32Array(staging.getMappedRange()).slice();
        staging.unmap(); staging.destroy();
        wordOffset=0;
        for(const row of retained){
          lists.set(row.tile,entries.subarray(wordOffset,wordOffset+row.size));
          wordOffset+=row.size;
        }
      }
      const admission=support.map(({id,tiles})=>({
        id,supportTiles:tiles.length,admittedTiles:tiles.filter(tile=>lists.get(tile)?.some(word=>(word&524287)===id)),
        fullSupportTiles:tiles.filter(tile=>((caps[tile]&8191)>0 && (caps[tile]>>>13)===(caps[tile]&8191))).length,
      }));
      const geometry={persp:r.obsF32[26],pinhole:r.obsF32[48],scalePx:r.obsF32[11]};
      return {...res,witness,rootSha256,dynamicSha256,weightSha256,countSha256,capSha256,projectedEach,admission,geometry};
    },{config,side,filters:sky.filters,inspect,maxPairs});
  }
  const far=await raster(null,false);
  out.farControlSha256=sha(Buffer.from(far.b64,'base64'));
  if(out.farControlSha256!==out.oldFarControlSha256) {
    fs.writeFileSync(path.join(base,'failed-far-control.f32'),Buffer.from(far.b64,'base64'));
  }
  assert.equal(out.farControlSha256,out.oldFarControlSha256);

  for(const {slot,zoom,camera} of near.targets.filter(item=>item.zoom===36&&[3364,3892].includes(item.slot))){
    const name=slot+'-z'+zoom;
    await page.evaluate(camera=>window.__galaxyViewer.setCamera(camera),camera);
    await raster(null,false);
    const prior=sched.targets.find(v=>v.slot===slot).rows.find(row=>row.zoom===zoom);
    const rows=out.cases[name]=[];
    for(const limit of [undefined,2_000_000,250_000,50_000,12_800,6400,undefined]){
      const {b64,witness,admission,dynamicSha256,weightSha256,geometry,countSha256,capSha256}=await raster({mode:0,slot,expectedFade:prior.kept_parent_fraction},true,limit);
      const sha256=sha(Buffer.from(b64,'base64'));
      if(limit===undefined)assert.equal(sha256,near.captures[name].stock.sha256);
      assert.equal(dynamicSha256,prior.dynamic_sha256);
      assert.equal(weightSha256,prior.weights_sha256);
      const children=admission.slice(1);
      const row={limit:limit??null,sha256,countSha256,capSha256,geometry,scheduled:witness.ownedChildren.length,parentTiles:admission[0].admittedTiles.length,children};
      if(rows.length>0){
        assert.equal(countSha256,rows[0].countSha256,'Changing list capacity must not change culling');
        assert.deepEqual(geometry,rows[0].geometry);
        assert.deepEqual(children.map(c=>[c.id,c.supportTiles]),rows[0].children.map(c=>[c.id,c.supportTiles]));
      }
      rows.push(row);
      console.log(name,limit??'control',row.parentTiles,children.map(c=>[c.id,c.admittedTiles.length,c.supportTiles]));
    }
  }
  assert.deepEqual(errors,[]);
  await page.close();
}finally{await browser.close();}
fs.writeFileSync(path.join(base,'pressure.json'),JSON.stringify(out,null,2)+'\n');
