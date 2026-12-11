import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {Worker} from 'node:worker_threads';

const here=dirname(fileURLToPath(import.meta.url)), web=resolve(here,'clean/web');
const sha=b=>createHash('sha256').update(b).digest('hex');
const hash=a=>sha(Buffer.from(a.buffer,a.byteOffset,a.byteLength));
const load=name=>JSON.parse(readFileSync(resolve(here,name)));
const focal=load('reference-manifest.json');
const packedRef=load('root-reference.json');
const head=readFileSync(resolve(here,'source-head.txt'),'utf8').trim();
assert.match(head,/^d631bc2/);
for(const line of readFileSync(resolve(here,'source-files.sha256'),'utf8').trim().split('\n')){
  const [digest,path]=line.split(/\s+/);
  assert.equal(sha(readFileSync(resolve(here,'clean',path))),digest,path);
}
const requireClean=createRequire(resolve(web,'package.json')), esbuild=requireClean('esbuild');
const build=await esbuild.build({stdin:{contents:`
export { findScenario } from './src/photometric/presets.ts';
export { generateProceduralSplats } from './src/photometric/procedural.ts';
export { CameraStarfieldRefiner } from './src/photometric/subsystems/camera-starfield.ts';
export { tierBudgets } from './src/photometric/subsystems/galaxy-field.ts';
export { compileBandLut, BAND_LUT_HEADER_VEC4S, BAND_LUT_N_AGE, BAND_LUT_N_STAR } from './src/photometric/spectra.ts';
export { cameraScalePx } from './src/rosse-core/camera.ts';
`,resolveDir:web},bundle:true,write:false,platform:'node',format:'esm'});
const api=await import('data:text/javascript;base64,'+Buffer.from(build.outputFiles[0].contents).toString('base64'));
const params={...api.findScenario('spiral').params,seed:628,nFgStars:0};
const scene=api.generateProceduralSplats(params);
const modelKey='exp0115/spiral-628';
const fullCap=api.tierBudgets(params.qualityTier).octreeDynamicCap;
assert.equal(hash(scene.splats),'7be340c9a36a5f4edf9300143674d317696835b82452460fd33966e208a17f67');
assert.equal(hash(scene.splats),hash(api.generateProceduralSplats(params).splats));
assert(!scene.residuals.some(v=>v!==0));
const obs={presentMode:2,surveyPreset:'custom_bands',distanceMpc:8.58,redshiftZ:0,
  bandIds:focal.filters,bandWavelengthsUm:[.6567,.6567,.8057]};
const lut=api.compileBandLut(obs).lut;
assert.equal(hash(lut),'ddb5af71f0365bb2a4a4870558c5cb54a788ce4fdd0d9ffa9b4ff310d0da087a');
assert.equal(hash(lut),hash(api.compileBandLut(obs).lut));
const stride=16;
const fp=new Uint32Array(scene.splats.buffer,scene.splats.byteOffset,scene.splats.length);
const lum=x=>Math.log1p(Math.exp(x));
const r=Math.fround;
function half(word) {
  const sign=(word&32768)?-1:1;
  const exp=(word>>>10)&31, mant=word&1023;
  assert(exp<31,'Packed age and Z must be finite');
  return exp?sign * 2**(exp-15)*(1+mant/1024): sign*mant*2**-24;
}
function axis(x,start,count){
  x=Math.max(lut[start],Math.min(lut[start+count-1],x));
  let j=1;
  while(j<count-1&&lut[start+j]<=x)j++;
  return [j-1,j,r(r(x-lut[start+j-1])/r(lut[start+j]-lut[start+j-1]))];
}
function sourceFlux(raw,words,off){
  const packed=words[off+13];
  const age=half(packed&65535), metal=half(packed>>>16);
  const [a0,a1,fa]=axis(age,5,22), [z0,z1,fz]=axis(metal,0,5);
  const ageMetal=[z0*api.BAND_LUT_N_AGE+a0,z0*api.BAND_LUT_N_AGE+a1,
                  z1*api.BAND_LUT_N_AGE+a0,z1*api.BAND_LUT_N_AGE+a1];
  const weights=[r(r(1-fa)*r(1-fz)),r(fa*r(1-fz)),r(r(1-fa)*fz),r(fa*fz)];
  const logAmp=raw[off+12];
  const exp=r(Math.exp(logAmp));
  const amp=logAmp<-16?0:logAmp>20?logAmp:logAmp<-8?
    r(exp*r(1+r(exp*r(-.5+r(exp/3))))):r(Math.log(r(1+exp)));
  const neb=Math.max(0,Math.min(1,raw[off+7]));
  const out=[0,2].flatMap(b=>[false,true].map(nebular=>{
    const start=api.BAND_LUT_HEADER_VEC4S+(nebular?api.BAND_LUT_N_STAR:0);
    const vals=ageMetal.map((v,i)=>r(lut[4*(start+v)+b]*weights[i]));
    const a=r(r(r(vals[0]+vals[1])+vals[2])+vals[3]);
    return r(amp*(nebular?r(a*neb):a));
  }));
  return {age,metal,neb,flux:out};
}
const anchors=scene.structureCtx.anchors;
const rootOwners=new Map();
for(const [anchorId,anchor] of anchors.entries()){
  if(anchor.kind!==1||anchor.macroRootSlot===undefined)continue;
  const slot=anchor.macroRootSlot;
  assert(!rootOwners.has(slot));
  assert.deepEqual(Array.from(scene.splats.subarray(slot*stride,slot*stride+3)),[anchor.x,anchor.y,anchor.z]);
  assert.equal(fp[slot*stride+3]>>>20&7,3);
  assert.equal(fp[slot*stride+3]>>>8&15,6);
  assert(Math.abs(lum(scene.splats[slot*stride+12])/anchor.lum1e6Lsun-1)<1e-6);
  rootOwners.set(slot,anchorId);
}
const nebularCandidates=Array.from(rootOwners.keys()).map(slot=>({
  slot, diagnostic:sourceFlux(scene.splats,fp,slot*stride),
})).filter(a=>a.diagnostic.neb>0);
nebularCandidates.sort((a,b)=>b.diagnostic.flux[1]-a.diagnostic.flux[1]||a.slot-b.slot);
assert(nebularCandidates.length>0&&nebularCandidates[0].diagnostic.flux[1]>0);
const slots=[3364,3892,nebularCandidates[0].slot];
assert.equal(new Set(slots).size,slots.length);
const up=[1,2,3,4,5,6,7,8,10,12,14,18,24,30,36,48,64];
const trajectory=[...up,...up.slice(0,-1).reverse()];
const targets=slots.map(slot=>{
  const anchorId=rootOwners.get(slot), anc=anchors[anchorId];
  const off=slot*stride;
  return {slot,anchorId,xyz:[anc.x,anc.y,anc.z],B:lum(scene.splats[off+12]),
    scale:Math.max(.008,...scene.splats.subarray(off+4,off+7)),spectrum:sourceFlux(scene.splats,fp,off)};
});
const poses=targets.flatMap(t=>up.map(zoom=>({...focal.camera,zoom,panGal:t.xyz})));
const workerPath=resolve(here,'worker-bundle.cjs');
await esbuild.build({entryPoints:[resolve(web,'src/photometric/lod-worker.ts')],bundle:true,
  platform:'node',format:'cjs',outfile:workerPath});
const worker=new Worker(`
const {parentPort,workerData}=require('node:worker_threads');
globalThis.self={postMessage(result,transfer) {
  const want=result.entries.flatMap(row=>row.sourceAnchors?[row.buffer,row.sourceAnchors]:[row.buffer]);
  if(want.length!==transfer.length || want.some((v,i)=>v!==transfer[i]))throw new Error('invalid worker transfer list');
  parentPort.postMessage(result,transfer);
  parentPort.postMessage({type:'receipt',detached:transfer.every(x=>x.byteLength===0),count:transfer.length});
}};
require(workerData);
parentPort.on('message',data=>{
  self.onmessage({data});
  parentPort.postMessage({type:'finished'});
});
`,{eval:true,workerData:workerPath});
function dispatch(message){
  return new Promise((done,fail)=>{
    const messages=[];
    const onError=err=>{worker.off('message',onMessage);fail(err);};
    const onMessage=msg=>{
      if(msg.type==='finished'){
        worker.off('message',onMessage);worker.off('error',onError);done(messages);
      } else messages.push(msg);
    };
    worker.once('error',onError);worker.on('message',onMessage);worker.postMessage(message);
  });
}
function create(track=true){
  const r=new api.CameraStarfieldRefiner(track);
  const base=r.setModel(modelKey,scene.structureCtx,scene.resolvedStarLum1e6LsunR);
  return {refiner:r,base:hash(base.baseStars)};
}
function buffers(cap,owner=true){
  return {packed:new Float32Array(cap*stride),weights:new Float32Array(cap+3).fill(-17),
    owners:owner?new Int32Array(cap).fill(-1):undefined};
}
function frame(pair,cam,out,cap){
  const stats=pair.refiner.updateDynamicOctree(cam,out.packed,out.weights,3,cap,false,0,out.owners);
  const n=stats.dynamicPrimCount;
  assert(out.weights.slice(0,3).every(x=>x===-17));
  return {stats,n,packed:hash(out.packed.subarray(0,n*stride)),
    weights:hash(out.weights.subarray(3,3+n)),owners:out.owners?hash(out.owners.subarray(0,n)):null};
}
function identical(a,b,owner){
  assert.equal(a.n,b.n);
  assert.equal(a.packed,b.packed);
  assert.equal(a.weights,b.weights);
  if(owner)assert.equal(a.owners,b.owners);
}
function budget(t,cam,out,n){
  const ownerRecords=[];
  const unresolvedOwners=new Set();
  const dp=new Uint32Array(out.packed.buffer,out.packed.byteOffset,out.packed.length);
  let allOwnedActive=0;
  for(let i=0;i<n;i++){
    const actor=out.owners[i],wt=out.weights[i+3],row=i*stride;
    if(actor===-1||wt<=1e-6)continue;
    assert(actor>=0 && anchors[actor]?.kind===1);
    assert.equal(dp[row+3]>>>20&7,4);
    assert.equal(dp[row+3]>>>8&15,6);
    allOwnedActive++;
    const geo=anchors[actor].macroRootSlot;
    if(geo===undefined)unresolvedOwners.add(actor);
    else assert.equal(rootOwners.get(geo),actor);
    if(actor!==t.anchorId)continue;
    const spectrum=sourceFlux(out.packed,dp,row);
    assert.equal(spectrum.neb,0);
    const id=hash(out.packed.subarray(row,row+stride)).slice(0,20);
    ownerRecords.push({index:i,id,wt,spectrum,Lr:lum(out.packed[row+12])*wt});
  }
  assert.equal(new Set(ownerRecords.map(x=>x.id)).size,ownerRecords.length);
  const C=ownerRecords.reduce((s,x)=>s+x.Lr,0);
  const diameterPx=2*Math.hypot(t.scale*api.cameraScalePx(cam),.3);
  const log2Diameter=Math.round(Math.log2(diameterPx)*16)/16;
  const q=Math.max(0,Math.min(1,(log2Diameter-3.6)/2.2));
  const fade=1.-.94*q*q*(3.-2.*q), D=Math.min(C,(1.-fade)*t.B);
  const parent=1.-D/t.B,child=C>0?D/C:0.;
  const nativeParent=r(parent),nativeChild=r(child);
  const roundTripClosure=(nativeParent*t.B+nativeChild*C)/t.B-1;
  assert(Math.abs(roundTripClosure)<6e-8);
  const p=t.spectrum.flux;
  const c=p.map((_,i)=>ownerRecords.reduce((s,x)=>s+x.wt*x.spectrum.flux[i],0));
  const mix=(ap,bp)=>p.map((val,i)=>ap[i]*val+bp*c[i]);
  const preserveNeb=[nativeParent,1,nativeParent,1];
  const scalar=[nativeParent,nativeParent,nativeParent,nativeParent];
  return {diameterPx,log2Diameter,fade,C,D,parent,nativeParent,nativeChild,roundTripClosure,
    nominalLRFraction:fade+C/t.B,retainedPositiveOwnerChildCount:ownerRecords.length,
    slotIds:ownerRecords.map(({index,id,wt,Lr})=>[index,id,wt,Lr]),
    allOwnedActive,activeOwnersMissingMacroSlot:[...unresolvedOwners],
    unmixedOwnerChildFlux:c,stockFlux:mix([fade,fade,fade,fade],1.),
    balancedParentAllTermsFlux:mix(scalar,nativeChild),
    balancedNebularPreservedFlux:mix(preserveNeb,nativeChild)};
}
function compareDeltas(current,previous){
  const ids=new Set(current), priorIds=new Set(previous);
  return {arrivals:current.filter(x=>!priorIds.has(x)),departures:previous.filter(x=>!ids.has(x))};
}
const report={head,baseMacroSha256:hash(scene.splats),olderArchiveMacroSha256:packedRef.expected_root_sha256_by_seed['628'],lutSha256:hash(lut),
  observations:obs,bandTermOrder:['F657N continuum','F657N nebular','F814W continuum','F814W nebular'],
  macroAssociationSlots:rootOwners.size,nebularDonorsTestedSelectionPool:nebularCandidates.length,
  march:trajectory,fullCap,targets:[]};
try{
  await dispatch({type:'setContext',modelKey,ctx:scene.structureCtx,trackYoungAnchors:true});
  // Reuse one worker reply per target; prefetch each requested camera family
  // on the real worker path before running the identical no-deadline sweep.
  for(const t of targets){
    const local=create(), preloaded=create(), disabled=create(false);
    assert.equal(local.base,preloaded.base);assert.equal(local.base,disabled.base);
    const relevant=poses.filter(p=>p.panGal===t.xyz);
    const [response,receipt]=await dispatch({type:'prefetch',modelKey,poses:relevant,
      knownKeys:[],maxNewCells:3200});
    assert.equal(response.type,'prefetchedCells');assert(receipt.detached);
    assert(receipt.count===response.entries.length+response.entries.filter(x=>x.sourceAnchors).length);
    assert.equal(preloaded.refiner.ingestPrefetchedCells(modelKey,response.entries),response.entries.length);
    const a=buffers(fullCap),b=buffers(fullCap),c=buffers(fullCap,false);
    const rows=[];
    let previous=[];
    for(const [index,zoom] of trajectory.entries()){
      const cam={...focal.camera,zoom,panGal:t.xyz};
      const lf=frame(local,cam,a,fullCap),wf=frame(preloaded,cam,b,fullCap),v=frame(disabled,cam,c,fullCap);
      identical(lf,wf,true);identical(lf,v,false);
      const owned=budget(t,cam,b,wf.n);
      const ids=owned.slotIds.map(x=>x[1]);
      const event=compareDeltas(ids,previous);
      rows.push({zoom,trend:index<up.length?'up':'down',
        n:wf.n,packedSha:wf.packed,weightsSha:wf.weights,ownersSha:wf.owners,
        synchronousCellMisses:lf.stats.cellMisses,prefetchedCellMisses:wf.stats.cellMisses,
        events:event,...owned});
      previous=ids;
      if(index>=up.length){
        const earlier=rows.find(row=>row.zoom===zoom);
        assert.equal(earlier.packedSha,wf.packed);
        assert.equal(earlier.weightsSha,wf.weights);
        assert.equal(earlier.ownersSha,wf.owners);
      }
    }
    const maxCap=[128,512,1024,1280,1536,1664,1792,1856,1920,1984,
                  2048,2304,2560,3072,4096,2048,1024];
    assert(rows.find(row=>row.zoom===36).n>0);
    const camb={...focal.camera,zoom:36,panGal:t.xyz};
    const naturalCaps=[];
    for(const cap of maxCap){
      const lf=frame(local,camb,a,cap),wf=frame(preloaded,camb,b,cap),vf=frame(disabled,camb,c,cap);
      identical(lf,wf,true);identical(lf,vf,false);
      const earlier=naturalCaps.find(row=>row.cap===cap);
      if(earlier){
        assert.equal(earlier.packedSha,wf.packed);
        assert.equal(earlier.weightsSha,wf.weights);
        assert.equal(earlier.ownersSha,wf.owners);
      }
      naturalCaps.push({cap,n:wf.n,packedSha:wf.packed,weightsSha:wf.weights,ownersSha:wf.owners,
                        splatsChanged:wf.stats.splatsChanged,...budget(t,camb,b,wf.n)});
    }
    report.targets.push({...t,worker:{
      prefetchedCells:response.entries.length,transferredBuffers:receipt.count,
      detached:receipt.detached,
      syncMisses:rows.reduce((s,k)=>s+k.synchronousCellMisses,0),
      workerAssistedMisses:rows.reduce((s,k)=>s+k.prefetchedCellMisses,0),
    },rows,naturalCaps});
    console.error('completed '+t.slot);
  }
} finally {await worker.terminate();}
console.log(JSON.stringify(report,null,2));
