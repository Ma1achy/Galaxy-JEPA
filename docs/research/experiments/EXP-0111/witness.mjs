import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';

const here = dirname(fileURLToPath(import.meta.url));
const control = resolve(here,'control/web');
const probe = resolve(here,'probe/web');
const requireProbe = createRequire(resolve(probe,'package.json'));
const esbuild = requireProbe('esbuild');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const hash = a => sha(Buffer.from(a.buffer, a.byteOffset, a.byteLength));
const publicEntry = `
export { findScenario } from './src/photometric/presets.ts';
export { generateProceduralSplats } from './src/photometric/procedural.ts';
export { CameraStarfieldRefiner } from './src/photometric/subsystems/camera-starfield.ts';
`;
async function importModule(dir) {
  const bundle = await esbuild.build({stdin:{contents:publicEntry,resolveDir:dir},bundle:true,write:false,platform:'node',format:'esm'});
  return import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
}
const workerExports = resolve(here, 'worker.cjs');
await esbuild.build({entryPoints:[resolve(probe,'src/photometric/lod-worker.ts')],bundle:true,platform:'node',format:'cjs',outfile:workerExports});
const workerShim = `
const {parentPort, workerData}=require('node:worker_threads');
globalThis.self = {
  postMessage(result, transfer) {
    const expected = result.entries.flatMap(e => e.sourceAnchors ? [e.buffer,e.sourceAnchors] : [e.buffer]);
    if (expected.length !== transfer.length || expected.some((v,i) => transfer[i] !== v)) throw Error('Worker transfer list differs from response');
    parentPort.postMessage(result, transfer);
    parentPort.postMessage({type:'transferAudit', transferred:transfer.length, detached:transfer.every(b=>!b.byteLength)});
  },
};
require(workerData);
parentPort.on('message', data=>{
  globalThis.self.onmessage({data});
  parentPort.postMessage({type:'requestComplete'});
});
`;
const worker = new Worker(workerShim,{eval:true,workerData:workerExports});
function dispatch(request) {
  return new Promise((yes,no) => {
    const messages=[];
    worker.once('error',onError);
    function onError(error) {worker.off('message',onMessage); no(error);}
    function onMessage(message) {
      if (message.type === 'requestComplete') {
        worker.off('message',onMessage); worker.off('error',onError);
        return yes(messages);
      }
      messages.push(message);
    }
    worker.on('message',onMessage);
    worker.postMessage(request);
  });
}
const cameraBase = {mode:'orbit', inclDeg:22,azDeg:0,paDeg:0,winding:1,zoom:36,width:1280,height:1280,baseScale256:58.32701158731756,persp:0,panGal:[0,0,0],autoPersp:false};
const inputs = (m,p) => m.generateProceduralSplats({...m.findScenario('spiral').params,...p});
const N=16;
const modelKey='exp0111/spiral-628';
const initial = (m, scene, track) => {
  const r = new m.CameraStarfieldRefiner(track);
  const base = r.setModel(modelKey, scene.structureCtx, scene.resolvedStarLum1e6LsunR);
  return [r,hash(base.baseStars)];
};
const arrays = (cap,owner=true,offset=0) => ({
  s:new Float32Array(cap*N), w:new Float32Array(cap+offset).fill(-17), a:owner?new Int32Array(cap).fill(-23):undefined,
});
const frame = (r, cam, b, cap, offset=0, budget=0) => {
  const stats=r.updateDynamicOctree(cam,b.s,b.w,offset,cap,false,budget,b.a);
  const n=stats.dynamicPrimCount;
  const owners=b.a?.subarray(0,n);
  return {n,s:hash(b.s.subarray(0,n*N)),w:hash(b.w.subarray(offset,offset+n)),a:owners&&hash(owners),
          owned:owners&&owners.reduce((sum,id)=>sum+(id>=0),0),stats};
};
const equal = (a,b,track=true) => {
  assert.equal(a.n,b.n);assert.equal(a.s,b.s);assert.equal(a.w,b.w);
  if (track) {assert.equal(a.a,b.a);assert.equal(a.owned,b.owned);}
};
const report={};
try {
  const stock=await importModule(control), test=await importModule(probe);
  const p={seed:628,nFgStars:0,gcSwarm:.8};
  const reference=inputs(stock,p), traced=inputs(test,p);
  assert.equal(hash(reference.splats),hash(traced.splats));
  const ctx=traced.structureCtx;
  assert(ctx.anchors.some(a=>a.kind===0)); assert(ctx.anchors.some(a=>a.kind===2));
  const target=ctx.anchors.find(a=>a.kind===1 && a.lum1e6Lsun>2 && a.x>0.5);
  assert(target);
  const cam={...cameraBase,panGal:[target.x,target.y,target.z]};
  const [vanilla,vbase]=initial(stock,reference,false);
  const [cold,cbase]=initial(test,traced,true);
  const [disabled,dbase]=initial(test,traced,false);
  const [preloaded,pbase]=initial(test,traced,true);
  assert.equal(vbase,cbase);assert.equal(vbase,dbase);assert.equal(vbase,pbase);
  await dispatch({type:'setContext',modelKey,ctx,trackYoungAnchors:true});
  const pref={type:'prefetch',modelKey,poses:[cam],knownKeys:[],maxNewCells:1500};
  let [result,transfer]=await dispatch(pref);
  assert.equal(result.type,'prefetchedCells');assert(transfer.detached);
  assert.equal(result.modelKey,modelKey);assert(result.entries.length<=pref.maxNewCells);
  assert.equal(transfer.transferred,result.entries.length+result.entries.filter(e=>!!e.sourceAnchors).length);
  assert(result.entries.some(e=>e.sourceAnchors && new Int32Array(e.sourceAnchors).some(x=>x>=0)));
  const allKeys=result.entries.map(e=>e.key53);
  assert.notEqual(allKeys.length,0);assert.equal(new Set(allKeys).size,allKeys.length);
  assert.equal(preloaded.ingestPrefetchedCells('old/model',result.entries),0);
  assert.equal(preloaded.getCachedKeyList().length,0);
  assert.equal((await dispatch({...pref,modelKey:'old/model'})).length,0);
  const valid=result.entries.find(e=>e.sourceAnchors?.byteLength);
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,[{key53:valid.key53,buffer:valid.buffer}]),0);
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,[{...valid,sourceAnchors:new ArrayBuffer(1)}]),0);
  const bad=new Int32Array(valid.sourceAnchors.slice(0));bad[0]=ctx.anchors.length+1;
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,[{...valid,sourceAnchors:bad.buffer}]),0);
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,result.entries),result.entries.length);
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,result.entries),0);
  const [again]=await dispatch(pref);
  assert.deepEqual(again.entries.map(e=>[e.key53,sha(Buffer.from(e.buffer)),e.sourceAnchors?sha(Buffer.from(e.sourceAnchors)):null]),
                   result.entries.map(e=>[e.key53,sha(Buffer.from(e.buffer)),e.sourceAnchors?sha(Buffer.from(e.sourceAnchors)):null]));
  const moved={...cam,zoom:14,panGal:cam.panGal.map(x=>x+.014)};
  const [bounded,capAudit]=await dispatch({...pref,poses:[moved,cam],knownKeys:allKeys.slice(0,12),maxNewCells:36});
  assert.equal(bounded.entries.length,36);assert(capAudit.detached);
  assert(bounded.entries.every(e=>!allKeys.slice(0,12).includes(e.key53)));
  const cap=76000, off=5;
  const a=arrays(cap,false,off),b=arrays(cap,true,off),c=arrays(cap,false,off),d=arrays(cap,true,off);
  const baseFrame=frame(vanilla,cam,a,cap,off), localFrame=frame(cold,cam,b,cap,off);
  const prefetchedFrame=frame(preloaded,cam,d,cap,off);
  equal(baseFrame,localFrame,false);equal(baseFrame,frame(disabled,cam,c,cap,off),false);equal(localFrame,prefetchedFrame);
  assert(localFrame.owned>0);assert(prefetchedFrame.stats.cellMisses<localFrame.stats.cellMisses);
  assert(d.w.subarray(0,off).every(v=>v===-17));assert(d.a.subarray(prefetchedFrame.n).every(v=>v===-23));
  const retainedOwners=d.a.subarray(0,prefetchedFrame.n);
  const pop=new Uint32Array(d.s.buffer);
  const macroSlots = new Set();
  const macroWords = new Uint32Array(traced.splats.buffer,traced.splats.byteOffset,traced.splats.length);
  for (const anchor of ctx.anchors) {
    if (anchor.kind !== 1 || anchor.macroRootSlot === undefined) continue;
    const slot = anchor.macroRootSlot;
    assert(!macroSlots.has(slot));
    macroSlots.add(slot);
    assert((macroWords[slot*N+3]>>>20&7)===3);
    assert((macroWords[slot*N+3]>>>8&15)===6);
    assert.deepEqual(Array.from(traced.splats.subarray(slot*N,slot*N+3)),
                     [anchor.x,anchor.y,anchor.z]);
  }
  assert(macroSlots.size>0);
  let hII=0,gc=0,child=0;
  for(let i=0;i<prefetchedFrame.n;i++){
    const arch=(pop[i*N+3]>>>20)&7;
    const comp=(pop[i*N+3]>>>8)&15;
    if(arch===2){hII++;assert.equal(retainedOwners[i],-1);}
    if(arch===4 && comp===1){gc++;assert.equal(retainedOwners[i],-1);}
    if(retainedOwners[i]!==-1){child++;assert.equal(arch,4);assert.equal(comp,6);assert.equal(ctx.anchors[retainedOwners[i]].kind,1);assert(macroSlots.has(ctx.anchors[retainedOwners[i]].macroRootSlot));}
  }
  assert(hII>0&&child>0);
  const warm=frame(preloaded,cam,d,cap,off);assert(warm.stats.weightsUnchanged);equal(localFrame,warm);
  d.a=new Int32Array(cap).fill(-31);
  const differentArray=frame(preloaded,cam,d,cap,off);assert(!differentArray.stats.weightsUnchanged);equal(localFrame,differentArray);
  equal(frame(cold,moved,b,cap,off),frame(preloaded,moved,d,cap,off));
  equal(frame(preloaded,cam,d,cap,off),localFrame);
  // Force a known owned cell across the hard slot ceiling without changing production scheduling.
  // This is a buffer-alignment stress fixture, not a natural dense stellar cell.
  const get=cold.getOrGenerateOctreeCell.bind(cold);
  const scheduled=[];
  cold.getOrGenerateOctreeCell=(...args)=>{const z=get(...args); if(z.block.length) scheduled.push(z); return z;};
  cold.lastPoseKey='';
  frame(cold,cam,b,cap,off);
  cold.getOrGenerateOctreeCell=get;
  const ownedIndex=scheduled.findIndex(cell=>cell.sourceAnchors?.some(id=>id>=0));
  assert(ownedIndex>=0);
  const ownedCell=scheduled[ownedIndex];
  const start=scheduled.slice(0,ownedIndex).reduce((sum, cell)=>sum+cell.block.length/N,0);
  const candidate=result.entries.find(e=>sha(Buffer.from(e.buffer))===hash(ownedCell.block));
  assert(candidate);
  const ar=new Int32Array(candidate.sourceAnchors);
  assert(ar.length>0);
  const packed=new Uint8Array((cap+17)*N*4), owners=new Int32Array(cap+17);
  const chunk=new Uint8Array(candidate.buffer);
  for(let i=0; i<owners.length; i+=ar.length){
    const count=Math.min(ar.length,owners.length-i);
    packed.set(chunk.subarray(0,count*N*4),i*N*4);
    owners.set(ar.subarray(0,count),i);
  }
  const oversized={key53:candidate.key53,buffer:packed.buffer,sourceAnchors:owners.buffer};
  const [partialRef]=initial(test,traced,true), [partialStock]=initial(stock,reference,false);
  assert.equal(partialRef.ingestPrefetchedCells(modelKey,[oversized]),1);
  assert.equal(partialStock.ingestPrefetchedCells(modelKey,[oversized]),1);
  const partial=frame(partialRef,cam,d,cap,off);
  assert.equal(partial.n,cap);equal(partial,frame(partialStock,cam,a,cap,off),false);
  assert.deepEqual(d.a.subarray(start,cap),owners.subarray(0,cap-start));
  assert(d.a.subarray(start,cap).some(id=>id>=0));
  assert.equal(hash(d.s.subarray(start*N,cap*N)),sha(Buffer.from(packed.subarray(0,(cap-start)*N*4))));
  const truncation={syntheticOversizedCell:true,cellRecords:owners.length,start,cap,copiedPrefix:cap-start,
                    ownedInPrefix:d.a.subarray(start,cap).reduce((sum,id)=>sum+(id>=0),0),
                    ...Object.fromEntries(['n','s','w','a'].map(k=>[k,partial[k]]))};
  equal(frame(cold,cam,b,cap,off),localFrame);
  // Force deferral deterministically with a synthetic monotonic clock; this is not a timer benchmark.
  const [deferred]=initial(test,traced,true);
  const db=arrays(cap,true,off);
  const nativePerformance=globalThis.performance;
  let ticks=0;
  const deferredFrames=[];
  try {
    globalThis.performance={now:()=>++ticks};
    const waiting=frame(deferred,cam,db,cap,off,.1);
    assert(waiting.stats.budgetExhausted); assert.equal(waiting.n,0);
    assert.equal(deferred.ingestPrefetchedCells(modelKey,result.entries),result.entries.length);
    for(let i=1;i<=7;i++){
      const next=frame(deferred,cam,db,cap,off,.1);
      assert.equal(next.n,localFrame.n);assert.equal(next.s,localFrame.s);assert.equal(next.a,localFrame.a);
      assert.equal(next.stats.fadingIn,i<6);
      if(i<6){
        assert(Math.abs(db.w[off+db.w.subarray(off,off+next.n).findIndex(x=>x>0)])>0);
        const original=localFrame;
        const normalWeights=b.w;
        for(let j=off;j<off+next.n;j++) assert(Math.abs(db.w[j]-normalWeights[j]*i/6)<=1e-7);
        assert.notEqual(next.w,original.w);
      }else equal(localFrame,next);
      deferredFrames.push({frame:i,fadingIn:next.stats.fadingIn,weightsUnchanged:next.stats.weightsUnchanged,weightSha:next.w});
    }
    assert(deferredFrames.at(-1).weightsUnchanged);
  } finally {globalThis.performance=nativePerformance;}
  // Model lifetime isolation. Warm caches from two models may share coordinates and cell keys.
  const other=inputs(test,{...p,seed:941});
  preloaded.setModel('exp0111/spiral-941',other.structureCtx,other.resolvedStarLum1e6LsunR);
  assert.equal(preloaded.getCachedKeyList().length,0);
  assert.equal(preloaded.ingestPrefetchedCells(modelKey,result.entries),0);
  assert.equal(preloaded.getCachedKeyList().length,0);
  const otherCold=new test.CameraStarfieldRefiner(true);
  otherCold.setModel('exp0111/spiral-941',other.structureCtx,other.resolvedStarLum1e6LsunR);
  const replaced=frame(preloaded,cam,d,cap,off);
  equal(replaced,frame(otherCold,cam,b,cap,off));
  assert.notEqual(replaced.s,localFrame.s);
  // The worker can be opted out again, including reuse of the same model key.
  await dispatch({type:'setContext',modelKey,ctx,trackYoungAnchors:false});
  const [plain,plainAudit]=await dispatch({...pref,maxNewCells:36});
  assert(plainAudit.detached);assert.equal(plain.entries.length,36);
  assert(plain.entries.every(e=>!e.sourceAnchors));assert.equal(plainAudit.transferred,36);
  assert.deepEqual(plain.entries.map(e=>[e.key53,sha(Buffer.from(e.buffer))]),
                   result.entries.slice(0,36).map(e=>[e.key53,sha(Buffer.from(e.buffer))]));
  report.youngMacroSlotCount=macroSlots.size;
  report.rawMacroSha=hash(reference.splats);report.rawBaseSha=vbase;
  report.mainComparison={cold:localFrame,warm,prefetched:prefetchedFrame};
  report.realWorker={cells:result.entries.length,transferred:transfer.transferred,bounded:bounded.entries.length,optedOut:plain.entries.length};
  report.exclusions={hII,gc,youngOwned:child,modelAnchorKinds:ctx.anchors.reduce((a,x)=>{a[x.kind]=(a[x.kind]??0)+1;return a;}, {})};
  report.partial=truncation;
  report.deferredWorkerBirth=deferredFrames;
  report.flags=['worker detached every transfer','raw stock parity','stable owner indices per model key','stale worker request and inbound blocks rejected','missing or malformed sidecars rejected','memo array identity','return after pose change','new model invalidates cache','deadline simulation and 6-frame deferred worker birth ramp'];
} finally {await worker.terminate();}
console.log(JSON.stringify(report,null,2));
