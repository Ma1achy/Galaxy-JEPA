import { deepStrictEqual, equal, ok } from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { generateProceduralSplats } from './web/src/photometric/procedural';
import { FourArySplatHierarchy } from './web/src/photometric/lod-cache';
import { CameraStarfieldRefiner } from './web/src/photometric/subsystems/camera-starfield';
import { tierBudgets } from './web/src/photometric/subsystems/galaxy-field';
import defaults from './web/src/photometric/procedural_defaults.json';
import type { CameraState } from './web/src/rosse-core/camera';
import { SplatArchetype, SplatComponent, SplatProvenance } from './web/src/photometric/types';
import type { ProceduralGalaxyParams } from './web/src/photometric/types';

const low=JSON.parse(readFileSync('evidence/0305-native-receipt.json','utf8')).frames[0];
const fine=JSON.parse(readFileSync('capture/result.json','utf8')).frames[0];
const hash=(v:Float32Array)=>createHash('sha256').update(Buffer.from(v.buffer,v.byteOffset,v.byteLength)).digest('hex');
const split=defaults.hierarchy;
const summarize=(v:Float32Array)=>({length:v.length,nonzero:v.reduce((a,b)=>a+Number(b!==0),0),sha256:hash(v)});

const name=(list:Record<string,number>,id:number)=>Object.entries(list).find(([,v])=>v===id)?.[0]??String(id);

function replay(frame:typeof low, trackYoungAnchors=false) {
  const params=frame.params as ProceduralGalaxyParams;
  const camera=frame.camera as CameraState;
  const data=generateProceduralSplats(params);
  equal(hash(data.splats),frame.macroHash);
  equal(hash(data.residuals),frame.residualHash);
  const field=new CameraStarfieldRefiner(trackYoungAnchors);
  const base=field.setModel(`full:${JSON.stringify(params)}`,data.structureCtx,data.resolvedStarLum1e6LsunR);
  equal(base.baseCount,frame.baseCount);
  equal(hash(base.baseStars),frame.baseHash);
  const dynamicCap=tierBudgets(params.qualityTier,false).octreeDynamicCap;
  const hierarchy=new FourArySplatHierarchy({
    maxLevel:split.max_level,childPoolCapacity:split.child_pool_capacity,
    hashCapacity:split.hash_table_capacity,maxSpawnsPerFrame:split.max_spawns_per_frame,
    rSplitPx:split.r_split_px,rFadePx:split.r_fade_px,etaSpread:split.eta_spread,
  });
  hierarchy.setBaseScene(data.splats,data.count,params.seed,split.brick_size);
  const childOffset=data.count;
  const baseOffset=childOffset+hierarchy.childPoolCapacity;
  const dynamicOffset=baseOffset+base.baseCount;
  const weights=new Float32Array(dynamicOffset+dynamicCap);
  const dynamic=new Float32Array(dynamicCap*16);
  const owners=trackYoungAnchors?new Int32Array(dynamicCap):undefined;
  const steps=[];
  let total=0;
  for(let warm=0;warm<3;warm++) {
    const {tasks,stats:hierarchyStats}=hierarchy.update(camera,weights,false);
    weights.fill(1,baseOffset,dynamicOffset);
    const stats=field.updateDynamicOctree(camera,dynamic,weights,dynamicOffset,dynamicCap,false,0,owners);
    total=dynamicOffset+stats.dynamicPrimCount;
    steps.push({warm,hierarchyTaskCount:tasks.length,hierarchyStats,starfieldStats:stats,
      totalSlots:total,weightsHash:hash(weights.subarray(0,total))});
    if(tasks.length===0) break;
  }
  equal(total,frame.activeSlots);
  equal(hash(weights.subarray(0,total)),frame.weightsHash);
  const presumedStatic=new Float32Array(dynamicOffset);
  presumedStatic.fill(1,0,childOffset);
  presumedStatic.fill(1,baseOffset,dynamicOffset);
  deepStrictEqual(weights.subarray(0,dynamicOffset),presumedStatic);
  ok(presumedStatic.length<total);
  const dyn=dynamic.subarray(0,(total-dynamicOffset)*16);
  const words=new Uint32Array(dyn.buffer,dyn.byteOffset,dyn.length);
  const rows=Array.from({length:total-dynamicOffset},(_,i)=>{
    const flags=words[16*i+3]>>>14;
    const component=name(SplatComponent,(words[16*i+3]>>>8)&15);
    const archetype=name(SplatArchetype,(flags>>>6)&7);
    const seedId=words[16*i+15];
    const provenance=name(SplatProvenance,(words[16*i+3]>>>12)&3);
    return {seedId,component,archetype,provenance,weight:weights[dynamicOffset+i],
      producerDetailTag:((flags>>>4)&3)|((flags>>>7)&4),
      ...(owners ? {youngAnchorId:owners[i]}:{})};
  });
  return {size:camera.width,steps,total,childOffset,baseOffset,dynamicOffset,
    staticHash:hash(presumedStatic),macro:summarize(weights.subarray(0,childOffset)),
    children:summarize(weights.subarray(childOffset,baseOffset)),
    base:summarize(weights.subarray(baseOffset,dynamicOffset)),
    dynamic:summarize(weights.subarray(dynamicOffset,total)),
    rows,
    dynamicPayloadSha256:hash(dyn),dynamicCap};
}

const ordinaryLow=replay(low),ordinaryHigh=replay(fine);
const cpuLow=replay(low,true),cpuHigh=replay(fine,true);
for(const [a,b] of [[ordinaryLow,cpuLow],[ordinaryHigh,cpuHigh]]) {
  equal(a.dynamicPayloadSha256,b.dynamicPayloadSha256);
  deepStrictEqual(a.dynamic,b.dynamic);
}
equal(cpuLow.staticHash,cpuHigh.staticHash);
const old=new Map(cpuLow.rows.map(row=>[row.seedId,row]));
const next=new Map(cpuHigh.rows.map(row=>[row.seedId,row]));
equal(old.size,cpuLow.rows.length);
equal(next.size,cpuHigh.rows.length);
const shared=cpuLow.rows.filter(row=>next.has(row.seedId));
const changed=shared.filter(row=>row.weight!==next.get(row.seedId)!.weight);
const newAtFine=cpuHigh.rows.filter(row=>!old.has(row.seedId));
const lostAtFine=cpuLow.rows.filter(row=>!next.has(row.seedId));
function groups(rows:typeof shared) {
  const tally:Record<string,{count:number,positive:number}>={};
  for(const row of rows) {
    const key=[row.provenance,row.component,row.archetype,row.producerDetailTag,
      row.youngAnchorId===-1?'no young owner':`young anchor ${row.youngAnchorId}`].join('/');
    const acc=tally[key]??{count:0,positive:0};
    acc.count++;
    if(row.weight>0)acc.positive++;
    tally[key]=acc;
  }
  return tally;
}
console.log(JSON.stringify({
 controlLow:cpuLow,partialHigh:cpuHigh,
 sharedIds:shared.length,changedSharedWeights:changed.length,
 fineOnlyIds:newAtFine.length,coarseOnlyIds:lostAtFine.length,
 groupCoarse:groups(cpuLow.rows),groupFine:groups(cpuHigh.rows),
 groupChangedWeights:groups(changed),groupFineOnly:groups(newAtFine),
 dynamicFullBytesMatch:cpuLow.dynamicPayloadSha256===cpuHigh.dynamicPayloadSha256,
},null,2));
