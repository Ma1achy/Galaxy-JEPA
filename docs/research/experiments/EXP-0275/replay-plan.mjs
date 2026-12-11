import { checkRecords, preflight } from './preflight.mjs';

function priority(slot,seed) {
  let h = (Math.imul((slot ^ seed ^ 0x9e3779b9) >>> 0,747796405)+2891336453)>>>0;
  h=Math.imul((h >>> ((h >>> 28)+4)) ^ h,277803737)>>>0;
  return (h ^ (h>>>22))>>>0;
}

export function prepareReplay(layout, metadata, bounds, observed, records, seed) {
  if (bounds.length!==layout.activeSlots*4) return {kind:'invalid',reason:'bounds-size'};
  const plan=preflight(layout,metadata);
  if(plan.kind!=='ready')return plan;
  const checked=checkRecords(plan,bounds,observed,records);
  if(checked.kind!=='observed')return checked;
  const payload=new Uint32Array(3*plan.stagedWords);
  let cursor=0;
  for (const [i,d] of plan.descriptors.entries()) {
    const sorted=checked.tiles[i].records.map(([entry])=>({entry,slot:entry&0x7ffff}));
    sorted.sort((a,b)=>priority(a.slot,seed)-priority(b.slot,seed));
    const chosen=sorted.slice(0,d.capacity).map(s=>s.entry).sort((a,b)=>a-b);
    for (const [j,word] of chosen.entries()) {
      payload[cursor++]=d.tile;
      payload[cursor++]=j;
      payload[cursor++]=word;
    }
  }
  return {kind:'ready',payload,descriptors:plan.descriptors};
}
