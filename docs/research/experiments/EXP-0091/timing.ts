import {performance} from 'node:perf_hooks';
import { findScenario } from './stock/src/photometric/presets';
import { generateProceduralSplats as stock } from './stock/src/photometric/procedural';
import { generateProceduralSplats as prototype } from './prototype/src/photometric/procedural';

const modes = [
  ['stock', stock],
  ['prototype-default', (params) => prototype(params)],
  ['prototype-capture', (params) => prototype(params,{obRootDonorSceneRevision:'exp0091:benchmark'})],
] as const;
type Model = ReturnType<typeof prototype>;
const p = ['spiral', 'barred', 'flocculent'].map(id=>({id, params: {...findScenario(id).params,nFgStars:0}}));
function median(x: number[]) {
  return [...x].sort((a,b)=>a-b)[Math.floor(x.length/2)];
}
const summary = p.map(({id, params})=>{
  for (let i=0; i<8; i++) for (const [, run] of modes) run(params);
  const samples: Record<string, number[]> = Object.fromEntries(modes.map(([name])=>[name,[]]));
  let records: Model['obRootDonors'];
  for (let round=0; round<15; round++) {
    for (let index=0; index<modes.length; index++) {
      const [name, run] = modes[(index+round)%modes.length];
      const start = performance.now();
      let last: Model;
      for (let i=0; i<12; i++) last = run(params);
      samples[name].push((performance.now()-start)/12);
      if (name === 'prototype-capture') records = last!.obRootDonors;
    }
  }
  return {id, sidecarRecords:records?.length, sidecarJsonBytes:Buffer.byteLength(JSON.stringify(records)),
    samples_ms:samples, median_ms:Object.fromEntries(Object.entries(samples).map(([name,row])=>[name,median(row)]))};
});
console.log(JSON.stringify({node:process.version, platform:process.platform, arch:process.arch, summary},null,2));
