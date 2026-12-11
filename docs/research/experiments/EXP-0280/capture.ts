import {findScenario} from './src/photometric/presets';
import {inspectPlaybackFixture} from './src/photometric/sim/merger-sim';

const frozen = [
  ['Merger: spiral meets elliptical',7252],
  ['Merger: polar collision',2685],
  ['Merger: three-armed pair',5426],
  ['Merger: coalescing',3921],
] as const;
const catalogue=[];
for(const [name,seed] of frozen){
  const p=findScenario(name).params;
  if(p.seed!==seed)throw Error('Preset pin '+name);
  const sim=inspectPlaybackFixture(p);
  const gas=[];
  for(const gm of sim.gasMeta){
    for(let i=0;i<gm.nR*gm.nPhi;i++){
      const j=gm.offset+i;
      if(sim.roleArr[j]!==3||sim.galArr[j]!==gm.gal)throw Error('Gas role/progenitor index '+name);
      gas.push(j);
    }
  }
  if(gas.length===0||gas.some((j,i)=>j!==sim.nStellar+i))throw Error('Missing gas suffix '+name);
  const ids=gas.map(j=>sim.galArr[j]);
  const masses=sim.gals.map(g=>g.mass);
  const rd=sim.gals.map(g=>g.rd);
  const snaps=[0,sim.nSnapsChosen-1,sim.nSnapsChosen+sim.nSnapsFuture-1];
  for(const [phase,snap] of Object.entries(snaps)){
    const step=sim.snapSteps[snap];
    const positions=[];
    for(const j of gas){
      const k=3*(snap*sim.nTracers+j);
      positions.push(sim.posSnaps[k],sim.posSnaps[k+1],sim.posSnaps[k+2]);
    }
    const cores=Array.from(sim.coreSnaps.subarray(snap*6,snap*6+6));
    if(!cores.concat(positions).every(x=>Number.isFinite(x)&&x===Math.fround(x)))throw Error('Snapshot values');
    catalogue.push({name,seed,phase:['first','chosen','last'][Number(phase)],snap,step,
      nTracers:sim.nTracers,nStellar:sim.nStellar,progenitorCounts:[0,1].map(g=>ids.filter(x=>x===g).length),
      cores,positions,ids,masses,rd});
  }
}
console.log(JSON.stringify(catalogue));
