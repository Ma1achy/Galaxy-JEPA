import {findScenario} from './src/photometric/presets';
import {inspectPlaybackFixture} from './src/photometric/sim/merger-sim';

const designs = [
  ['Sketches, torn apart',2207,2207],
  ['Layered: lensed merger',2936,2936],
  ['Merger: long tails',4038,41038],
  ['Merger: minor, a stream',5194,45194],
  ['Merger: dry (two ellipticals)',6166,6166],
] as const;
const rows=[];
for(const [name,presetSeed,seed] of designs){
  const preset=findScenario(name).params;
  if(preset.seed!==presetSeed)throw Error('Source preset changed '+name);
  const sim=inspectPlaybackFixture({...preset,seed});
  const gas=[];
  for(const gm of sim.gasMeta){
    for(let i=0;i<gm.nR*gm.nPhi;i++){
      const j=gm.offset+i;
      if(sim.roleArr[j]!==3||sim.galArr[j]!==gm.gal)throw Error('Gas role/progenitor '+name);
      gas.push(j);
    }
  }
  if(gas.some((j,i)=>j!==sim.nStellar+i)||(!gas.length)!==(seed===6166))throw Error('Gas selection '+name);
  const ids=gas.map(j=>sim.galArr[j]);
  const masses=sim.gals.map(g=>g.mass),rds=sim.gals.map(g=>g.rd);
  const snaps=[0,sim.nSnapsChosen-1,sim.nSnapsChosen+sim.nSnapsFuture-1];
  for(const [phase,snap] of Object.entries(snaps)){
    const positions=[];
    for(const j of gas){
      const k=3*(snap*sim.nTracers+j);
      positions.push(sim.posSnaps[k],sim.posSnaps[k+1],sim.posSnaps[k+2]);
    }
    const cores=Array.from(sim.coreSnaps.subarray(snap*6,snap*6+6));
    if(!cores.concat(positions).every(x=>Number.isFinite(x)&&x===Math.fround(x)))throw Error('Snapshot values');
    rows.push({name,presetSeed,seed,phase:['first','chosen','last'][Number(phase)],snap,step:sim.snapSteps[snap],
      nTracers:sim.nTracers,nStellar:sim.nStellar,gasIDs:gas,
      progenitorCounts:[0,1].map(g=>ids.filter(x=>x===g).length),
      cores,positions,ids,masses,rds});
  }
}
console.log(JSON.stringify(rows));
