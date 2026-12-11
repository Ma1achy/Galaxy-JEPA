import {findScenario} from './src/photometric/presets';
import {inspectPlaybackFixture} from './src/photometric/sim/merger-sim';
const rows = [];
for (const name of ['Merger: long tails', 'Merger: the Mice', 'Merger: minor, a stream']) {
  const {params:p}=findScenario(name);
  const sim=inspectPlaybackFixture(p);
  const phases=[0,sim.nSnapsChosen-1,sim.coreSnaps.length/6-1];
  const last=sim.nSnapsChosen+sim.nSnapsFuture-1;
  if(phases[2]!==last)throw Error('Snapshot total');
  const masses=sim.gals.map(g=>g.mass);
  const gas=[];
  for(const gm of sim.gasMeta){
    for(let i=0;i<gm.nR*gm.nPhi;i++){
      const j=gm.offset+i;
      if(sim.roleArr[j]!==3||sim.galArr[j]!==gm.gal)throw Error('Gas indices');
      gas.push(j);
    }
  }
  if(gas.some((j,i)=>j!==sim.nStellar+i)||gas.length!==sim.nTracers-sim.nStellar)throw Error('Gas suffix');
  for(let i=0;i<phases.length;i++){
    const snap=phases[i],positions=[];
    for(const j of gas){
      const off=3*(snap*sim.nTracers+j);
      positions.push(sim.posSnaps[off],sim.posSnaps[off+1],sim.posSnaps[off+2]);
    }
    rows.push({state:{name,seed:p.seed,mTime:[0,10,24][i],q:masses[1]/masses[0],
                      rds:sim.gals.map(g=>g.rd),cores:Array.from(sim.coreSnaps.subarray(snap*6,snap*6+6)),
                      positions,galaxyIDs:gas.map(j=>sim.galArr[j])},
               meta:{snap,step:sim.snapSteps[snap],masses,massRatioParam:p.mergerMassRatio,
                     progenitorCounts:[0,1].map(id=>gas.filter(j=>sim.galArr[j]===id).length),
                     gasOffset:sim.nStellar}});
  }
}
console.log(JSON.stringify(rows));
