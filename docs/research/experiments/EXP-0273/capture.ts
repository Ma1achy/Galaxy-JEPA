import { findScenario } from './src/photometric/presets';
import { privateFixture } from './src/photometric/sim/merger-sim';
const rows = [];
for (const name of ['Merger: long tails', 'Merger: the Mice', 'Merger: minor, a stream']) {
  const p = findScenario(name).params;
  const sim=privateFixture(p);
  const snaps=[0,sim.nSnapsChosen-1,sim.nSnapsChosen+sim.nSnapsFuture-1];
  for (const [index,s] of snaps.entries()) {
    const cores=Array.from(sim.coreSnaps.subarray(s*6,s*6+6));
    const begin=3*(s*sim.nTracers+sim.nStellar);
    const end=3*(s+1)*sim.nTracers;
    rows.push({name,seed:p.seed,mTime:[0,10,24][index],q:sim.gals[1].mass/sim.gals[0].mass,
      rds:sim.gals.map(g=>g.rd),cores,positions:Array.from(sim.posSnaps.subarray(begin,end)),
      galaxyIDs:Array.from(sim.galArr.subarray(sim.nStellar))});
  }
}
console.log(JSON.stringify(rows));
