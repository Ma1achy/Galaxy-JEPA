import { deepStrictEqual } from 'node:assert/strict';
import { findScenario } from './stock/src/photometric/presets';
import { inspectPlaybackFixture, evaluateDynamicalMerger as stock } from './stock/src/photometric/sim/merger-sim';
import { evaluateDynamicalMerger as candidate } from './candidate/src/photometric/sim/merger-sim';

for (const name of ['Merger: long tails','Merger: the Mice','Merger: minor, a stream','Merger: dry (two ellipticals)']) {
  const p = findScenario(name).params;
  const cache = inspectPlaybackFixture(p);
  const schedule = cache.snapSteps;
  const chosen = schedule[cache.nSnapsChosen - 1]!;
  const total = schedule.at(-1)!;
  if (schedule[0] !== 0 || schedule.some((s,i) => !Number.isInteger(s) || (i > 0 && s <= schedule[i-1]!))) throw Error('Bad schedule');
  if (schedule.length !== cache.nSnapsChosen+cache.nSnapsFuture || total !== chosen+279) throw Error('Bad schedule metadata');
  const warnings: string[] = [];
  for (const [key, wanted] of [[-Infinity,0],[-1,0],[-0,0],[0,0],[10,10],[24,24],[25,24],[Infinity,24],[NaN,10],[undefined,10]] as const) {
    try { deepStrictEqual(candidate({...p,mTime:key}),stock({...p,mTime:wanted})); }
    catch (e) { warnings.push(`${key}: ${String(e).slice(0,300)}`); }
  }
  let maxError = 0;
  for (const [i, step] of schedule.entries()) {
    const t = step <= chosen ? 10 * (step / chosen) : 10 + 14 * ((step - chosen) / (total - chosen));
    const {core0,core1} = candidate({...p,mTime:t});
    const expected = [0,1,2,3,4,5].map(axis =>
      (cache.coreSnaps[i*6+axis]! - cache.frameCentre[axis%3]!) * cache.frameScale);
    const actual = [...core0,...core1];
    maxError = Math.max(maxError, ...actual.map((v,axis) => Math.abs(v-expected[axis]!)));
  }
  if (maxError > 1e-12) throw Error('Mismatch at a recorded keyframe');
  console.log(JSON.stringify({name, scheduleLength:schedule.length, chosen,total,maxError,warnings}));
}
