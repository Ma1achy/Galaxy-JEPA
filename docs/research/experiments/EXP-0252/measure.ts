import { createHash } from 'node:crypto';
import { findScenario } from './stock/src/photometric/presets';
import { inspectPlaybackFixture, evaluateDynamicalMerger as stock } from './stock/src/photometric/sim/merger-sim';
import { evaluateDynamicalMerger as candidate } from './candidate/src/photometric/sim/merger-sim';
import { evaluateDynamicalMerger as gateOnly } from './gate-only/src/photometric/sim/merger-sim';

const methods = { stock, gateOnly, candidate };
const sceneNames = [
  'Merger: long tails',
  'Merger: the Mice',
  'Merger: minor, a stream',
  'Merger: dry (two ellipticals)',
];
const endpointDigest = (state: unknown): string => createHash('sha256').update(
  JSON.stringify(state, (_key, value) => ArrayBuffer.isView(value) ? Array.from(value as Float32Array) : value),
).digest('hex');
const dist = (a: readonly number[], b: readonly number[]): number => Math.hypot(...a.map((x, i) => x - b[i]!));
const coreVector = (state: ReturnType<typeof stock>): number[] => [...state.core0, ...state.core1];

const rows = sceneNames.map(name => {
  const config = findScenario(name).params;
  const sim = inspectPlaybackFixture(config);
  const steps = sim.snapSteps;
  const chosen = steps[sim.nSnapsChosen - 1]!;
  const total = steps.at(-1)!;
  const timeline = (step: number): number => step <= chosen
    ? (step / chosen) * 10
    : 10 + ((step - chosen) / (total - chosen)) * 14;
  const oracle = (step: number): number[] => {
    const j = steps.findIndex(s => s >= step);
    const hi = Math.max(1, j);
    const lo = hi - 1;
    const w = (step - steps[lo]!) / (steps[hi]! - steps[lo]!);
    return Array.from({ length: 6 }, (_, axis) => {
      const raw = sim.coreSnaps[lo * 6 + axis]! * (1 - w) + sim.coreSnaps[hi * 6 + axis]! * w;
      return (raw - sim.frameCentre[axis % 3]!) * sim.frameScale;
    });
  };
  const terminal = [sim.nSnapsChosen - 1, steps.length - 1].map(j => ({
    atStep: steps[j]!, stride: steps[j]! - steps[j - 1]!, priorStride: steps[j - 1]! - steps[j - 2]!,
    midpoint: (steps[j]! + steps[j - 1]!) / 2,
  }));
  const positions = [...terminal.map(t => t.midpoint),
    ...Array.from({ length: 10 }, (_, i) => (i + .37) * (chosen / 10)),
    ...Array.from({ length: 10 }, (_, i) => chosen + (i + .37) * ((total - chosen) / 10)),
  ];
  const centre = stock({ ...config, mTime: 10 });
  const evaluate = (test: typeof stock, mTime: number) => {
    const state = test({ ...config, mTime });
    if (state.tracers.length !== centre.tracers.length || state.gasTracers.length !== centre.gasTracers.length) {
      throw Error('A timeline evaluation changed the scene size.');
    }
    const sum = [...state.tracers, ...state.gasTracers].reduce((v,t) => v+t.x+t.y+t.z,0);
    if (!Number.isFinite(sum)) throw Error('Playback contains nonfinite coordinates.');
    return state;
  };
  const refEndpoints = [0,10,24].map(time => endpointDigest(evaluate(stock,time)));
  const metrics = Object.fromEntries(Object.entries(methods).map(([id,test]) => {
    const errors = positions.map(step => dist(coreVector(evaluate(test,timeline(step))), oracle(step)));
    const discontinuities = [9.999, 10.001].map(t => [1e-4, 1e-5, 1e-6].map(eps =>
      dist(coreVector(evaluate(test,t-eps)),coreVector(evaluate(test,t+eps)))
    ));
    const endpoints = [0,10,24].map(time => endpointDigest(evaluate(test,time)));
    const exactEndpoints = endpoints.every((digest,i) => digest===refEndpoints[i]);
    const nanIsPreset = endpointDigest(evaluate(test,NaN)) === refEndpoints[1];
    if (!exactEndpoints || !nanIsPreset) throw Error('An exact endpoint or non-finite fallback changed.');
    if (id==='candidate' && Math.max(...errors)>1e-10) throw Error('Candidate missed the independent physical-step oracle.');
    const dt = 1e-5;
    const join = coreVector(evaluate(test,10));
    const left = dist(join,coreVector(evaluate(test,10-dt)))/dt;
    const right = dist(join,coreVector(evaluate(test,10+dt)))/dt;
    return [id, { maxCoreError: Math.max(...errors), terminalCoreErrors: errors.slice(0,2), discontinuities,
      exactEndpoints, nanIsPreset, leftAndRightSpeed: [left,right] }];
  }));
  return {name, seed: config.seed, chosen, total, terminal, metrics, refEndpoints,
    tracers: centre.tracers.length, gas: centre.gasTracers.length };
});

console.log(JSON.stringify({experiment:'EXP-0252', rows}, null, 2));
