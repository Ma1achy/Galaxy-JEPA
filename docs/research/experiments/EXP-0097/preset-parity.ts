import { createHash } from 'node:crypto';
import { ALL_SCENARIOS } from './src/photometric/presets';
import { generateProceduralSplats } from './src/photometric/procedural';
import { evaluateDynamicalMerger } from './src/photometric/sim/merger-sim';

function hashBytes(value: ArrayBufferView) {
  return createHash('sha256').update(Buffer.from(value.buffer, value.byteOffset, value.byteLength)).digest('hex');
}

const checks = ALL_SCENARIOS.filter(({ params }) => params.mergerActive).flatMap(({ id, params }) =>
  [3, 10, 18].map((mTime) => {
    const input = { ...params, mTime };
    const state = evaluateDynamicalMerger(input);
    const scene = generateProceduralSplats(input);
    return {
      id,
      mTime,
      dynamics: createHash('sha256').update(JSON.stringify(state)).digest('hex'),
      splats: hashBytes(scene.splats),
      residuals: hashBytes(scene.residuals),
    };
  }),
);
console.log(JSON.stringify(checks, null, 2));
