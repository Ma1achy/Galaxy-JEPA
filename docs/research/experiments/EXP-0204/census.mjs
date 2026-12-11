import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';

const [webArg, dependencyArg] = process.argv.slice(2);
const web = resolve(webArg);
const depend = createRequire(resolve(dependencyArg, 'package.json'));
const bundle = await depend('esbuild').build({
  stdin: {
    contents: `
      export { findScenario } from './src/photometric/presets.ts';
      export { generateProceduralSplats } from './src/photometric/procedural.ts';
      export { FourArySplatHierarchy } from './src/photometric/lod-cache.ts';
      export { defaultCamera } from './src/rosse-core/camera.ts';`,
    resolveDir: web,
  },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
});
const api = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const presetIds = [
  'spiral','barred','flocculent','elliptical','edge_on','rosse_disc_no_arms',
  'rosse_ringed','rosse_dusty_spiral','antennae_merger','tng_centaurus_a',
];
const report = [];
for (const id of presetIds) {
  const preset = api.findScenario(id);
  assert.equal(preset.id, id);
  for (const seed of [7,628,941]) {
    const {splats, count} = api.generateProceduralSplats({...preset.params, seed});
    const words = new Uint32Array(splats.buffer, splats.byteOffset, splats.length);
    const counts = {
      inputRoots: count, belowBandLogAmp: 0, sentinel: 0, belowBandWithOpacity: 0,
      geometricClassEligible: 0, eligibleBelowBandLogAmp: 0,
      eligibleSentinel: 0, eligibleBelowBandWithOpacity: 0,
    };
    const faintByRoot = [];
    for (let i = 0; i < count; i++) {
      const o = i * 16;
      const pop = words[o + 3];
      const foreground = Boolean((pop >>> 14) & 2);
      const arch = (pop >>> 20) & 7;
      const comp = (pop >>> 8) & 15;
      const logAmp = splats[o + 12];
      const faint = logAmp < -16;
      const sentinel = logAmp === -22;
      const extinction = Boolean((pop >>> 14) & 4) && Boolean(words[o+14] & 0x7fff);
      const eligible = !foreground && arch !== 4 && (count < 1000 || (arch === 0 && comp === 6));
      counts.belowBandLogAmp += Number(faint);
      counts.sentinel += Number(sentinel);
      counts.belowBandWithOpacity += Number(faint && extinction);
      counts.geometricClassEligible += Number(eligible);
      counts.eligibleBelowBandLogAmp += Number(eligible && faint);
      counts.eligibleSentinel += Number(eligible && sentinel);
      counts.eligibleBelowBandWithOpacity += Number(eligible && faint && extinction);
      faintByRoot[i] = faint;
    }
    const poses = [];
    for (const zoom of [1, 8, 48]) {
      const hierarchy = new api.FourArySplatHierarchy({
        maxLevel: 2, childPoolCapacity: 4096, rSplitPx: 26, rFadePx: 16, etaSpread: .3,
      });
      hierarchy.setBaseScene(splats, count, seed, undefined);
      const pose = {...api.defaultCamera(960, 540), ...preset.camera, zoom, panGal: [0,0,0]};
      const weights = new Float32Array(count + 4096);
      const {tasks} = hierarchy.update(pose, weights, false);
      const roots = tasks.filter(task => task.parentGlobalIndex < count);
      poses.push({
        zoom, totalTasks: tasks.length, rootTasks: roots.length,
        belowBandRootTasks: roots.filter(task => faintByRoot[task.parentGlobalIndex]).length,
      });
    }
    report.push({preset: id, seed, packedSha256: createHash('sha256').update(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength)).digest('hex'), counts, poses});
  }
}
console.log(JSON.stringify(report, null, 2));
