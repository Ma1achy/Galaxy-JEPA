import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';

const web = path.resolve(process.argv[2]);
const require = createRequire(path.join(web, 'package.json'));
const exp3 = readFileSync(path.resolve(web,'../docs/research/experiments/EXP-0034/segment-probe.ts'), 'utf8');
const spectrumFunctions = exp3.slice(exp3.indexOf('const hash = '), exp3.indexOf('const wrap = '));
const source = `
import {createHash} from 'node:crypto';
import {findScenario} from './src/photometric/presets.ts';
import {generateProceduralSplats} from './src/photometric/procedural.ts';
import {CameraStarfieldRefiner} from './src/photometric/subsystems/camera-starfield.ts';
import {RADIATIVE_SPLAT_3D_FLOATS as stride} from './src/photometric/types.ts';
import sedTable from './src/photometric/default_sed_v2.json';
${spectrumFunctions}
export function generate(preset,seed,overrides = {}) {
  const params = {...findScenario(preset).params,seed,...overrides};
  const model=generateProceduralSplats(params);
  const base = new CameraStarfieldRefiner().setModel('test',model.structureCtx,model.resolvedStarLum1e6LsunR);
  return {base:base.baseStars,stats:stats(base.baseStars),macroHash:hash(model.splats),
          rawLum: model.resolvedStarLum1e6LsunR};
}
export {stride};
`;
async function compile(label) {
  const array = await require('esbuild').build({
    stdin:{contents:source,resolveDir:web,loader:'ts'},bundle:true,write:false,format:'esm',platform:'node',
    plugins:[{name:'camera-starfield-arm-scope',setup(build) {
      build.onLoad({filter:/\/camera-starfield\.ts$/},({path: file})=>({
        contents:readFileSync(new URL(label+'.ts',import.meta.url),'utf8'),resolveDir:path.dirname(file),loader:'ts'
      }));
    }}]
  });
  return import('data:text/javascript;base64,'+Buffer.from(array.outputFiles[0].contents).toString('base64'));
}
function logAmpToLum(logAmp) {
  return logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
}
function compare(a,b,stride) {
  assert.equal(a.stats.seed,b.stats.seed);
  assert.equal(a.macroHash,b.macroHash);
  assert.equal(a.rawLum,b.rawLum);
  const radii = [3.55,4.4];
  const metrics = new Map(radii.map(r=>[r,{oldN:0,newN:0,oldLum:0,newLum:0,oldAdjacent:[0,0],newAdjacent:[0,0]}]));
  let moved = 0;
  let maxMove = 0;
  let differingOutsideClampedRadii = 0;
  const all = [0,0];
  const count = a.base.length/stride;
  for (let i=0; i<count; i++) {
    const j = i*stride;
    const r0=Math.hypot(a.base[j],a.base[j+1]), r1=Math.hypot(b.base[j],b.base[j+1]);
    const lum0=logAmpToLum(a.base[j+12]), lum1=logAmpToLum(b.base[j+12]);
    const shift=Math.hypot(a.base[j]-b.base[j],a.base[j+1]-b.base[j+1],a.base[j+2]-b.base[j+2]);
    moved+=shift>1e-7;
    if (shift>1e-7 && !radii.some(r=>Math.abs(r0-r)<1e-6)) differingOutsideClampedRadii++;
    maxMove=Math.max(maxMove,shift);
    all[0]+=lum0;
    all[1]+=lum1;
    for(const [r,c] of metrics) {
      if (Math.abs(r0-r)<1e-6) {c.oldN++;c.oldLum+=lum0;}
      if (Math.abs(r1-r)<1e-6) {c.newN++;c.newLum+=lum1;}
      for (let k = 0; k < 2; k++) {
        const low = r - .05*(2-k), high = low+.05;
        c.oldAdjacent[k] += r0>=low && r0<high-1e-6;
        c.newAdjacent[k] += r1>=low && r1<high-1e-6;
      }
    }
  }
  assert.equal(differingOutsideClampedRadii,0);
  return {count,moved,maxMove,matchOrder:a.stats.seed===b.stats.seed,packedFlagsEqual:a.stats.identity===b.stats.identity,
    resolvedPackedLuminosity:all,cutoffs:Object.fromEntries(metrics),
    bandRelativeChange:Object.fromEntries(Object.entries(a.stats.flux).map(([band,f])=>[band,b.stats.flux[band]/f-1]))
  };
}
const [control,candidate]=await Promise.all(['control','candidate'].map(compile));
const cases=[['spiral',628],['spiral',7],['spiral',941],['spiral',69366]];
const rows=cases.map(([preset,seed])=>({preset,seed,...compare(control.generate(preset,seed),candidate.generate(preset,seed),control.stride)}));
console.log(JSON.stringify({sourceSHA:createHash('sha256').update(readFileSync(new URL('control.ts',import.meta.url))).digest('hex'),cases:rows},null,2));
