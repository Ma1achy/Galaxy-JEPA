import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {createRequire} from 'node:module';

const web = path.resolve(process.argv[2]);
const esbuild = createRequire(path.join(web, 'package.json'))('esbuild');
const originalProbe = fs.readFileSync(path.resolve(web,'../docs/research/experiments/EXP-0034/segment-probe.ts'), 'utf8');
const spectrumFunctions = originalProbe.slice(originalProbe.indexOf('const hash = '), originalProbe.indexOf('const wrap = '));
const source = `
import {createHash} from 'node:crypto';
import {generateProceduralSplats} from './src/photometric/procedural.ts';
import {findScenario} from './src/photometric/presets.ts';
import {evalSpiralKinematics,spiralArmAngleAtR} from './src/photometric/subsystems/galaxy-field.ts';
import {RADIATIVE_SPLAT_3D_FLOATS as stride} from './src/photometric/types.ts';
import sedTable from './src/photometric/default_sed_v2.json';
${spectrumFunctions}
export function measure(preset, seed) {
  const model = generateProceduralSplats({...findScenario(preset).params,seed});
  const ctx = model.structureCtx;
  const hubs = ctx.sfComplexes.map(h => {
    const shock=spiralArmAngleAtR(ctx,h.armIdx,h.rShock,evalSpiralKinematics(ctx,h.rShock).dustPhaseRad);
    return {...h,shock};
  });
  return {hubs,bubbles:ctx.superbubbles,packed:stats(model.splats),
          absorbed:model.absorbedBol1e6Lsun,emitted:model.emittedIr1e6Lsun,resolvedBudget:model.resolvedStarLum1e6LsunR};
}
`;
async function compile(variant) {
  const result = await esbuild.build({
    stdin: {contents:source,resolveDir:web,loader:'ts'},bundle:true,write:false,format:'esm',platform:'node',
    plugins:[{name:'isolate-candidate',setup(build){
      build.onLoad({filter:/\/galaxy-field\.ts$/}, args=>({
        contents: fs.readFileSync(new URL(variant+'.ts',import.meta.url),'utf8'),
        resolveDir:path.dirname(args.path),loader:'ts',
      }));
    }}],
  });
  return import('data:text/javascript;base64,'+Buffer.from(result.outputFiles[0].contents).toString('base64'));
}
const cases=[['spiral',628],['spiral',7],['spiral',941]];
const versions=Object.fromEntries(await Promise.all(['legacy','shuffle00','shuffle35','shuffle70'].map(async name=>[name,await compile(name)])));
const reports={};
const wrap=v=>Math.atan2(Math.sin(v),Math.cos(v));
const median=xs=>xs.sort((a,b)=>a-b)[Math.floor(xs.length/2)];
for(const [preset,seed] of cases) {
  const legacy=versions.legacy.measure(preset,seed);
  reports[seed]={};
  for(const [name,module] of Object.entries(versions)) {
    const candidate=module.measure(preset,seed);
    const shifts=candidate.hubs.map((h,i)=>wrap(h.phiShock-legacy.hubs[i].phiShock));
    const siblingPhaseDrift= Math.max(0,...shifts.map((d,i)=>Math.abs(wrap(d-shifts[9*Math.floor(i/9)]))));
    const invariant = candidate.hubs.length===legacy.hubs.length && candidate.hubs.every((h,i)=> {
      const old=legacy.hubs[i];
      return ['rShock','radius','massWeight','armIdx','gmaScale','isSpurOrBranch','shock'].every(k=>old[k]===h[k])
        && (!h.isSpurOrBranch || shifts[i]===0);
    });
    if (!invariant || siblingPhaseDrift>1.e-13) throw Error('Unexpected hub identity or geometry change');
    if (name==='shuffle00' && JSON.stringify(legacy)!==JSON.stringify(candidate)) throw Error('Zero intervention differs');
    const common = candidate.hubs.filter(h=>!h.isSpurOrBranch && h.rShock>=.74 && h.rShock<=2.4);
    reports[seed][name]={
      medianAbsAngularDistance: median(common.map(h=>Math.abs(wrap(h.phiShock-h.shock)))),
      maximumCommonPhaseShift: Math.max(...shifts.map(Math.abs)),
      siblingPhaseDrift,
      macroIdentical:legacy.packed.hash===candidate.packed.hash,
      identityIdentical:legacy.packed.identity===candidate.packed.identity,
      orderedSeedIdentical:legacy.packed.seed===candidate.packed.seed,
      activeCounts:candidate.packed.counts,
      intrinsicBandRelativeChange:Object.fromEntries(Object.entries(legacy.packed.flux).map(([band,flux])=>[band,candidate.packed.flux[band]/flux-1])),
      intrinsicAbsorbedRelativeChange:candidate.absorbed/legacy.absorbed-1,
      resolvedBudgetRelativeChange:candidate.resolvedBudget/legacy.resolvedBudget-1,
    };
  }
}
console.log(JSON.stringify(reports,null,2));
