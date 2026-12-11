import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {readFileSync} from 'node:fs';

const [archiveArg, depsArg] = process.argv.slice(2);
const web = resolve(archiveArg, 'stock/web');
const fromWeb = createRequire(resolve(depsArg, 'package.json'));
const bundle = await fromWeb('esbuild').build({
  stdin: {resolveDir: web, contents: `
    export {findScenario} from './src/photometric/presets.ts';
    export {generateProceduralSplats} from './src/photometric/procedural.ts';
    export {buildGalaxyStructureContext, evalSpiralResponse, barTipRadius} from './src/photometric/subsystems/galaxy-field.ts';`},
  bundle: true, write: false, format: 'esm', platform: 'node',
});
const api = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const diagnostic = JSON.parse(readFileSync(resolve(archiveArg,'stock.json')));
const error = (a,b)=>Math.abs(Math.atan2(Math.sin(2*(a-b)),Math.cos(2*(a-b))))*90/Math.PI;
const q = (a,p)=>a.slice().sort((x,y)=>x-y)[Math.round((a.length-1)*p)];
const out = [];
for (const row of diagnostic.measured) {
  const params = {...api.findScenario(row.preset).params, seed: row.seed};
  const ctx = api.buildGalaxyStructureContext(params);
  const stockModel = api.generateProceduralSplats(params);
  const words = new Uint32Array(stockModel.splats.buffer, stockModel.splats.byteOffset, stockModel.splats.length);
  const tip = api.barTipRadius(ctx);
  const nativeRadii = row.rows.filter(r=>r.region==='within_tip');
  let ambiguous = 0;
  for (const r of row.rows) {
    // A branch can only win once its fork radius is within range.
    if (r.region==='within_tip' && ctx.armBranches.some(b=>r.r>b.rFork)) ambiguous++;
  }
  const rInner = .16+ctx.wBar*(Math.max(params.barLen,.25)*.9-.16);
  const rFull = .38+ctx.wBar*(tip+.14-.38);
  const relevant = [];
  let nThin = 0;
  for (let i=0;i<stockModel.count;i++) {
    const o=i*16, f=stockModel.splats, id=words[o+15];
    if (id<400000 || id>=500000 || ((words[o+3]>>>8)&15)!==4 || (id-400000)%5===0) continue;
    nThin++;
    const r=Math.hypot(f[o],f[o+1]), phi=Math.atan2(f[o+1],f[o]);
    if (r<rInner || r>=tip) continue;
    const sp=api.evalSpiralResponse(ctx,r,phi,0);
    if (sp.ridge<=0) continue;
    const actual=2*Math.atan2(f[o+10],f[o+11]);
    assert(error(actual,sp.tangentAngle)<0.00012);
    relevant.push({id,r,sxOverSy:f[o+4]/f[o+5],ridge:sp.ridge,errorToRadialDeg:error(actual,phi)});
  }
  const gate01=(tip-rInner)/(rFull-rInner);
  out.push({preset:row.preset, seed:row.seed, nThin, tip, rInner, rFull,
    tipGate:gate01*gate01*(3-2*gate01), branches:ctx.armBranches.length,
    firstFork:Math.min(...ctx.armBranches.map(b=>b.rFork)), sampledWithinTipRows:nativeRadii.length,
    possibleWithinTipBranchRows:ambiguous, packedActiveWithinTipRows:relevant.length,
    packedRidgeAbove005:relevant.filter(x=>x.ridge>=.05).length,
    packedRidgeAbove015:relevant.filter(x=>x.ridge>=.15).length,
    anisotropy:[.1,.5,.9].map(p=>q(relevant.map(x=>x.sxOverSy),p)),
    angleToLocalRadialDeg:[.1,.5,.9].map(p=>q(relevant.map(x=>x.errorToRadialDeg),p)),
    relevant});
}
console.log(JSON.stringify(out,null,2));
