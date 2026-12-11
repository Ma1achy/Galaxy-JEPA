import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const [repo, archive] = process.argv.slice(2);
const web = resolve(archive, 'web');
const requireArchive = createRequire(resolve(web, 'package.json'));
const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
const pinned = Object.fromEntries(readFileSync(resolve(repo, 'docs/research/experiments/EXP-0067/control-source.sha256'), 'utf8').trim().split('\n').map(line => line.trim().split(/\s+/).reverse()));
for (const [file, digest] of Object.entries(pinned)) {
  if (sha256(readFileSync(resolve(archive, file))) !== digest) throw Error('Archive mismatch: ' + file);
}
const bundle = await requireArchive('esbuild').build({stdin:{contents:`
  export { findScenario } from './src/photometric/presets.ts';
  export { generateProceduralSplats } from './src/photometric/procedural.ts';
  export { randF32 } from './src/rosse-core/rng.ts';
  export { STREAM_PHOTO_KNOTS } from './src/rosse-core/streams.ts';`,resolveDir:web},bundle:true,write:false,format:'esm',platform:'node'});
const m = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const audit = JSON.parse(readFileSync(resolve(repo, 'docs/research/experiments/EXP-0072/results.json'), 'utf8'));
const report = {};
for (const c of audit.cases.filter(c => c.variant === 'baseline')) {
  const p = { ...m.findScenario('spiral').params, seed:c.seed, nFgStars:0 };
  const model = m.generateProceduralSplats(p);
  const { structureCtx:ctx } = model;
  const actual = sha256(Buffer.from(model.splats.buffer, model.splats.byteOffset, model.count * 16 * 4));
  if (actual !== c.macro.sha256) throw Error('Baseline packed mismatch: ' + c.seed);
  // This narrow replay does not classify other galaxy prescriptions.
  if (p.bar > .45 || (p.collisionalRing ?? 0) || (p.ramPressure ?? 0) || (p.polarRing ?? 0) || (p.mergerSep ?? 0) || ctx.wEllip || ctx.armsEff <= 0 || (p.irregularMode ?? 0) >= .35 || (p.clumpVdi ?? 0)) throw Error('Spiral-only branch classifier');
  const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0), 1), .72);
  const roles = {};
  const words = new Uint32Array(model.splats.buffer, model.splats.byteOffset, model.count*16);
  for(let i=0; i<model.count; i++) {
    const at = 16*i;
    const seedId = words[at+15];
    if (seedId < 80000 || seedId >= 82000 || ((words[at+3]>>20)&7) !== 3) continue;
    const id = seedId - 40000;
    const u0 = m.randF32(c.seed,m.STREAM_PHOTO_KNOTS,id,0);
    const u2 = m.randF32(c.seed,m.STREAM_PHOTO_KNOTS,id,2);
    const uSz = m.randF32(c.seed,m.STREAM_PHOTO_KNOTS,id,12);
    const role = ctx.wFlocc > .15 && u0 < .72 * ctx.wFlocc && ctx.flocWavelets.length > 0
      ? 'floc_wavelet' : u0 < .78 * aBlend && ctx.sfComplexes.length > 0 ? 'complex_hub' : 'ordinary_spiral';
    const baseSize = role === 'floc_wavelet' ? .0065+.013*u2**2.35
      : role === 'complex_hub' ? .0062+.0135*uSz**2.35 : .0065+.014*u0**2.35;
    if (Math.abs(model.splats[at+4]-baseSize)>2e-9) throw Error('Emitted size disagrees with role: '+seedId);
    roles[seedId] = role;
  }
  if (Object.keys(roles).length!==c.macro.groups.macroYoungCluster.count) throw Error('Incomplete role coverage');
  const anchorLum = ctx.anchors.filter(a=>a.kind === 1).reduce((s,a)=>s+a.lum1e6Lsun,0);
  report[c.seed] = {sha256:actual, anchorLum, roles};
}
console.log(JSON.stringify(report));
