import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const [webArg, dependencyWebArg] = process.argv.slice(2);
const web = resolve(webArg);
const dependencies = resolve(dependencyWebArg);
const fromWeb = createRequire(resolve(dependencies, 'package.json'));
const bundle = await fromWeb('esbuild').build({
  stdin: {
    contents: `
      export { generateProceduralSplats } from './src/photometric/procedural.ts';
      export { SplatComponent, SplatArchetype } from './src/photometric/types.ts';
      export { findScenario } from './src/photometric/presets.ts';
      export { buildGalaxyStructureContext, evalSpiralResponse, spiralArmAngleAtR, barTipRadius } from './src/photometric/subsystems/galaxy-field.ts';`,
    resolveDir: web,
  },
  bundle: true,
  write: false,
  format: 'esm',
  platform: 'node',
});
const model = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const { buildGalaxyStructureContext, evalSpiralResponse, spiralArmAngleAtR, barTipRadius } = model;

const scenarios = [];
for (const preset of ['spiral', 'barred']) {
  for (const seed of [7, 628, 941]) {
    const params = {...model.findScenario(preset).params, seed, nFgStars: 0};
    const scene = model.generateProceduralSplats(params);
    const ctx = scene.structureCtx;
    const tip = barTipRadius(ctx);
    const rFloor = ctx.wBar > 0.99 ? tip : 0.08 + ctx.wBar * (tip - 0.08);
    const words = new Uint32Array(scene.splats.buffer, scene.splats.byteOffset, scene.splats.length);
    const bins = {
      allDiffuse: {count: 0, totalRCarrier: 0},
      activeClamped: {count: 0, totalRCarrier: 0},
      anisotropicClamped: {count: 0, totalRCarrier: 0},
      anisotropicOutside: {count: 0, totalRCarrier: 0},
    };
    for (let o = 0; o < scene.count * 16; o += 16) {
      const component = (words[o + 3] >>> 8) & 15;
      const arch = (words[o + 3] >>> 20) & 7;
      if (component !== model.SplatComponent.DISC || arch !== model.SplatArchetype.DIFFUSE_STELLAR) continue;
      const [x,y] = scene.splats.subarray(o, o + 2);
      const r = Math.hypot(x, y);
      const phi = Math.atan2(y, x);
      const ridge = evalSpiralResponse(ctx, r, phi).ridge;
      const [sx,sy] = scene.splats.subarray(o + 4, o + 6);
      const logAmp = scene.splats[o + 12];
      const rCarrier = logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
      const clamped = ctx.wBar > 1e-4 && r < rFloor;
      const anisotropic = ridge >= 0.20 && Math.max(sx / sy, sy / sx) >= 1.20;
      const buckets = ['allDiffuse'];
      if (clamped && ridge > 0) buckets.push('activeClamped');
      if (anisotropic) buckets.push(clamped ? 'anisotropicClamped' : 'anisotropicOutside');
      for (const key of buckets) {
        bins[key].count++;
        bins[key].totalRCarrier += rCarrier;
      }
    }
    scenarios.push({preset,seed,tip,rFloor,barWeight:ctx.wBar,bins});
  }
}
console.log(JSON.stringify(scenarios, null, 2));
