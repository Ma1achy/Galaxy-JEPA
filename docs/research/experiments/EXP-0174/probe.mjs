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

function derivative(ctx, arm, r, phase, step) {
  return (spiralArmAngleAtR(ctx, arm, r * Math.exp(step), phase)
        - spiralArmAngleAtR(ctx, arm, r * Math.exp(-step), phase)) / (2 * step);
}

function lineAngleError(a, b) {
  const delta = a - b;
  return Math.abs(0.5 * Math.atan2(Math.sin(2 * delta), Math.cos(2 * delta)));
}

function collect(ctx) {
  const rows = [];
  let filtered = 0;
  let unresolved = 0;
  let differsWithoutBranches = 0;
  const withoutBranches = {...ctx, armBranches: []};
  const tip = barTipRadius(ctx);
  for (let i = 10; i <= 146; i++) {
    const r = i / 40;
    for (let arm = 0; arm < ctx.armsEff; arm++) {
      for (const phase of [0, 0.1]) {
        const phi = spiralArmAngleAtR(ctx, arm, r, phase);
        const result = evalSpiralResponse(ctx, r, phi, phase);
        if (ctx.wFlocc > 0.6 || result.ridge <= 0 || result.nearestArm !== arm) {
          filtered++;
          continue;
        }
        const mainOnly = evalSpiralResponse(withoutBranches, r, phi, phase);
        if (mainOnly.ridge !== result.ridge || mainOnly.nearestArm !== result.nearestArm) {
          differsWithoutBranches++;
        }
        const a = derivative(ctx, arm, r, phase, 1e-5);
        const b = derivative(ctx, arm, r, phase, 5e-6);
        if (Math.abs(a - b) > 1e-4) {
          unresolved++;
          continue;
        }
        const region = ctx.wBar < 1e-4 ? 'unbarred' :
          r < tip ? 'within_tip' : r < tip * Math.exp(0.5) ? 'variable_pitch' : 'outer_barred';
        rows.push({r, arm, phase, region, errorDeg: lineAngleError(phi + Math.atan(b), result.tangentAngle) * 180 / Math.PI});
      }
    }
  }
  return {tip, barWeight: ctx.wBar, flocculentWeight: ctx.wFlocc, filtered, unresolved, differsWithoutBranches, rows};
}

const control = buildGalaxyStructureContext({...model.findScenario('spiral').params, seed: 7, bar: 0});
for (const arm of control.arms) arm.wiggleAmp = 0;
assert.equal(control.wBar, 0);
const nullControl = collect(control);
assert(nullControl.rows.length > 0);
assert(Math.max(...nullControl.rows.map(row => row.errorDeg)) < 1e-6);

const measured = [];
for (const preset of ['spiral', 'barred']) {
  for (const seed of [7, 628, 941]) {
    const ctx = buildGalaxyStructureContext({...model.findScenario(preset).params, seed});
    measured.push({preset, seed, ...collect(ctx)});
  }
}
console.log(JSON.stringify({nullControl, measured}, null, 2));
