import path from 'node:path';
import { createRequire } from 'node:module';
const web = path.resolve(process.argv[2] ?? 'web');
const require = createRequire(path.join(web, 'package.json'));
const { build } = require('esbuild');
const bundle = await build({
  stdin: {
    contents: `
      export { findScenario } from './src/photometric/presets.ts';
      export { buildGalaxyStructureContext, spiralArmAngleAtR } from './src/photometric/subsystems/galaxy-field.ts';
    `,
    resolveDir: web,
  },
  format: 'esm',
  platform: 'node',
  bundle: true,
  write: false,
});
const model = await import('data:text/javascript;base64,' +
  Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const { findScenario, buildGalaxyStructureContext, spiralArmAngleAtR } = model;
const { params } = findScenario('spiral');
const radii = Array.from({ length: 201 }, (_, i) => 0.74 * (2.40 / 0.74) ** (i / 200));
const step = 1e-4;
const result = [628, 7, 941].map(seed => {
  const scene = buildGalaxyStructureContext({ ...params, seed });
  const arms = scene.arms.map((_, arm) => {
    const phi = radius => spiralArmAngleAtR(scene, arm, radius);
    const pitches = radii.map(radius => {
      const slope = (phi(radius * Math.exp(step)) - phi(radius * Math.exp(-step))) / (2 * step);
      return Math.atan2(1, Math.abs(slope)) * 180 / Math.PI;
    });
    const low = Math.min(...pitches);
    const high = Math.max(...pitches);
    return {
      arm,
      min_deg: low,
      max_deg: high,
      median_deg: [...pitches].sort((a, b) => a - b)[100],
      winding_rad: phi(radii.at(-1)) - phi(radii[0]),
    };
  });
  return { seed, spurs: scene.spurs.length, branches: scene.armBranches.length, arms };
});
console.log(JSON.stringify({
  preset: 'spiral', radial_range_hR: [0.74, 2.40], log_grid_points: 201,
  log_radius_derivative_half_step: step, cases: result,
}, null, 2));
