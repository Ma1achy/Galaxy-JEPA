/** Geometry-only transport of archived H II centres with frozen payload. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import path from 'node:path';

const [webArg, manifest, prior] = process.argv.slice(2);
const web = path.resolve(webArg);
const sha = value => createHash('sha256').update(value).digest('hex');
const files = readFileSync(manifest, 'utf8');
for (const line of files.trim().split('\n')) {
  const [digest, relative] = line.trim().split(/\s+/);
  assert.equal(sha(readFileSync(path.join(web, '..', relative))), digest, relative);
}
const previous = JSON.parse(readFileSync(prior, 'utf8'));

function insert(code, marker, addition) {
  assert.equal(code.split(marker).length, 2, marker);
  return code.replace(marker, addition + '\n' + marker);
}

const esbuild = createRequire(path.join(web, 'package.json'))('esbuild');
const bundle = await esbuild.build({
  bundle: true, write: false, platform: 'node', format: 'esm',
  stdin: {resolveDir: web, contents: [
    "export { generateProceduralSplats } from './src/photometric/procedural.ts';",
    "export { findScenario } from './src/photometric/presets.ts';",
    "export { evalSpiralKinematics, spiralArmAngleAtR, evalDiscWarpZ } from './src/photometric/subsystems/galaxy-field.ts';",
    "export { RADIATIVE_SPLAT_3D_FLOATS, SplatComponent, SplatArchetype } from './src/photometric/types.ts';",
  ].join('\n')},
  plugins: [{name: 'recover-hii-ownership', setup(build) {
    build.onLoad({filter: /(galaxy-field|hii-nebulae)\.ts$/}, ({path: file}) => {
      let code = readFileSync(file, 'utf8');
      if (file.endsWith('galaxy-field.ts')) {
        code = insert(code, '      const kinG = evalSpiralKinematics(ctxObj, r1);',
          '      globalThis.__exp126.parents.push({gma:g, arm:armIdx, mode:hubMode});');
      } else {
        code = insert(code, '    const id = 10000 + i;', '    let tracedHub = null;');
        code = insert(code, '          const kin = evalSpiralKinematics(ctx, hub.rShock);',
          '          tracedHub = ctx.sfComplexes.indexOf(hub);');
        code = insert(code, '      const o = i * HII_STRIDE;',
          '      globalThis.__exp126.trace[i] = {tracedHub, age, logZ, r:Math.hypot(x,y), phi:Math.atan2(y,x), z};');
        code = insert(code, '    if (lum <= 1e-9) continue;',
          '    globalThis.__exp126.trace[i].lum = lum;');
      }
      return {contents: code, loader: 'ts'};
    });
  }}],
});
const api = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const scale = 3700;
const wrap = phi => Math.atan2(Math.sin(phi), Math.cos(phi));
const distance = (r0, phi0, r1, phi1) => scale * Math.hypot(
  r0 * Math.cos(phi0) - r1 * Math.cos(phi1), r0 * Math.sin(phi0) - r1 * Math.sin(phi1));
const softplus = value => value > 20 ? value : Math.log1p(Math.exp(value));
const max = values => Math.max(0, ...values);
const quantiles = values => {
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted.length ? [0.5, 0.9, 1].map(q => sorted[Math.round(q * (sorted.length - 1))]) : null;
};

function groupCounts(rows, field) {
  const counts = {};
  for (const row of rows) counts[row[field]] = (counts[row[field]] ?? 0) + 1;
  const largest = Object.values(counts).sort((a, b) => b - a).slice(0, 2);
  return {count: rows.length, top_two: largest.reduce((sum, n) => sum + n, 0), by_gma: counts};
}

function select(proposals, temperature, uniform) {
  const parents = new Map();
  for (const p of proposals) parents.set(p.gma, (parents.get(p.gma) ?? 0) + p.weight);
  const weights = proposals.map(p => p.weight * parents.get(p.gma) ** (temperature - 1));
  let threshold = uniform * weights.reduce((sum, weight) => sum + weight, 0);
  for (const [index, p] of proposals.entries()) {
    threshold -= weights[index];
    if (threshold <= 0) return p;
  }
  return proposals.at(-1);
}

function snapshot(seed, packed, offset, trace, sourceHub) {
  return {
    id: seed,
    r: trace.r, phi: trace.phi, z: trace.z,
    age: trace.age, metal: trace.logZ, lum: trace.lum,
    packedAmplitude: packed[offset + 12],
    payloadWords: Array.from(new Uint32Array(packed.buffer, packed.byteOffset + 4 * (offset + 2), 14)),
    sourceHub,
  };
}

function makeProposals(row, ctx, hubs, original) {
  const scaleHeight = 0.017 * scale;
  const tHiiDyn = 10 ** (row.age - 6) * 0.05;
  const emitterKin = api.evalSpiralKinematics(ctx, row.r);
  const armPhase = api.spiralArmAngleAtR(ctx, original.arm, row.r,
    emitterKin.dustPhaseRad + emitterKin.driftPerUnitTime * (0.20 + tHiiDyn));
  const linearArc = phi => scale * row.r * Math.abs(wrap(phi - armPhase));
  const originalPhase = original.phi + original.kin.driftPerUnitTime * (0.20 + tHiiDyn);
  const oldDistance = distance(row.r, row.phi, original.r, originalPhase);
  const oldWarp = api.evalDiscWarpZ(ctx, row.r, row.phi);
  const included = [];
  const rejects = {};
  for (const hub of hubs) {
    let rejected;
    if (hub.mode !== 0 || hub.arm !== original.arm) continue;
    const phase = hub.phi + hub.kin.driftPerUnitTime * (0.20 + tHiiDyn);
    const delta = wrap(phase - originalPhase);
    const phi = hub.index === original.index ? row.phi : wrap(row.phi + delta);
    const radiusDifference = scale * Math.abs(hub.r - row.r);
    const shift = distance(row.r, row.phi, row.r, phi);
    const hubDistance = distance(row.r, phi, hub.r, phase);
    const warpChange = scale * Math.abs(api.evalDiscWarpZ(ctx, row.r, phi) - oldWarp);
    const shockChange = Math.abs(hub.kin.shockGate - original.kin.shockGate);
    const armArc = linearArc(phi);
    const checks = [
      ['radial', radiusDifference <= Math.min(120, Math.max(60, scale * Math.abs(original.r - row.r) + 35))],
      ['hub', hubDistance <= Math.max(75, oldDistance + 35)],
      ['displacement', shift <= 120],
      ['warp', warpChange <= Math.min(5, scaleHeight)],
      ['shock', shockChange <= 0.10],
      ['arm', armArc <= Math.max(linearArc(row.phi), Math.min(110, linearArc(row.phi) + 30))],
    ];
    if (hub.index !== original.index) rejected = checks.find(([, pass]) => !pass);
    if (rejected) {
      rejects[rejected[0]] = (rejects[rejected[0]] ?? 0) + 1;
      continue;
    }
    included.push({gma: hub.gma, hub: hub.index, phi, weight: hub.massWeight,
      shift, armArc, warpChange, shockChange, radiusDifference, hubDistance});
  }
  assert(included.some(p => p.hub === original.index));
  return {included, rejects};
}

function quantify(rows, kind) {
  const base = rows.filter(row => row.originalGma !== null && row.r * scale >= 3800 && row.r * scale < 5000);
  const active = base.filter(row => row.eligible);
  const moved = active.filter(row => row.variants[kind].hub !== row.sourceHub);
  const original = groupCounts(base, 'originalGma');
  const leading = Object.keys(original.by_gma).sort((a, b) => original.by_gma[b] - original.by_gma[a]).slice(0, 2).map(Number);
  const candidate = groupCounts(base.map(row => ({gma: row.variants[kind].gma})), 'gma');
  return {
    original, candidate, selected_main_arm: active.length,
    original_leading_pair: leading,
    leading_pair_count_lower_bound_under_support: base.filter(row => row.reachableGmas.every(gma => leading.includes(gma))).length,
    baseline_leading_pair_centres_with_allowed_outside_destination: base.filter(row => leading.includes(row.originalGma)
      && row.reachableGmas.some(gma => !leading.includes(gma))).length,
    emitters_with_an_alternative_gma: active.filter(row => row.eligibleGmas > 1).length,
    new_hub: moved.length, new_gma: moved.filter(row => row.variants[kind].gma !== row.originalGma).length,
    projected_in_plane_move_pc_p50_p90_max: quantiles(moved.map(row => row.variants[kind].shift)),
    local_warp_change_pc_max: max(moved.map(row => row.variants[kind].warpChange)),
    changed_shock_gate_max: max(moved.map(row => row.variants[kind].shockChange)),
    arm_arc_before_pc_p50_p90_max: quantiles(active.map(row => row.variants.base.armArc)),
    arm_arc_after_pc_p50_p90_max: quantiles(active.map(row => row.variants[kind].armArc)),
  };
}

const results = {source_manifest: sha(files), prior_report: sha(readFileSync(prior)), seeds: {}};
for (const seed of [7, 628, 941]) {
  globalThis.__exp126 = {trace: [], parents: []};
  const params = {...api.findScenario('spiral').params, seed, nFgStars: 0};
  const {structureCtx: ctx, splats} = api.generateProceduralSplats(params);
  const packedSha = sha(Buffer.from(splats.buffer, splats.byteOffset, splats.byteLength));
  assert.equal(packedSha, previous.cases[seed].trace.sha256);
  assert.equal(ctx.sfComplexes.length, 9 * globalThis.__exp126.parents.length);
  const hubs = ctx.sfComplexes.map((hub, index) => ({
    index, ...globalThis.__exp126.parents[Math.floor(index / 9)], r: hub.rShock, phi: hub.phiShock,
    massWeight: hub.massWeight, kin: api.evalSpiralKinematics(ctx, hub.rShock),
  }));
  const words = new Uint32Array(splats.buffer, splats.byteOffset, splats.length);
  const rows = [];
  const rejects = {};
  for (let i = 0; i < splats.length; i += api.RADIATIVE_SPLAT_3D_FLOATS) {
    if ((words[i + 3] >>> 8 & 15) !== api.SplatComponent.CLUMP ||
      (words[i + 3] >>> 20 & 7) !== api.SplatArchetype.HII_NEBULA) continue;
    const uid = words[i + 15];
    const trace = globalThis.__exp126.trace[uid - 50000];
    const row = snapshot(uid, splats, i, trace, trace.tracedHub);
    const original = trace.tracedHub === null ? null : hubs[trace.tracedHub];
    const eligible = original?.mode === 0 && row.r * scale >= 3800 && row.r * scale < 5000;
    const fallback = {hub: trace.tracedHub, gma: original?.gma ?? null, phi: row.phi, shift: 0};
    const variants = {base: fallback, mass: fallback, tempered: fallback};
    let eligibleGmas = 0;
    let reachableGmas = [original?.gma ?? null];
    if (eligible) {
      const found = makeProposals(row, ctx, hubs, original);
      for (const [key, count] of Object.entries(found.rejects)) rejects[key] = (rejects[key] ?? 0) + count;
      reachableGmas = [...new Set(found.included.map(proposal => proposal.gma))];
      eligibleGmas = reachableGmas.length;
      variants.base = found.included.find(p => p.hub === original.index);
      if (eligibleGmas > 1) {
        const uniform = parseInt(sha(`EXP-0126/${seed}/${uid}`).slice(0, 8), 16) / 2 ** 32;
        variants.mass = select(found.included, 1, uniform);
        variants.tempered = select(found.included, 0.5, uniform);
      } else {
        variants.mass = variants.base;
        variants.tempered = variants.base;
      }
    }
    rows.push({...row, originalGma: original?.gma ?? null, eligible, eligibleGmas, reachableGmas, variants});
  }
  assert.equal(rows.length, 704);
  assert.equal(new Set(rows.map(row => row.id)).size, 704);
  const variants = {};
  for (const kind of ['base', 'mass', 'tempered']) {
    const features = rows.map(({r, z, id, age, metal, lum, payloadWords, variants: placements}) =>
      ({r, phi: placements[kind].phi, z, id, age, metal, lum, payloadWords}));
    const fixed = values => values.map(({phi, ...unchanged}) => unchanged);
    assert.deepEqual(fixed(features), fixed(rows.map(({r, phi, z, id, age, metal, lum, payloadWords}) =>
      ({r, phi, z, id, age, metal, lum, payloadWords}))));
    const recomputeErrors = features.map(({r, phi}) => Math.abs(Math.hypot(r * Math.cos(phi), r * Math.sin(phi)) - r));
    variants[kind] = {...quantify(rows, kind), r_float64_reprojection_roundoff_pc_max: scale * max(recomputeErrors),
      fixed_attributes_sha256: sha(JSON.stringify(fixed(features)))};
  }
  const transferred = rows.filter(row => row.variants.mass.hub !== row.sourceHub || row.variants.tempered.hub !== row.sourceHub)
    .map(({id, sourceHub, originalGma, reachableGmas, variants}) => ({id, sourceHub, originalGma, reachableGmas,
      massHub: variants.mass.hub, massGma: variants.mass.gma,
      temperedHub: variants.tempered.hub, temperedGma: variants.tempered.gma}));
  results.seeds[seed] = {packed_sha256: packedSha, n_macro: rows.length,
    sum_intrinsic_writer_lum_1e6_solar_r: rows.reduce((sum, r) => sum + r.lum, 0),
    sum_decoded_packed_lum_1e6_solar_r: rows.reduce((sum, r) => sum + softplus(r.packedAmplitude), 0),
    rejects, variants, transferred,
    raw_transfer_witness_sha256: sha(JSON.stringify(rows.map(({id, sourceHub, originalGma, variants}) => ({id, sourceHub, originalGma, variants})))),
  };
}
console.log(JSON.stringify(results, null, 2));
