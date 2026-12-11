/** Replay a bounded main-arm tier-2 support stretch in memory. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import path from 'node:path';

const [webArg, manifestPath, baselinePath] = process.argv.slice(2);
const web = path.resolve(webArg);
const manifest = readFileSync(manifestPath, 'utf8');
const baseline = JSON.parse(readFileSync(baselinePath));
const sha = value => createHash('sha256').update(value).digest('hex');
for (const line of manifest.trim().split('\n')) {
  const [hash, relative] = line.trim().split(/\s+/);
  assert.equal(sha(readFileSync(path.join(web, '..', relative))), hash, relative);
}
function replace(code, marker, replacement) {
  assert.equal(code.split(marker).length, 2, marker);
  return code.replace(marker, replacement);
}
function before(code, marker, witness) {
  return replace(code, marker, witness + '\n' + marker);
}
const esbuild = createRequire(path.join(web, 'package.json'))('esbuild');
const bundle = await esbuild.build({bundle: true, write: false, platform: 'node', format: 'esm',
  stdin: {resolveDir: web, contents: [
    "export { generateProceduralSplats } from './src/photometric/procedural.ts';",
    "export { findScenario } from './src/photometric/presets.ts';",
    "export { evalSpiralKinematics, spiralArmAngleAtR } from './src/photometric/subsystems/galaxy-field.ts';",
    "export { RADIATIVE_SPLAT_3D_FLOATS, SplatComponent, SplatArchetype } from './src/photometric/types.ts';",
  ].join('\n')},
  plugins: [{name: 'arm-support-witness', setup(build) {
    build.onLoad({filter: /(galaxy-field|hii-nebulae|star-clusters)\.ts$/}, ({path: file}) => {
      let code = readFileSync(file, 'utf8');
      if (file.endsWith('galaxy-field.ts')) {
        code = before(code, '      const kinG = evalSpiralKinematics(ctxObj, r1);',
          '      globalThis.__exp128.parents[g] = {g, armIdx, hubMode, r:r1, phi:phi1, tier2:[]};');
        code = replace(code, '          r2Cyl = Math.max(0.11, r1 + sPar2 * sinPitchArm);', [
          '          const probe = globalThis.__exp128;',
          '          const middle = probe.middle[g];',
          '          const moved = middle === undefined ? sPar2 : middle + probe.factor * (sPar2 - middle);',
          '          r2Cyl = Math.max(0.11, r1 + moved * sinPitchArm);',
        ].join('\n'));
        code = before(code, '        tier2Centers.push({ x: x2, y: y2, r: r2Cyl, r2: scaleR2, tang: tang2, mass: m2 });',
          '        globalThis.__exp128.parents[g].tier2[c2] = {r:r2Cyl, phi:phi2, sPar:sPar2, sPerp:sPerp2, mass:m2};');
      } else if (file.endsWith('hii-nebulae.ts')) {
        code = before(code, '    const id = 10000 + i;', '    let tracedHub = null;');
        code = before(code, '          const kin = evalSpiralKinematics(ctx, hub.rShock);',
          '          tracedHub = ctx.sfComplexes.indexOf(hub);');
        code = before(code, '      const o = i * HII_STRIDE;',
          '      globalThis.__exp128.hii[i] = {h:tracedHub, r:Math.hypot(x,y), phi:Math.atan2(y,x), z, age, logZ};');
        code = before(code, '    if (lum <= 1e-9) continue;', '    globalThis.__exp128.hii[i].lum = lum;');
      } else {
        const marker = '      const lum = entrance * ((budgets.obLum1e6LsunR * (scratch[o + 4] ?? 1)) / denomOb);';
        code = replace(code, marker, marker + '\n      globalThis.__exp128.obLum.push(lum);');
      }
      return {contents: code, loader: 'ts'};
    });
  }}],
});
const api = await import('data:text/javascript;base64,' + Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const pc = 3700;
const normalizeAngle = angle => Math.atan2(Math.sin(angle), Math.cos(angle));
const median = values => quantile(values, 0.5);
const quantile = (values, q) => {
  const ordered = values.slice().sort((a, b) => a - b);
  if (ordered.length === 0) return null;
  const position = q * (ordered.length - 1);
  const lower = Math.floor(position);
  return ordered[lower] + (position - lower) * (ordered[Math.ceil(position)] - ordered[lower]);
};
const stats = values => [0.1, 0.5, 0.9].map(q => quantile(values, q));
const sum = values => values.reduce((acc, value) => acc + value, 0);
const xyDistance = (a,b) => pc * Math.hypot(a.r*Math.cos(a.phi)-b.r*Math.cos(b.phi),a.r*Math.sin(a.phi)-b.r*Math.sin(b.phi));

function track(ctx, arm, r, age) {
  const kin = api.evalSpiralKinematics(ctx, r);
  const drift = age === undefined ? 0 : kin.driftPerUnitTime * (0.20 + 10 ** (age - 6) * 0.05);
  return api.spiralArmAngleAtR(ctx, arm, r, kin.dustPhaseRad + drift);
}
function armOffsets(ctx, arm, row, age) {
  const epsilon = 0.0001;
  const slope = normalizeAngle(track(ctx,arm,row.r*Math.exp(epsilon),age)-track(ctx,arm,row.r*Math.exp(-epsilon),age))/(2*epsilon);
  return pc * row.r * normalizeAngle(row.phi - track(ctx, arm, row.r, age)) / Math.hypot(1, slope);
}
function alongDistance(ctx, arm, r0, r1) {
  const subdivisions = 20;
  const step = (r1-r0)/subdivisions;
  let distance = 0;
  for (let i=0; i < subdivisions; i++) {
    const sample = r0+step*i;
    distance += xyDistance({r:sample,phi:track(ctx,arm,sample)}, {r:sample+step,phi:track(ctx,arm,sample+step)});
  }
  return Math.sign(step) * distance;
}
function readScenario(seed, factor, middle) {
  globalThis.__exp128 = {factor, middle, parents: [], hii: [], obLum: []};
  const params = {...api.findScenario('spiral').params, seed, nFgStars: 0};
  const {splats, structureCtx:ctx} = api.generateProceduralSplats(params);
  const {parents,hii,obLum} = globalThis.__exp128;
  const words = new Uint32Array(splats.buffer, splats.byteOffset, splats.length);
  const active = {};
  const ampClass = new Map();
  for (let i = 0; i < splats.length; i += api.RADIATIVE_SPLAT_3D_FLOATS) {
    const key = `${words[i+3]>>>8&15}/${words[i+3]>>>20&7}`;
    const a = splats[i+12];
    ampClass.set(key, (ampClass.get(key) ?? 0) + (a > 20 ? a : Math.log1p(Math.exp(a))));
    if (key !== `${api.SplatComponent.CLUMP}/${api.SplatArchetype.HII_NEBULA}`) continue;
    const id = words[i+15];
    active[id] = hii[id-50000];
  }
  assert.equal(Object.keys(active).length,704);
  const packed = sha(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength));
  return {packed,ctx,parents,active,obLum,ampClass};
}
function alongSupport(samples) {
  const low = quantile(samples, 0.1);
  const high = quantile(samples, 0.9);
  if (low === high) return {span_pc:0, maximum_gap_pc:null, covered_fraction_150pc:null};
  const ordered = samples.slice().sort((a,b)=>a-b);
  const inside = [low, ...ordered.filter(s=>s>low && s<high), high];
  const gaps = inside.slice(1).map((value,i)=>value-inside[i]);
  let covered = 0;
  let right = low;
  for (const position of ordered) {
    const left = Math.max(low, position - 75, right);
    const end = Math.min(high, position + 75);
    if (end>left) covered += end-left;
    right = Math.max(right,end);
  }
  return {span_pc:high-low, maximum_gap_pc:Math.max(...gaps), covered_fraction_150pc:covered/(high-low)};
}
function cavityReadback(a,b) {
  const [left,right] = [a,b].map(run=>run.ctx.superbubbles);
  assert.equal(left.length,right.length);
  assert.deepEqual(left.slice(42),right.slice(42));
  assert.deepEqual(left.map(c=>c.radius),right.map(c=>c.radius));
  return left.map((p,i)=>pc*Math.hypot(p.x-right[i].x,p.y-right[i].y));
}
function summarize(a,b,middle) {
  assert.deepEqual(Array.from(a.ctx.sfComplexCdf),Array.from(b.ctx.sfComplexCdf));
  assert.equal(a.ctx.sfComplexes.length,b.ctx.sfComplexes.length);
  assert.deepEqual(Object.keys(a.active),Object.keys(b.active));
  const family = [];
  for (const [g, center] of Object.entries(middle)) {
    const parent = a.parents[g];
    const changedParent = b.parents[g];
    assert.equal(parent.r,changedParent.r);
    assert.equal(parent.phi,changedParent.phi);
    assert.deepEqual(parent.tier2.map(t=>[t.sPerp,t.mass]),changedParent.tier2.map(t=>[t.sPerp,t.mass]));
    const hubStart = Number(g) * 9;
    const blocks = [a,b].map(run => run.ctx.sfComplexes.slice(hubStart,hubStart+9));
    const centroids = blocks.map(block => pc * sum(block.map(h=>h.rShock*h.massWeight)) / sum(block.map(h=>h.massWeight)));
    const rows = blocks.map((block,j) => block.map(h=>({r:h.rShock,phi:h.phiShock})));
    const along = rows.map((row,j) => row.map(point=>alongDistance([a,b][j].ctx,parent.armIdx,parent.r,point.r)));
    const normal = rows.map((row,j) => row.map(point=>armOffsets([a,b][j].ctx,parent.armIdx,point)));
    family.push({id:Number(g), arm:parent.armIdx, radius_kpc:pc*parent.r/1000,
      raw_tier2_centre: center, mass_weighted_hub_radius_shift_pc:centroids[1]-centroids[0],
      hub_along_percentile_span_pc:along.map(row=>quantile(row,.9)-quantile(row,.1)),
      hub_normal_abs_median_pc:normal.map(row=>median(row.map(Math.abs))),
      hub_normal_change_max_pc:Math.max(...normal[0].map((offset,i)=>Math.abs(offset-normal[1][i]))),
    });
  }
  const signed = [[],[]];
  const along = [[],[]];
  const familyEmitters = new Map();
  const fixedCohort = [];
  const moved = [];
  for (const [id,p] of Object.entries(a.active)) {
    const t=b.active[id];
    assert.equal(p.h,t.h);
    assert.equal(p.age,t.age);
    if (p.h === null || middle[Math.floor(p.h / 9)] === undefined) {
      assert.deepEqual([p.r,p.phi,p.z,p.logZ],[t.r,t.phi,t.z,t.logZ]);
      continue;
    }
    const g = Math.floor(p.h / 9);
    const parent = a.parents[g];
    moved.push(xyDistance(p,t));
    if (p.r * pc < 3800 || p.r * pc >= 5000) continue;
    fixedCohort.push(id);
    if (!familyEmitters.has(g)) familyEmitters.set(g,[[],[]]);
    for (const [j,[row,run]] of [[p,a],[t,b]].entries()) {
      const s = alongDistance(run.ctx,parent.armIdx,parent.r,row.r);
      signed[j].push(armOffsets(run.ctx,parent.armIdx,row,row.age));
      along[j].push(s);
      familyEmitters.get(g)[j].push(s);
    }
  }
  const source = run => ({hii:sum(Object.values(run.active).map(row=>row.lum)),ob:sum(run.obLum)});
  const luminosity = [a,b].map(source);
  for (const field of Object.keys(luminosity[0])) assert(Math.abs(luminosity[1][field]-luminosity[0][field]) / luminosity[0][field] < 5e-7, field);
  const annulus = run => {
    const rows = Object.values(run.active).filter(row=>row.r*pc>=3800 && row.r*pc<5000);
    const counts = {};
    for (const row of rows.filter(p=>p.h!==null)) {
      const g = Math.floor(row.h/9);
      counts[g] = (counts[g] ?? 0) + 1;
    }
    return {all: rows.length, hub_count:sum(Object.values(counts)), top_two:sum(Object.values(counts).sort((x,y)=>y-x).slice(0,2))};
  };
  const cavityMoves = cavityReadback(a,b);
  return {n_active_main_gmas:family.length,n_hii_in_affected_gmas:moved.length,
    maximum_abs_parent_mass_weighted_hub_radius_change_pc:Math.max(...family.map(g=>Math.abs(g.mass_weighted_hub_radius_shift_pc))),
    family_hub_along_span_10_90_median_pc:[0,1].map(j=>median(family.map(g=>g.hub_along_percentile_span_pc[j]))),
    family_hub_normal_abs_paired_change_max_pc:Math.max(...family.map(g=>g.hub_normal_change_max_pc)),
    source_intrinsic_luminosity_hii_ob_in_1e6_solar_r:luminosity,
    packed_decoded_luminosity_by_component_and_archetype:[Object.fromEntries(a.ampClass),Object.fromEntries(b.ampClass)],
    matched_cavity_centre_move_pc_10_50_90:stats(cavityMoves),
    matched_cavity_centre_move_pc_max:Math.max(...cavityMoves),
    max_centre_movement_pc:Math.max(...moved), centre_movement_pc_10_50_90:stats(moved),
    annulus_3p8_5_n_and_top2:[annulus(a),annulus(b)], fixed_annulus_affected_hii_n:fixedCohort.length,
    fixed_annulus_affected_hii_abs_normal_offset_10_50_90_pc:signed.map(x=>stats(x.map(Math.abs))),
    fixed_annulus_affected_hii_signed_along_10_50_90_pc:along.map(stats),
    annulus_family_hii_along_span_10_90_pc:Object.fromEntries([...familyEmitters.entries()].map(([g,rows])=>[g,
      {count:rows[0].length, arm:a.parents[g].armIdx, support:rows.map(alongSupport)}])),
    family,
  };
}
const findings = {source_manifest_sha256:sha(manifest),exact_reference_sha256:sha(readFileSync(baselinePath)),seeds:{}};
for (const seed of [7,628,941]) {
  const control = readScenario(seed,1,{});
  assert.equal(control.packed, baseline.cases[seed].trace.sha256);
  const center = {};
  for (const parent of control.parents.filter(p=>p.hubMode===0 && p.r>=.55 && p.r<=2.35)) {
    const group = control.ctx.sfComplexes.slice(parent.g*9,parent.g*9+9);
    center[parent.g] = sum(group.map((h,i)=>h.massWeight*parent.tier2[Math.floor(i/3)].sPar)) / sum(group.map(h=>h.massWeight));
  }
  findings.seeds[seed] = {baseline_packed_sha256:control.packed, variants:{}};
  for (const factor of [1.25,1.5]) {
    const candidate = readScenario(seed,factor,center);
    findings.seeds[seed].variants[factor] = {candidate_packed_sha256:candidate.packed,...summarize(control,candidate,center)};
  }
}
console.log(JSON.stringify(findings,null,2));
