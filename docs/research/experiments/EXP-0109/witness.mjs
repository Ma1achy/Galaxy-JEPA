import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';

const [repo, control, probe, packetOutput] = process.argv.slice(2);
const experiments = resolve(repo, 'docs/research/experiments');
const requireArchive = createRequire(resolve(control, 'web/package.json'));
const sha = value => createHash('sha256').update(value).digest('hex');
const typedHash = value => sha(Buffer.from(value.buffer, value.byteOffset, value.byteLength));
const checks = readFileSync(resolve(experiments, 'EXP-0067/control-source.sha256'), 'utf8').trim().split('\n');
for (const line of checks) {
  const [expected, relative] = line.trim().split(/\s+/);
  assert.equal(sha(readFileSync(resolve(control, relative))), expected, relative);
  if (relative !== 'web/src/photometric/subsystems/camera-starfield.ts') {
    assert.equal(sha(readFileSync(resolve(probe, relative))), expected, relative);
  }
}
const src = `
export { findScenario } from './src/photometric/presets.ts';
export { generateProceduralSplats } from './src/photometric/procedural.ts';
export { CameraStarfieldRefiner } from './src/photometric/subsystems/camera-starfield.ts';
export { tierBudgets, smoothstep01 } from './src/photometric/subsystems/galaxy-field.ts';
export { cameraScalePx } from './src/rosse-core/camera.ts';
`;
async function bundle(dir) {
  const compiled = await requireArchive('esbuild').build({
    stdin: { contents: src, resolveDir: resolve(dir,'web') },
    bundle: true, write: false, platform: 'node', format: 'esm',
  });
  return import('data:text/javascript;base64,' + Buffer.from(compiled.outputFiles[0].contents).toString('base64'));
}
const stock = await bundle(control);
const instrument = await bundle(probe);
const native = JSON.parse(readFileSync(resolve(experiments,'EXP-0107/output-manifest.json')));
const targets = JSON.parse(readFileSync(resolve(experiments,'EXP-0107/selection.json')));
const params = {...stock.findScenario('spiral').params, seed:targets.seed, nFgStars:0};
const scene = stock.generateProceduralSplats(params);
const audited = instrument.generateProceduralSplats(params);
const expectedRoot = native.captures[String(targets.seed)].control.rootSha256;
assert.equal(typedHash(scene.splats),expectedRoot);
assert.equal(typedHash(audited.splats),expectedRoot);
assert.equal(scene.residuals.some(v => v !== 0),false);
const n = 16;
const toLum = value => Math.log1p(Math.exp(value));
const focus = targets.slots.map(row => {
  const off = row.slot*n;
  const xyz = Array.from(scene.splats.subarray(off,off+3));
  const hits = scene.structureCtx.anchors.flatMap((v,i) => (
    v.kind === 1 && v.x === xyz[0] && v.y === xyz[1] && v.z === xyz[2] ? [i] : []
  ));
  assert.equal(hits.length,1);
  const parentLum = toLum(scene.splats[off+12]);
  const anchor = scene.structureCtx.anchors[hits[0]];
  assert.ok(Math.abs(anchor.lum1e6Lsun / parentLum - 1) < 1e-6);
  const diameterScale = Math.max(.008,...scene.splats.subarray(off+4,off+7));
  assert.ok(Math.abs(2*Math.hypot(diameterScale*stock.cameraScalePx(native.camera),.3) /
                     row.predicted_diameter_px - 1) < 1e-6);
  return {slot:row.slot,anchor:hits[0],xyz,parentLum,diameterScale};
});
const cap = stock.tierBudgets(params.qualityTier).octreeDynamicCap;
const report = {seed:targets.seed,macro_sha256:expectedRoot,cap,scope:'literal orthographic scheduling with no view-dependent radiative, admission or profile factor except the documented parent unresolved fade', targets:[]};
const packetRows = [];
for (const target of focus) {
  if (![3423,3364,3892].includes(target.slot)) continue;
  const reference = new stock.CameraStarfieldRefiner();
  const auditedRefiner = new instrument.CameraStarfieldRefiner();
  const base = reference.setModel('exp0109', scene.structureCtx, scene.resolvedStarLum1e6LsunR);
  const identicalBase = auditedRefiner.setModel('exp0109', audited.structureCtx, audited.resolvedStarLum1e6LsunR);
  assert.equal(typedHash(base.baseStars),typedHash(identicalBase.baseStars));
  const rows = [];
  for (const zoom of [1,2,4,8,14,24,36]) {
    const camera = {...native.camera, zoom, panGal:target.xyz};
    const data = new Float32Array(cap*n), weights = new Float32Array(cap);
    const withOwners = new Float32Array(cap*n), ownerWeights = new Float32Array(cap);
    const normal = reference.updateDynamicOctree(camera,data,weights,0,cap);
    const traced = auditedRefiner.updateDynamicOctree(camera,withOwners,ownerWeights,0,cap);
    const count = normal.dynamicPrimCount;
    assert.equal(count,traced.dynamicPrimCount);
    assert.equal(typedHash(data.subarray(0,count*n)),typedHash(withOwners.subarray(0,count*n)));
    assert.equal(typedHash(weights.subarray(0,count)),typedHash(ownerWeights.subarray(0,count)));
    let localLum = 0;
    let localRawLum = 0;
    let localCount = 0;
    const byLevel = {};
    const children = [];
    for (let i=0; i<count; i++) {
      if (auditedRefiner.auditOwners[i] !== target.anchor) continue;
      const w = weights[i];
      if (w <= 0) continue;
      const value = toLum(data[i*n+12]);
      if (packetOutput) children.push({
        encoded: Buffer.from(data.buffer, i*n*4, n*4).toString('base64'), weight:w,
      });
      localCount++;
      localRawLum += value;
      localLum += w*value;
      const packedPop = new Uint32Array(data.buffer,i*n*4+12,1)[0];
      const level = ((packedPop >> 18) & 3) | (((packedPop >> 23) & 1) << 2);
      byLevel[level] = (byLevel[level] ?? 0) + w*value;
    }
    const warmStock = reference.updateDynamicOctree(camera,data,weights,0,cap);
    const warmAudit = auditedRefiner.updateDynamicOctree(camera,withOwners,ownerWeights,0,cap);
    assert.equal(warmStock.dynamicPrimCount,count);
    assert.equal(warmAudit.dynamicPrimCount,count);
    assert.equal(warmStock.weightsUnchanged,true);
    assert.equal(warmAudit.weightsUnchanged,true);
    assert.equal(typedHash(data.subarray(0,count*n)),typedHash(withOwners.subarray(0,count*n)));
    assert.equal(typedHash(weights.subarray(0,count)),typedHash(ownerWeights.subarray(0,count)));
    const diameter = 2*Math.hypot(target.diameterScale*stock.cameraScalePx(camera),.3);
    const diamLogged = Math.round(Math.log2(diameter)*16)/16;
    const keptParent = 1-.94*stock.smoothstep01(3.6,5.8,diamLogged);
    const debit = Math.min(localLum,target.parentLum * (1-keptParent));
    const retained = target.parentLum-debit;
    const childScale = localLum > 0 ? debit/localLum : 1;
    const balancedFraction = (retained+localLum*childScale)/target.parentLum;
    assert.ok(childScale >= 0 && childScale <= 1);
    assert.ok(Math.abs(balancedFraction-1) <= 4*Number.EPSILON);
    if (packetOutput) packetRows.push({
      slot:target.slot, zoom,
      encodedParent:Buffer.from(scene.splats.buffer,scene.splats.byteOffset+target.slot*n*4,n*4).toString('base64'),
      children, retainedParentFraction:retained/target.parentLum, childScale,
    });
    rows.push({
      zoom,diameter_px:diameter,kept_parent_fraction:keptParent,
      warm_memo_weight_parity: true,
      proposed_debit_retained_parent_fraction:retained/target.parentLum,
      proposed_debit_child_scale:childScale,
      proposed_debit_rband_fraction:balancedFraction,
      child_positive_weight_count:localCount,weighted_child_Lr:localLum,
      raw_child_Lr_for_positive_weights:localRawLum,weighted_child_Lr_by_display_level:byLevel,
      child_fraction_of_parent_Lr:localLum/target.parentLum,
      nominal_parent_plus_weighted_child_fraction:keptParent+localLum/target.parentLum,
      dynamic_count:count,active_octree_levels:normal.activeOctreeLevels,
      dynamic_sha256:typedHash(data.subarray(0,count*n)),weights_sha256:typedHash(weights.subarray(0,count)),
    });
  }
  report.targets.push({...target,rows});
}
if (packetOutput) writeFileSync(packetOutput, JSON.stringify(packetRows,null,2) + '\n');
console.log(JSON.stringify(report,null,2));
