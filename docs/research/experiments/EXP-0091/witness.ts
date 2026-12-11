import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {findScenario} from './stock/src/photometric/presets';
import {generateProceduralSplats as stock} from './stock/src/photometric/procedural';
import {generateProceduralSplats as prototype} from './prototype/src/photometric/procedural';
import {SplatBufferWriter} from './stock/src/photometric/subsystems/writer';
import type {EmitPrimitiveArgs} from './stock/src/photometric/subsystems/writer';
import {FourArySplatHierarchy as StockHierarchy} from './stock/src/photometric/lod-cache';
import {FourArySplatHierarchy as PrototypeHierarchy} from './prototype/src/photometric/lod-cache';
import {CameraStarfieldRefiner as StockStarfield} from './stock/src/photometric/subsystems/camera-starfield';
import {CameraStarfieldRefiner as PrototypeStarfield} from './prototype/src/photometric/subsystems/camera-starfield';
import {tierBudgets} from './stock/src/photometric/subsystems/galaxy-field';
import {SplatComponent, SplatArchetype, packHalf2x16AsU32} from './stock/src/photometric/types';
import type {CameraState} from './stock/src/rosse-core/camera';

const hashBytes = (v: ArrayBufferView) => createHash('sha256')
  .update(Buffer.from(v.buffer, v.byteOffset, v.byteLength)).digest('hex');
const hashJson = (obj: unknown) => createHash('sha256').update(JSON.stringify(obj)).digest('hex');
type Scene = ReturnType<typeof stock>;
type SourceIds = { readonly obRootDonors?: readonly unknown[] };
function stockWithWriterOracle(params: Parameters<typeof stock>[0]) {
  const original = SplatBufferWriter.prototype.emit;
  const roots = new Map<number, EmitPrimitiveArgs>();
  SplatBufferWriter.prototype.emit = function(args) {
    const index = original.call(this, args);
    if (index >= 0 && args.archetype === SplatArchetype.STAR_CLUSTER && args.component === SplatComponent.CLUMP) {
      assert(!roots.has(index));
      roots.set(index, args);
    }
    return index;
  };
  try {
    return {model: stock(params), roots};
  } finally {
    SplatBufferWriter.prototype.emit = original;
  }
}
function stamp(model: Scene & SourceIds) {
  const {splats, residuals, obRootDonors, ...metadata} = model;
  return {count: model.count, splats: hashBytes(splats), residuals: hashBytes(residuals), metadata: hashJson(metadata)};
}
const poses: CameraState[] = [
  {mode:'orbit', inclDeg:22, azDeg:0, paDeg:0, winding:1, zoom:1,
    width:1280, height:1280, baseScale256:58.32701158731756, persp:0, panGal:[0,0,0], autoPersp:false},
  {mode:'orbit', inclDeg:34, azDeg:22, paDeg:6, winding:1, zoom:8,
    width:1024, height:768, baseScale256:84, persp:0, panGal:[.9,.4,.02], autoPersp:false},
  {mode:'orbit', inclDeg:71, azDeg:-19, paDeg:19, winding:1, zoom:14,
    width:960, height:720, baseScale256:84, persp:.1, panGal:[1.1,.46,.02], autoPersp:false},
];
function renderInputs(
  scene: Scene, modelKey: string, Hierarchy: typeof StockHierarchy, Starfield: typeof StockStarfield,
  stressSlots?: number[],
) {
  const hierarchy = new Hierarchy({maxLevel:3,childPoolCapacity:8192, maxSpawnsPerFrame:2048});
  const roots = stressSlots
    ? new Float32Array(stressSlots.length * 16)
    : scene.splats;
  if (stressSlots) {
    const origin = new Uint32Array(scene.splats.buffer, scene.splats.byteOffset, scene.splats.length);
    const subset = new Uint32Array(roots.buffer);
    for (const [idx, slot] of stressSlots.entries()) subset.set(origin.subarray(slot*16, (slot+1)*16), idx*16);
  }
  hierarchy.setBaseScene(roots,roots.length / 16,scene.structureCtx.params.seed);
  const childMirror = (hierarchy as unknown as {cpuChildPool: Float32Array}).cpuChildPool;
  const starfield = new Starfield();
  const {baseStars, baseCount} = starfield.setModel(modelKey, scene.structureCtx,scene.resolvedStarLum1e6LsunR);
  const cap = baseCount > 0 ? tierBudgets(scene.structureCtx.params.qualityTier).octreeDynamicCap : 0;
  const weights = new Float32Array(roots.length / 16 + hierarchy.childPoolCapacity);
  const dynamic = new Float32Array(16*cap);
  const dynamicWeights = new Float32Array(cap);
  const frames = poses.map(pose => {
    const hstate = hierarchy.update(pose, weights, false);
    const dstate = starfield.updateDynamicOctree(pose, dynamic, dynamicWeights, 0, cap);
    return { zoom: pose.zoom,
      hierarchyWeights: hashBytes(weights),
      cpuChildren: hashBytes(childMirror),
      spawnTaskOrder: hashJson(hstate.tasks),
      spawnTasks: hstate.tasks.length, hierarchyStats: hstate.stats,
      dynamicCount: dstate.dynamicPrimCount,
      dynamic: hashBytes(dynamic.subarray(0, 16*dstate.dynamicPrimCount)),
      dynamicWeights: hashBytes(dynamicWeights.subarray(0, dstate.dynamicPrimCount)),
    };
  });
  return {baseCount, base: hashBytes(baseStars), frames};
}

function runComparison(preset: string, overrides = {}, runCameras = false) {
  const spec = findScenario(preset);
  const sceneRevision = 'exp0091:canonical:' + preset;
  const params = {...spec.params, nFgStars:0, ...overrides};
  const {model: reference, roots} = stockWithWriterOracle(params);
  const disabled = prototype(params);
  const explicit = prototype(params, {});
  const enabled = prototype(params,{obRootDonorSceneRevision:sceneRevision});
  const repeat = prototype(structuredClone(params),{obRootDonorSceneRevision:sceneRevision});
  assert.deepEqual(enabled.obRootDonors, repeat.obRootDonors);
  assert(!Object.hasOwn(disabled,'obRootDonors'));
  assert(!Object.hasOwn(explicit,'obRootDonors'));
  const referenceStamp = stamp(reference);
  for (const model of [disabled,explicit,enabled,repeat]) assert.deepEqual(stamp(model),referenceStamp);
  const donors = enabled.obRootDonors;
  assert(donors);
  assert.equal(donors.length,roots.size);
  const ids = new Set();
  const packed = new Uint32Array(enabled.splats.buffer, enabled.splats.byteOffset, enabled.splats.length);
  for (const record of donors) {
    const source = roots.get(record.macroIndex);
    assert(source);
    assert.equal(record.id.sceneRevision, sceneRevision);
    assert.equal(record.id.family, 'ob-root');
    assert.equal(record.id.modelSeed, params.seed >>> 0);
    assert.equal(record.id.candidateIndex, source.seedId-80000);
    assert.equal(packed[16*record.macroIndex+15], source.seedId);
    assert.deepEqual(record.positionHr,[source.x,source.y,source.z]);
    assert.equal(record.logAgeYr,source.u0);
    assert.equal(record.logZSolar,source.u1);
    assert.equal(record.luminosity1e6LsunR,source.lum1e6Lsun);
    assert.equal(packHalf2x16AsU32(record.logAgeYr,record.logZSolar),packed[16*record.macroIndex+13]);
    ids.add(hashJson(record.id));
  }
  assert.equal(ids.size,donors.length);
  let camera = null;
  let stress = null;
  const donorHash = hashJson(donors);
  const idHash = hashJson(donors.map(donor => donor.id));
  if (runCameras) {
    assert(donors.length > 0);
    const named = prototype(params,{obRootDonorSceneRevision:sceneRevision + ':different'});
    assert.deepEqual(stamp(named),referenceStamp);
    assert.notEqual(hashJson(named.obRootDonors?.map(donor => donor.id)),idHash);
    camera = renderInputs(reference,'witness',StockHierarchy,StockStarfield);
    assert.deepEqual(renderInputs(disabled,'witness',PrototypeHierarchy as typeof StockHierarchy,
                                  PrototypeStarfield as typeof StockStarfield),camera);
    assert.deepEqual(renderInputs(enabled,'witness',PrototypeHierarchy as typeof StockHierarchy,
                                  PrototypeStarfield as typeof StockStarfield),camera);
    assert(new Set(camera.frames.map(frame => frame.hierarchyWeights)).size > 1);
    const slots = [...roots.keys()].slice(0, 24);
    stress = renderInputs(reference,'witness',StockHierarchy,StockStarfield,slots);
    assert.deepEqual(renderInputs(enabled,'witness',PrototypeHierarchy as typeof StockHierarchy,
                                  PrototypeStarfield as typeof StockStarfield,slots),stress);
    assert(stress.frames.some(frame => frame.spawnTasks > 0), preset);
    assert.equal(hashJson(enabled.obRootDonors),donorHash);
    assert.equal(hashJson(repeat.obRootDonors?.map(donor => donor.id)),idHash);
    assert.deepEqual(stamp(enabled),referenceStamp);
  }
  const result = {preset, overrides, macro:referenceStamp, donorCount:donors.length,
    donorIdHash:idHash, donorRecordsHash:donorHash,
    donorLr:donors.reduce((sum,r) => sum + r.luminosity1e6LsunR,0), camera, stress};
  return {result, donors};
}
const main = ['spiral','barred','flocculent'].map(preset=>runComparison(preset,{},true));
const empty = [runComparison('rosse_star_bright'),runComparison('spiral',{enableStarClusters:false}),
               runComparison('spiral',{scaffoldOnly:true})];
for (const {result} of empty) assert.equal(result.donorCount,0);
assert.throws(()=>prototype(findScenario('spiral').params,{obRootDonorSceneRevision:'  '}));
for (const {result} of [...main].reverse()) {
  const reheated = prototype({...findScenario(result.preset).params,nFgStars:0},
                             {obRootDonorSceneRevision:'exp0091:canonical:' + result.preset});
  assert.equal(hashJson(reheated.obRootDonors),result.donorRecordsHash);
}
const canonical = main[0].donors;
assert(canonical[0]);
const scrubBudgets = tierBudgets(findScenario('spiral').params.qualityTier,true);
const scrub = runComparison('spiral',{nStellar:scrubBudgets.nStellarMacro,nDustEmit:scrubBudgets.nDustMacro});
assert(scrub.donors[0]);
assert.notEqual(main[0].result.donorCount,scrub.result.donorCount);
assert.deepEqual(canonical[0].id,scrub.donors[0].id);
assert.notEqual(canonical[0].luminosity1e6LsunR,scrub.donors[0].luminosity1e6LsunR);
console.log(JSON.stringify({presets:main.map(x=>x.result), empty:empty.map(x=>x.result), scrub:{
  ...scrub.result,firstCanonicalDonor:canonical[0],firstScrubDonor:scrub.donors[0],
}},null,2));
