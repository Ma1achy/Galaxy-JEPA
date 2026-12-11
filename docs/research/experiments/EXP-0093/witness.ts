import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {SCENARIO_BY_ID} from './exp0091/src/photometric/presets';
import {generateProceduralSplats as baseline} from './exp0091/src/photometric/procedural';
import {generateProceduralSplats as candidate} from './prototype/src/photometric/procedural';
import {CameraStarfieldRefiner} from './prototype/src/photometric/subsystems/camera-starfield';
import {FourArySplatHierarchy} from './prototype/src/photometric/lod-cache';
import {tierBudgets} from './prototype/src/photometric/subsystems/galaxy-field';
import type {CameraState} from './prototype/src/rosse-core/camera';
import type {OfflineDonorRequest, CanonicalDonorCatalogue} from './tools/canonical-ob-donors';
import {buildCanonicalObDonorCatalogue as catalogue} from './tools/canonical-ob-donors';

const sha = (value: unknown) => createHash('sha256').update(JSON.stringify(value)).digest('hex');
const shaBytes = (v: ArrayBufferView) => createHash('sha256')
  .update(Buffer.from(v.buffer,v.byteOffset,v.byteLength)).digest('hex');
const legacy = JSON.parse(readFileSync(new URL('./exp0091/results.json',import.meta.url),'utf8'));
const compact = (c: CanonicalDonorCatalogue) => ({
  key:c.canonicalSceneKey,rows:c.donors.length, donorSha:sha(c.donors),
  payloadSha:sha(c.donors.map(({id, ...row}) => ({candidate:id.candidateIndex,...row}))),
  tier:c.canonicalParams.qualityTier, budget:[c.canonicalParams.nStellar,c.canonicalParams.nDustEmit],
  lr:c.donors.reduce((sum, row) => sum+row.luminosity1e6LsunR,0),
});

const comparisons = ['spiral','barred','flocculent'].map(presetId => {
  const dat = catalogue({presetId});
  const old = legacy.presets.find(x=>x.preset===presetId);
  const reference = baseline({...SCENARIO_BY_ID.get(presetId)!.params,nFgStars:0});
  const observed = candidate(dat.canonicalParams);
  assert.equal(shaBytes(reference.splats),old.macro.splats);
  assert.equal(shaBytes(observed.splats),old.macro.splats);
  assert.equal(shaBytes(observed.residuals),old.macro.residuals);
  assert.equal(dat.donors.length,old.donorCount);
  assert.equal(sha(dat.donors.map(row=>({...row,id:{...row.id,sceneRevision:'exp0091:canonical:'+presetId}}))),
               old.donorRecordsHash);
  assert.equal(sha(dat),sha(catalogue({presetId})));
  const ids = new Set(dat.donors.map(row=>sha(row.id)));
  assert.equal(ids.size,dat.donors.length);
  assert(dat.donors.every(row=>row.id.sceneRevision===dat.canonicalSceneKey));
  return {presetId,...compact(dat),legacyPackedSha:old.macro.splats};
});
assert.equal(new Set(comparisons.map(row=>row.key)).size,comparisons.length);

const equivalent1 = catalogue({presetId:'spiral'});
const equivalent2 = catalogue({model:{enableHiiNebulae:true,enableStarClusters:true,enableCameraStars:true,
  seed:628, mTime:10}, sourceBudget:'desktop_96k', presetId:'spiral'});
assert.deepEqual(equivalent1,equivalent2);
const order1 = catalogue({presetId:'spiral',model:{knots:.73,dust:.69}});
const order2 = catalogue({model:{dust:.69,knots:.73},presetId:'spiral'});
assert.deepEqual(order1,order2);

const changes = Object.fromEntries([
  ['physicalKnots', {presetId:'spiral',model:{knots:.72}}],
  ['physicalSeed', {presetId:'spiral',model:{seed:7}}],
  ['physicalLuminosity', {presetId:'spiral',model:{intrinsicLum1e6LsunR:22000}}],
  ['cameraPopulationAllocation', {presetId:'spiral',model:{enableCameraStars:false}}],
  ['smallerFullSourceBudget', {presetId:'spiral',sourceBudget:'laptop_32k'}],
  ['largerFullSourceBudget', {presetId:'spiral',sourceBudget:'ultra_180k'}],
].map(([name, req])=>[name,compact(catalogue(req as OfflineDonorRequest))]));
assert(new Set([equivalent1.canonicalSceneKey,...Object.values(changes).map(x=>x.key)]).size===7);
for (const x of Object.values(changes)) assert.notEqual(x.payloadSha,compact(equivalent1).payloadSha);
assert(changes.smallerFullSourceBudget.rows < equivalent1.donors.length);
assert(changes.largerFullSourceBudget.rows > equivalent1.donors.length);
const time0 = compact(catalogue({presetId:'antennae_merger'}));
const time1 = compact(catalogue({presetId:'antennae_merger',model:{mTime:11.65}}));
assert.notEqual(time0.key,time1.key);
assert.notEqual(time0.payloadSha,time1.payloadSha);

const rejected: string[] = [];
for (const [name, recipe] of Object.entries({
  unknownPreset:{presetId:'wrong preset'}, aliases:{presetId:'Grand design'},
  customRevision:{presetId:'spiral',sceneRevision:'claimed'},
  physicalStateInsteadOfRecipe:{...equivalent1.canonicalParams,presetId:'spiral'},
  rawRendererSnapshot:{presetId:'spiral',params:equivalent1.canonicalParams},
  scrubFlag:{presetId:'spiral',interactiveScrub:true},
  scrubCountsTopLevel:{presetId:'spiral',nStellar:3200,nDustEmit:1600},
  scrubCountsInEdits:{presetId:'spiral',model:{nStellar:3200,nDustEmit:1600}},
  scrubAsTier:{presetId:'spiral',sourceBudget:'scrub'},
  blankSourceBudget:{presetId:'spiral',sourceBudget:null},
  taintedCameraState:{presetId:'spiral',camera:{zoom:14}},
  taintedObservationState:{presetId:'spiral',obs:{distanceMpc:16.5}},
  nonfinite:{presetId:'spiral',model:{mTime:Infinity}},
  illegalSeed:{presetId:'spiral',model:{seed:1.5}},
  accessorInput:{get presetId(){throw new Error('accessor invoked');}},
  inheritedState:Object.create({presetId:'spiral'}),
})) {
  assert.throws(()=>catalogue(recipe as OfflineDonorRequest),
    error => error instanceof Error && error.message !== 'accessor invoked',name);
  rejected.push(name);
}

const control = equivalent1;
const params = control.canonicalParams;
const renderCase = candidate(params);
const weights = new Float32Array(renderCase.count+8192);
const tree = new FourArySplatHierarchy({maxLevel:3,childPoolCapacity:8192});
tree.setBaseScene(renderCase.splats,renderCase.count,params.seed);
const starfield = new CameraStarfieldRefiner();
starfield.setModel(control.canonicalSceneKey,renderCase.structureCtx,renderCase.resolvedStarLum1e6LsunR);
const cap = tierBudgets(params.qualityTier).octreeDynamicCap;
const stars = new Float32Array(cap*16), cameraWeights = new Float32Array(cap);
const poses: CameraState[] = [
  {mode:'orbit', inclDeg:21, azDeg:18, paDeg:0, winding:1, zoom:1,
    width:1280, height:960, baseScale256:58, persp:0, panGal:[0,0,0], autoPersp:false},
  {mode:'orbit', inclDeg:54, azDeg:-23, paDeg:25, winding:1, zoom:14,
    width:960, height:720, baseScale256:84, persp:.08, panGal:[1.1,.46,.02], autoPersp:false},
];
const views = poses.map((pose,index)=>{
  const externalObs = {filters:index ? ['hst.wfc3.f657n'] : ['hst.acs.f814w'],distanceMpc:index ? 18.7 : 8.58};
  tree.update(pose,weights);
  const dynamic = starfield.updateDynamicOctree(pose,stars,cameraWeights,0,cap);
  const offline = catalogue({presetId:'spiral'});
  assert.deepEqual(offline,control);
  return {pose,externalObs,canonicalKey:offline.canonicalSceneKey,dynamic:dynamic.dynamicPrimCount,
    hierarchyWeights:shaBytes(weights),donorSha:sha(offline.donors)};
});
assert.notEqual(views[0].dynamic,views[1].dynamic);
assert.notEqual(views[0].hierarchyWeights,views[1].hierarchyWeights);
const star = catalogue({presetId:'rosse_star_bright'});
assert.equal(star.donors.length,0);

console.log(JSON.stringify({schema:control.recipeVersion,generatorContract:control.generatorSemantics,
  fixedBaselines:comparisons,changes,mergerTime:[time0,time1],visualIndependence:views,
  emptyStarControl:compact(star),rejected},null,2));
