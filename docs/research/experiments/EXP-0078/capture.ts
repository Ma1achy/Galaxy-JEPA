import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {findScenario} from './web/src/photometric/presets';
import {generateProceduralSplats} from './web/src/photometric/procedural';
import {emittedRecords} from './web/src/photometric/subsystems/writer';
import {FourArySplatHierarchy} from './web/src/photometric/lod-cache';
import {CameraStarfieldRefiner} from './web/src/photometric/subsystems/camera-starfield';
import {SplatArchetype, SplatComponent, SplatFlags} from './web/src/photometric/types';
import type {CameraState} from './web/src/rosse-core/camera';
const sha = (v: ArrayBufferView) => createHash('sha256')
    .update(Buffer.from(v.buffer, v.byteOffset, v.byteLength)).digest('hex');

function half(value: number) {
  const sign = (value & 0x8000) === 0 ? 1 : -1;
  const exponent = (value >>> 10) & 31;
  const mantissa = value & 1023;
  if (exponent === 0) return sign * 2 ** -24 * mantissa;
  assert.notEqual(exponent, 31);
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
}
function amplitude(logAmp: number) {
  return logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
}

const camera: CameraState = {
    mode: 'orbit', inclDeg: 22, azDeg: 0, paDeg: 0, winding: 1,
    zoom: 1, width: 1280, height: 1280, baseScale256: 58.32701158731756,
    persp: 0, panGal: [0, 0, 0], autoPersp: false,
};
function checkLOD(positions: number[][], packed: Float32Array, seed: number) {
  const nBase = positions.length;
  const index = positions.map(row => row[0]);
  const selected = new Float32Array(nBase * 16);
  const uint = new Uint32Array(packed.buffer, packed.byteOffset, packed.length);
  const selectedUint = new Uint32Array(selected.buffer);
  for (let i = 0; i < nBase; i++) selectedUint.set(uint.subarray(index[i] * 16, (index[i] + 1) * 16), i * 16);
  const poses = [0.5, 1, 2, 4, 10].map(zoom => ({ ...camera, zoom,
    panGal: positions[0].slice(1, 4) as [number, number, number] }));
  return poses.map(pose => {
    const h = new FourArySplatHierarchy({maxLevel: 3, childPoolCapacity: 8192, maxSpawnsPerFrame: 2048});
    const weights = new Float32Array(nBase + h.childPoolCapacity);
    const root = new Int32Array(weights.length).fill(-1);
    for (let i = 0; i < nBase; i++) root[i] = i;
    h.setBaseScene(selected, nBase, seed);
    const { tasks } = h.update(pose, weights, false);
    for (const task of tasks) {
      assert(root[task.parentGlobalIndex] >= 0);
      for (let child = 0; child < 4; child++) root[nBase + task.childSlotBase + child] = root[task.parentGlobalIndex];
    }
    const children = (h as unknown as {cpuChildPool: Float32Array}).cpuChildPool;
    const childWords = new Uint32Array(children.buffer);
    const byRoot = new Float64Array(nBase);
    let alive = 0, aliveChild = 0, entireRootZero = 0, maxRelative = 0;
    for (let i = 0; i < weights.length; i++) {
      if (!weights[i]) continue;
      const r = root[i];
      assert(r >= 0);
      const logamp = i < nBase ? selected[16*i+12] : children[16*(i-nBase)+12];
      if (i >= nBase) {
        assert.equal(childWords[16*(i-nBase)+13], selectedUint[16*r+13], 'child age/Z word drift');
        aliveChild++;
      }
      alive++;
      byRoot[r] += weights[i] * amplitude(logamp);
    }
    for (let i = 0; i < nBase; i++) {
      if (!byRoot[i]) { entireRootZero++; continue; }
      maxRelative = Math.max(maxRelative, Math.abs(byRoot[i] / amplitude(selected[16*i+12]) - 1));
    }
    assert(maxRelative < 2e-6);
    return {zoom: pose.zoom,nBase, alive, aliveChild, entireRootZero, maxRelative};
  });
}
const results = [];
for (const seed of [628, 7, 941]) {
  emittedRecords.length = 0;
  const params = {...findScenario('spiral').params, seed, nFgStars: 0};
  const model = generateProceduralSplats(params);
  const words = new Uint32Array(model.splats.buffer, model.splats.byteOffset, model.splats.length);
  const rows = [];
  const lodSelected = [];
  let emitIndex = 0;
  for (let i = 0; i < model.count; i++) {
    const o = 16*i;
    const word = words[o+3];
    const flags = word >>> 14;
    if (flags & (SplatFlags.IS_DUST_EMISSION | SplatFlags.IS_FOREGROUND_STAR)) continue;
    const before = emittedRecords[emitIndex++];
    assert.equal(before.seedId, words[o+15]);
    assert.equal(Math.fround(before.x), model.splats[o]);
    assert.equal(Math.fround(before.y), model.splats[o+1]);
    assert.equal(Math.fround(before.z), model.splats[o+2]);
    if (model.splats[o+12] < -16) continue;
    const archetype = (flags >>> 6) & 7;
    const comp = (word >>> 8) & 15;
    let className = 'otherOptical';
    if (archetype === SplatArchetype.HII_NEBULA) className = 'macroHii';
    if (archetype === SplatArchetype.STAR_CLUSTER && comp === SplatComponent.CLUMP) className = 'macroOb';
    if (archetype === SplatArchetype.DIFFUSE_STELLAR && comp === SplatComponent.DISC) className = 'diffuseDisc';
    const x = before.x, y = before.y, z = before.z;
    if (className === 'macroOb' && lodSelected.length < 24) lodSelected.push([i, x, y, z]);
    rows.push({
      className, id: words[o+15], xyz: [x,y,z], hub: before.auditHub ?? null,
      lr: before.lum1e6Lsun, lrPacked: amplitude(model.splats[o+12]),
      age: before.u0, metallicity: before.u1,
      agePacked: half(words[o+13] & 0xffff), metallicityPacked: half(words[o+13] >>> 16),
      legacyNebularScale: before.dustOrNeb,
    });
  }
  assert.equal(emitIndex, emittedRecords.length);
  const cameraBase = new CameraStarfieldRefiner().setModel('witness',model.structureCtx,model.resolvedStarLum1e6LsunR);
  results.push({seed, opticalTotalModel: params.intrinsicLum1e6LsunR, packedSha:sha(model.splats),
    baseSha:sha(cameraBase.baseStars), nCameraBase:cameraBase.baseCount, cameraBaseLr:model.resolvedStarLum1e6LsunR,
    anchorKinds:model.structureCtx.anchors.reduce((x,a)=>{x[a.kind]++;return x},[0,0,0]),
    countHub:model.structureCtx.sfComplexes.length, rows,
    lod:checkLOD(lodSelected, model.splats, seed)});
}
console.log(JSON.stringify(results));
