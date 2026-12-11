import assert from 'node:assert/strict';
import fs from 'node:fs';
import {
  cameraRotationMatrix, defaultCamera, resolveCameraGeometry, toUnifiedPinholeCamera,
} from '../web/src/rosse-core/camera.ts';

const base = { ...defaultCamera(272,272), inclDeg: 0, azDeg: 0, paDeg: 0, zoom: 16 };
const serialized = JSON.stringify(base);
assert.strictEqual(resolveCameraGeometry(base, 'literal'), base);
const native = resolveCameraGeometry(base, 'native');
assert.deepEqual(native, toUnifiedPinholeCamera(base));
assert.equal(native.mode, 'fly');
assert.equal(JSON.stringify(base), serialized);
for (const override of [{ autoPersp:false }, { persp: .032 }, { autoPersp:false, persp:.032 }]) {
  const explicit = { ...base, ...override };
  assert.strictEqual(resolveCameraGeometry(explicit, 'literal'), explicit);
  assert.strictEqual(resolveCameraGeometry(explicit, 'native'), explicit);
}
const nearby = [{ x:0, y:0, z:native.flyPos[2], radius:.004 }];
const anchored = resolveCameraGeometry(native, 'native', nearby);
assert(anchored.nearClip < native.nearClip);
assert.deepEqual(cameraRotationMatrix(anchored), cameraRotationMatrix(native));
assert.deepEqual(anchored.flyPos, native.flyPos);
assert.strictEqual(resolveCameraGeometry(native, 'literal', nearby), native);
assert.throws(() => resolveCameraGeometry(base, 'invalid'), RangeError);

const renderer = fs.readFileSync(new URL('../web/src/photometric/renderer.ts', import.meta.url),'utf8');
const main = fs.readFileSync(new URL('../web/src/main.ts', import.meta.url),'utf8');
const fixture = renderer.slice(renderer.indexOf('  async renderFixtureLinearReadback('), renderer.indexOf('  async renderSceneLinearReadback('));
assert.match(fixture, /presentMode: fix\.rasterMode === 'physical' \? 2 : 0/);
assert(!fixture.includes('resolveCameraGeometry'));
const readback = renderer.slice(renderer.indexOf('  async renderSceneLinearReadback('));
assert.match(readback, /geometryPolicy: CameraGeometryPolicy = 'literal'/);
assert.match(readback, /presentMode: 2,\s*viewSurveyMode: 'mode_a',\s*displayPsfSigmaPx: 0\.0,\s*shaderDebugMode: 0/);
assert.match(readback, /resolveCameraGeometry\(\{ \.\.\.camera, width: w, height: h \}, geometryPolicy, data\.structureCtx\.anchors\)/);
assert.match(readback, /hierarchy\.update\(camLocal/);
assert.match(readback, /starfield\.updateDynamicOctree\(\s*camLocal/);
assert.match(readback, /writeObsAndLutBuffers\(\s*params,\s*camLocal,\s*linearSceneObs/);
assert.match(main, /params, camSnap, obsSnap, options\?\.stage, options\?\.geometryPolicy/);
console.log(JSON.stringify({cpuPolicyAndSourceChecks:'passed', requestedNear:native.nearClip, adaptedNear:anchored.nearClip},null,2));
