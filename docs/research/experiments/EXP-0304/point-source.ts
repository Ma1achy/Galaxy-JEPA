import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {generateProceduralSplats} from 'pinned-procedural';
import {CameraStarfieldRefiner} from 'pinned-starfield';
import {compileBandLut} from 'pinned-spectra';
import {cameraRotationMatrix} from 'pinned-camera';

const [fixturePath, lowPath, finePath, output] = process.argv.slice(2);
const json = path => JSON.parse(readFileSync(path, 'utf8'));
const fixture = json(fixturePath);
const frames = json(lowPath).frames;
const finer = new Map(json(finePath).frames.map(frame => [frame.tag, frame]));
const digest = (value: Float32Array) => createHash('sha256').update(
  Buffer.from(value.buffer, value.byteOffset, value.byteLength)).digest('hex');
const out = [];
for (const tag of ['off', 'dust-only', 'emitters', 'combined']) {
  const a = frames.find(frame => frame.tag === tag);
  const b = finer.get(tag);
  assert(a && b);
  const params = {...fixture.pinned.params, mTime:0, diagnosticMergerGasSheet:a.params.diagnosticMergerGasSheet};
  const macro = generateProceduralSplats(params);
  const refiner = new CameraStarfieldRefiner();
  const base = refiner.setModel(JSON.stringify(params), macro.structureCtx, macro.resolvedStarLum1e6LsunR);
  assert.equal(macro.count,a.macroCount);
  assert.equal(base.baseCount,a.baseCount);
  assert.equal(base.baseStars.length,16*a.baseCount);
  for (const [key,value] of [['macroHash',macro.splats],['residualHash',macro.residuals],['baseHash',base.baseStars]] as const) {
    assert.equal(digest(value), a[key], key+' '+tag);
    assert.equal(a[key], b[key]);
  }
  const observation = {...a.obs, presentMode:2, bandIds:fixture.bands, bandWavelengthsUm:[.8057,.6567,.53237]};
  const compiled = compileBandLut(observation);
  const lut = Float32Array.from(compiled.lut,x=>x===0?0:x);
  assert.equal(digest(lut),a.lutHash);
  assert.equal(a.lutHash,b.lutHash);
  assert.equal(a.weightsHash,b.weightsHash);
  assert.equal(a.activeSlots,b.activeSlots);
  const write = (file:string,value:Float32Array) => writeFileSync(join(output,file),Buffer.from(
    value.buffer,value.byteOffset,value.byteLength));
  write(tag+'-base.f32',base.baseStars);
  write(tag+'-macro.f32',macro.splats);
  out.push({tag, rotation:Array.from(cameraRotationMatrix(a.camera)),lut:Array.from(lut),
    baseHash:a.baseHash, macroHash:a.macroHash, residualHash:a.residualHash, lutHash:a.lutHash,
    weightsHash:a.weightsHash, baseCount:a.baseCount, macroCount:a.macroCount, activeSlots:a.activeSlots, camera:a.camera,
    provenanceFilter:a.obs.provenanceFilter});
}
console.log(JSON.stringify({arms:out},null,2));
