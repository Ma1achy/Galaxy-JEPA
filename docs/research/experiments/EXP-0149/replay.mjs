import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
const here=dirname(fileURLToPath(import.meta.url));
const web=resolve(here,'probe/web');
const use=createRequire(resolve(web,'package.json'));
const prior=JSON.parse(readFileSync(resolve(here,'exp0094-inputs.json')));
const checks=JSON.parse(readFileSync(resolve(here,'exp0072-reference.json')));
const hash=x=>createHash('sha256').update(x).digest('hex');
const bytes=x=>Buffer.from(x.buffer,x.byteOffset,x.byteLength);
const bundle=await use('esbuild').build({stdin:{contents:`
 export {findScenario} from './src/photometric/presets.ts';
 export {generateProceduralSplats} from './src/photometric/procedural.ts';
 export {CameraStarfieldRefiner} from './src/photometric/subsystems/camera-starfield.ts';
 export {tierBudgets} from './src/photometric/subsystems/galaxy-field.ts';
 export {compileBandLut} from './src/photometric/spectra.ts';
 export {cameraRotationMatrix,cameraScalePx} from './src/rosse-core/camera.ts';`,
 resolveDir:web},bundle:true,write:false,format:'esm',platform:'node'});
const m=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const band=m.compileBandLut(prior.obs);
assert.equal(hash(bytes(band.lut)),prior.compiledLut.sha256);
assert.equal(hash(bytes(band.lut)),checks.lutSha256);
const matrix=Array.from(m.cameraRotationMatrix(prior.camera));
assert.deepEqual(matrix.map(x=>x===0?0:x),prior.cameraMatrix);
assert.equal(m.cameraScalePx(prior.camera),prior.cameraScalePx);
const manifest={lutSha256:hash(bytes(band.lut)),seeds:{},traceColumns:[
  'ordinal','branch','hubIndex','analyticArm','placementClockMyr','nominalAngle','drawnAngle',
  'kinematicPhaseTarget','LFDraw','armAndBarMultiplier','x','y','unpackedAgeLogYr','unpackedWeight',
]};
for(const seed of [7,628,941]){
  const params={...m.findScenario('spiral').params,seed,nFgStars:0};
  const g=m.generateProceduralSplats(params);
  const roots=g.splats.subarray(0,g.count*prior.stride);
  const sf=new m.CameraStarfieldRefiner();
  const {baseStars,baseCount}=sf.setModel('full:'+JSON.stringify(params),g.structureCtx,g.resolvedStarLum1e6LsunR);
  const cap=m.tierBudgets(params.qualityTier,false).octreeDynamicCap;
  const dynamics=sf.updateDynamicOctree(prior.camera,new Float32Array(cap*16),new Float32Array(cap),0,cap,false);
  const expected=prior.seeds[String(seed)].paths;
  const row=checks.cases.find(c=>c.seed===seed);
  assert.equal(hash(bytes(baseStars)),expected.base.sha256);
  assert.equal(hash(bytes(baseStars)),row.base.sha256);
  assert.equal(hash(bytes(roots)),expected.roots.sha256);
  assert.equal(hash(bytes(roots)),row.macro.sha256);
  assert.equal(baseCount,26000);
  assert.equal(dynamics.dynamicPrimCount,0);
  const trace=globalThis.__exp0149;
  const words=new Uint32Array(baseStars.buffer,baseStars.byteOffset,baseStars.length);
  assert.equal(trace.length,baseCount*manifest.traceColumns.length);
  for(let i=0;i<baseCount;i++)assert.equal(trace[i*14],words[i*16+15]-200000);
  const traceFile=seed+'-trace.f64';
  writeFileSync(resolve(here,traceFile),bytes(trace));
  manifest.seeds[seed]={base:expected.base,roots:expected.roots,traceFile,traceSha256:hash(bytes(trace)),
    count:baseCount,dynamicCount:dynamics.dynamicPrimCount,params,armsEff:g.structureCtx.armsEff,
    hubs:g.structureCtx.sfComplexes};
}
console.log(JSON.stringify(manifest,null,2));
