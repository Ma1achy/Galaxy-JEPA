import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';

const [archiveArg,manifestArg,hashArg,priorArg,outArg] = process.argv.slice(2);
const web=path.resolve(archiveArg,'web');
const requireArchive=createRequire(path.join(web,'package.json'));
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');
const rawBytes=a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength);
const manifest=JSON.parse(readFileSync(manifestArg,'utf8'));
const prior=JSON.parse(readFileSync(priorArg,'utf8'));
const checked={};
for (const line of readFileSync(hashArg,'utf8').trim().split('\n')) {
  const [expected,rel]=line.trim().split(/\s+/);
  const actual=hash(readFileSync(path.join(web,'..',rel)));
  if (expected!==actual) throw Error('Archive mismatch: '+rel);
  checked[rel]=actual;
}
const bundle=await requireArchive('esbuild').build({stdin:{
  contents:`
    export { findScenario } from './src/photometric/presets.ts';
    export { generateProceduralSplats } from './src/photometric/procedural.ts';
    export { CameraStarfieldRefiner } from './src/photometric/subsystems/camera-starfield.ts';
    export { tierBudgets } from './src/photometric/subsystems/galaxy-field.ts';
    export { compileBandLut } from './src/photometric/spectra.ts';
    export { cameraRotationMatrix, cameraScalePx } from './src/rosse-core/camera.ts';
    export { RADIATIVE_SPLAT_3D_FLOATS, SplatArchetype, SplatComponent } from './src/photometric/types.ts';`,
  resolveDir:web},bundle:true,write:false,format:'esm',platform:'node'});
const spec='data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64');
const m=await import(spec);
if(manifest.filters[2]!=='hst.acs.f814w') throw Error('F814W required in third slot');
const camera=manifest.camera;
const obs={distanceMpc:8.58,redshiftZ:0,presentMode:2,bandIds:manifest.filters,
           bandWavelengthsUm:[.6567,.6567,.8057],surveyPreset:'custom_bands'};
const {lut}=m.compileBandLut(obs);
const stride=m.RADIATIVE_SPLAT_3D_FLOATS;
writeFileSync(path.resolve(outArg,'band-LUT.f32'),rawBytes(lut));
const data={archivePath:web, archivedSourceSha256:checked,
            rasterManifestSha256:hash(readFileSync(manifestArg)),
            pinnedPackedHashesSha256:hash(readFileSync(priorArg)),
            obs,camera,scenePixelArcsec:manifest.scenePixelArcsec,
            cameraMatrix:Array.from(m.cameraRotationMatrix(camera)),cameraScalePx:m.cameraScalePx(camera),
            compiledLut:{file:'band-LUT.f32',sha256:hash(rawBytes(lut))},stride,archetypes:m.SplatArchetype,components:m.SplatComponent,seeds:{}};
for (const seed of [7,628,941]) {
  const params={...m.findScenario('spiral').params,seed,nFgStars:0};
  const gen=m.generateProceduralSplats(params);
  const packed=gen.splats.subarray(0,gen.count*stride);
  if (hash(rawBytes(packed))!==prior['spiral-'+seed]) throw Error('EXP-0039 macro mismatch: '+seed);
  const sf=new m.CameraStarfieldRefiner();
  const {baseStars,baseCount}=sf.setModel('full:'+JSON.stringify(params),gen.structureCtx,gen.resolvedStarLum1e6LsunR);
  const cap=baseCount>0 ? m.tierBudgets(params.qualityTier,false).octreeDynamicCap : 0;
  const dyn=new Float32Array(cap*stride);
  const W=new Float32Array(cap);
  const stats=sf.updateDynamicOctree(camera,dyn,W,0,cap,false);
  const paths={};
  for (const [kind,bytes] of Object.entries({roots:packed,base:baseStars,
       dynamic:dyn.subarray(0,stride*stats.dynamicPrimCount),
       dynamicWeights:W.subarray(0,stats.dynamicPrimCount)})) {
    const file=seed+'-'+kind+'.f32';
    writeFileSync(path.resolve(outArg,file),rawBytes(bytes));
    paths[kind]={file,sha256:hash(rawBytes(bytes))};
  }
  data.seeds[seed]={baseCount,macroCount:gen.count,cap,stats,paths,
                    resolvedStarLum1e6LsunR:gen.resolvedStarLum1e6LsunR};
}
console.log(JSON.stringify(data,null,2));
