import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import path from 'node:path';

const [webPath,hashFile,manifestFile]=process.argv.slice(2);
const web=path.resolve(webPath);
const read=p=>readFileSync(p);
const sha=b=>createHash('sha256').update(b).digest('hex');
const records=read(hashFile).toString().trim().split('\n');
for(const line of records) {
  const [expected,relative]=line.trim().split(/\s+/);
  assert.equal(sha(read(path.join(web,'..',relative))),expected,relative);
}
const manifest=JSON.parse(read(manifestFile));
const {camera:capture}=manifest;
assert.equal(capture.persp,0);
assert.equal(capture.autoPersp,false);
assert.deepEqual(capture.panGal,[0,0,0]);
const requireClean=createRequire(path.join(web,'package.json'));
const {outputFiles}=await requireClean('esbuild').build({stdin:{contents:`
export { findScenario } from './src/photometric/presets.ts';
export { generateProceduralSplats } from './src/photometric/procedural.ts';
export { RADIATIVE_SPLAT_3D_FLOATS, SplatComponent, SplatArchetype } from './src/photometric/types.ts';
export { projectPoint3DToScreen } from './src/rosse-core/camera.ts';
`,resolveDir:web},bundle:true,write:false,platform:'node',format:'esm'});
const api=await import('data:text/javascript;base64,'+Buffer.from(outputFiles[0].contents).toString('base64'));
const rows={};
const config=api.findScenario('spiral').params;
for(const seed of [7,628,941]) {
  const {structureCtx, splats, count}=api.generateProceduralSplats({...config,seed,nFgStars:0});
  const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
  const centres=[];
  const positiveNebularFlagByPackedComponent={};
  for(let i=0;i<splats.length;i+=api.RADIATIVE_SPLAT_3D_FLOATS) {
    const component=(words[i+3]>>>8)&15;
    const arch=(words[i+3]>>>20)&7;
    if(splats[i+7]>0) {
      const category=component+':'+arch;
      positiveNebularFlagByPackedComponent[category]=(positiveNebularFlagByPackedComponent[category]??0)+1;
    }
    if(component!==api.SplatComponent.CLUMP || arch!==api.SplatArchetype.HII_NEBULA) continue;
    const xyz=Array.from(splats.subarray(i,i+3));
    const projection=api.projectPoint3DToScreen(capture,...xyz).slice(0,2);
    centres.push({id:words[i+15],xyz,projection,
      sigma:Array.from(splats.subarray(i+4,i+7)),q:Array.from(splats.subarray(i+8,i+12))});
  }
  assert.equal(centres.length,new Set(centres.map(c=>c.id)).size);
  assert.equal(centres.length,new Set(centres.map(c=>JSON.stringify(c.xyz))).size);
  assert(centres.every(c=>c.id>=50000 && c.id<51000));
  const anchorIds=new Set(centres.map(c=>JSON.stringify(c.xyz)));
  const giant=structureCtx.anchors.filter(a=>a.kind===2);
  assert(giant.every(a=>anchorIds.has(JSON.stringify([a.x,a.y,a.z]))));
  rows[seed]={full_packed_sha256:sha(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength)),
    macro_count:count,giant_anchor_subset_count:giant.length,macro_nebular_flags:positiveNebularFlagByPackedComponent,centres};
}
console.log(JSON.stringify({source_manifest_sha256:sha(read(hashFile)),camera_manifest_sha256:sha(read(manifestFile)),
  source_manifest_files_verified:records.length,rows}));
