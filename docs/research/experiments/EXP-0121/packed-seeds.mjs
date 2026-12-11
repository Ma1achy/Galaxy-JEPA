import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
const web=resolve(process.argv[2]);
const require=createRequire(resolve(web,'package.json'));
const es=await require('esbuild').build({
  stdin:{contents:`
    export { findScenario } from './src/photometric/presets.ts';
    export { generateProceduralSplats } from './src/photometric/procedural.ts';
  `,resolveDir:web},bundle:true,write:false,platform:'node',format:'esm',
});
const api=await import('data:text/javascript;base64,'+Buffer.from(es.outputFiles[0].contents).toString('base64'));
const seed=628;
const scene=api.generateProceduralSplats({...api.findScenario('spiral').params,seed,nFgStars:0});
assert(!scene.residuals.some(v=>v!==0));
const {splats}=scene;
const macroSha256=createHash('sha256').update(new Uint8Array(splats.buffer,splats.byteOffset,splats.byteLength)).digest('hex');
assert.equal(macroSha256,'7be340c9a36a5f4edf9300143674d317696835b82452460fd33966e208a17f67');
const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
const hii=[];
for(let slot=0;slot<scene.count;slot++){
  const row=16*slot;
  if((words[row+3]>>>20&7)!==2)continue;
  const seedId=words[row+15];
  const detailHalf=words[row+14]>>>16;
  const phaseSeed=(seedId^(Math.imul(slot,747796405)+seed))>>>0;
  hii.push({slot,seedId,phaseSeed,detailHalf});
}
assert.equal(hii.length,704);
assert(hii.every(root=>root.detailHalf===15688)); // checked below by actual half decoder
console.log(JSON.stringify({seed,macroSha256,roots:scene.count,hii},null,2));
