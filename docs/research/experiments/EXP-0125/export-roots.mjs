import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {resolve} from 'node:path';

const web=resolve(process.argv[2]);
const require=createRequire(resolve(web,'package.json'));
const out=await require('esbuild').build({
  stdin:{resolveDir:web,contents:`
  export {findScenario} from './src/photometric/presets.ts';
  export {generateProceduralSplats} from './src/photometric/procedural.ts';
  `},bundle:true,platform:'node',format:'esm',write:false,
});
const api=await import('data:text/javascript;base64,'+Buffer.from(out.outputFiles[0].contents).toString('base64'));
const candidates=[
  {galaxy_seed:628,preset:'spiral',requestedSlot:3027},
  {galaxy_seed:7,preset:'spiral'},
  {galaxy_seed:941,preset:'barred'},
];
const rows=candidates.map(({galaxy_seed,preset,requestedSlot})=>{
  const model=api.generateProceduralSplats({...api.findScenario(preset).params,seed:galaxy_seed,nFgStars:0});
  const splats=model.splats;
  const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
  const hii=[];
  for(let slot=0;slot<model.count;slot++){
    const i=slot*16;
    if(((words[i+3]>>>20)&7)===2)hii.push(slot);
  }
  assert(hii.length>0);
  const slot=requestedSlot??hii.reduce((a,b)=>splats[16*a+12]>=splats[16*b+12]?a:b);
  assert(hii.includes(slot));
  const at=slot*16;
  const source_seed=words[at+15];
  const detail_half_word=words[at+14]>>>16;
  assert.equal(detail_half_word,15688);
  const phase_seed=(source_seed^(Math.imul(slot,747796405)+galaxy_seed))>>>0;
  return {galaxy_seed,preset,slot,source_seed,phase_seed,detail_half_word,hii_count:hii.length,
    packed_sha256:createHash('sha256').update(new Uint8Array(splats.buffer,splats.byteOffset,splats.byteLength)).digest('hex'),
    packed_scale:Array.from(splats.subarray(at+4,at+7)),
    selection:requestedSlot===undefined?'largest packed H II log amplitude':'EXP-0121 non-textured witness slot'};
});
console.log(JSON.stringify(rows,null,2));
