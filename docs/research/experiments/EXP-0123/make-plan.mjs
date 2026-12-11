import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
const web=resolve(here,'stock/web');
const {build}=createRequire(resolve(web,'package.json'))('esbuild');
const built=await build({stdin:{resolveDir:web,contents:`
export {findScenario} from './src/photometric/presets.ts';
export {generateProceduralSplats} from './src/photometric/procedural.ts';
`},bundle:true,platform:'node',format:'esm',write:false});
const api=await import('data:text/javascript;base64,'+Buffer.from(built.outputFiles[0].contents).toString('base64'));
const archive=JSON.parse(readFileSync(resolve(here,'archive-exp0118.json')));
const camera=JSON.parse(readFileSync(resolve(here,'archive-camera.json'))).camera;
const presets=[
  {seed:628,preset:'spiral',dist:8.58,zooms:[4,5,48,64]},
  {seed:7,preset:'spiral',dist:8.58,zooms:[12]},
  {seed:941,preset:'barred',dist:8.58,zooms:[12]},
];
const cases=[];
for(const {seed,preset,dist,zooms} of presets) {
  const p={...api.findScenario(preset).params,seed,nFgStars:0};
  const d=api.generateProceduralSplats(p).splats;
  const words=new Uint32Array(d.buffer,d.byteOffset,d.length);
  let top=-1;
  for(let i=0;i<d.length;i+=16) {
    if (((words[i+3]>>>20)&7)!==2) continue;
    if (top<0||d[i+12]>d[top+12]) top=i;
  }
  if(top<0) throw Error('Preset contains no H II source');
  const target={slot:top/16,seedId:words[top+15],xyz:Array.from(d.subarray(top,top+3))};
  cases.push({id:`${seed}-wide`,seed,preset,dist,camera,stages:['raster'],
    archivedRasterSha256:seed===628?archive.stockFarSha256:null});
  for(const zoom of zooms) {
    const controls=seed===628?archive.cases[String(zoom)]:null;
    const cam=controls?.camera??{...camera,zoom,panGal:target.xyz,inclDeg:seed===941?63:22};
    cases.push({id:`${seed}-z${zoom}`,seed,preset,dist,camera:cam,
      stages:[5,12,48].includes(zoom)?['raster','scene']:['raster'],
      target:seed===628?{slot:3418,xyz:cam.panGal}:target,
      archivedRasterSha256:controls?.captures.stock.sha256??null});
  }
}
const plan={commit:readFileSync(resolve(here,'source-head.txt'),'utf8').trim(),
  bands:archive.bandIds,wavelengths:[.6567,.6567,.8057],cases};
writeFileSync(resolve(here,'capture-plan.json'),JSON.stringify(plan,null,2)+'\n');
