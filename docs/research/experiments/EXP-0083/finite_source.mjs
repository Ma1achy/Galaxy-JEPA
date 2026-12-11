import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';

const [webArg, manifestPath, measurementPath] = process.argv.slice(2);
const web=path.resolve(webArg);
const fromWeb=createRequire(path.join(web,'package.json'));
const digest=data=>createHash('sha256').update(data).digest('hex');
const expected=readFileSync(manifestPath,'utf8').trim().split('\n');
const archivedWitness={};
for (const line of expected) {
  const [hash,rel]=line.trim().split(/\s+/);
  const current=digest(readFileSync(path.join(web,'..',rel)));
  const matches=hash===current;
  archivedWitness[rel]={capture:hash,current,matches};
  if (!matches && ![
    'web/src/main.ts','web/src/photometric/renderer.ts','web/src/rosse-core/camera.ts',
  ].includes(rel)) {
    throw new Error('An archived generator dependency differs: '+rel);
  }
}
const bundle=await fromWeb('esbuild').build({stdin:{
  contents:`
  export { findScenario } from './src/photometric/presets.ts';
  export { generateProceduralSplats } from './src/photometric/procedural.ts';
  export { evalSpiralPotentialResponse, evalSpiralResponse, evalSpiralKinematics, spiralArmAngleAtR, primaryParents } from './src/photometric/subsystems/galaxy-field.ts';
  export { RADIATIVE_SPLAT_3D_FLOATS, SplatComponent, SplatArchetype } from './src/photometric/types.ts';
  export { default as table } from './src/photometric/default_sed_v2.json';`,
  resolveDir:web},bundle:true,write:false,format:'esm',platform:'node',plugins:[{name:'record-primary-gma',setup(build){
  build.onLoad({filter:/galaxy-field\.ts$/},({path:source})=>{
    let code=readFileSync(source,'utf8');
    const hooks=[
      ['export function buildGalaxyStructureContext(params: ProceduralGalaxyParams): GalaxyStructureContext {',
        'export const primaryParents = [];\nexport function buildGalaxyStructureContext(params: ProceduralGalaxyParams): GalaxyStructureContext {\n  primaryParents.length = 0;'],
      ['      const scaleR1 =',
        '      if (hubMode === 0) primaryParents.push({id:gId, arm:armIdx, r:r1, phi:phi1, weight:m1});\n      const scaleR1 ='],
    ];
    for (const [token,output] of hooks) {
      if(code.split(token).length!==2) throw new Error('Unexpected trace marker: '+token);
      code=code.replace(token,output);
    }
    return {contents:code,loader:'ts'};
  });
}}]});
const model=await import('data:text/javascript;base64,'+Buffer.from(bundle.outputFiles[0].contents).toString('base64'));
const scene=model.findScenario('spiral').params;
const polar=JSON.parse(readFileSync(measurementPath,'utf8'));
const radiusArcsec=polar.radius_arcsec;
const hr=polar.arcsec_per_disc_scale;
const theta=Array.from({length:360},(_,i)=>i*Math.PI/180);
const table=model.table;
const gridAge=table.grids.log10_age_yr;
const gridZ=table.grids.log10_z_solar;
const iBand=table.bands['hst.acs.f814w'].star_cont_by_z[0];
const haBand=table.bands['hst.wfc3.f657n'].star_neb_delta_by_z[0];

function bracket(grid,x) {
  let i=0;
  while(i<grid.length-2 && x>grid[i+1]) i++;
  return [i,Math.max(0,Math.min(1,(x-grid[i])/(grid[i+1]-grid[i])))];
}
function interp(a,z,age){
  const [i,f]=bracket(gridZ,z);
  const [j,g]=bracket(gridAge,age);
  return (1-f)*((1-g)*a[i][j]+g*a[i][j+1])+f*((1-g)*a[i+1][j]+g*a[i+1][j+1]);
}
function half(w) {
  const e=(w>>>10)&31, m=w&1023;
  if (e===31) throw new Error('Non-finite half payload');
  return (w&0x8000?-1:1)*(e ? (m+1024)*2**(e-25) : m*2**-24);
}

const rows={};
for(const seed of [7,628,941,731,1709,2531]){
  const result=model.generateProceduralSplats({...scene,seed,nFgStars:0});
  const ctx=result.structureCtx;
  const radii=Array.from({length:601},(_,i)=>.1+2.5*i/600);
  const curves=ctx.arms.map((_,k)=>radii.map(r=>[r,model.spiralArmAngleAtR(ctx,k,r)]));
  const splats=result.splats;
  const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
  const packed=[];
  for(let i=0;i<splats.length;i+=model.RADIATIVE_SPLAT_3D_FLOATS){
    const pop=words[i+3];
    const component=(pop>>>8)&15;
    const arch=(pop>>>20)&7;
    const disc=component===model.SplatComponent.DISC && arch===model.SplatArchetype.DIFFUSE_STELLAR;
    const hii=component===model.SplatComponent.CLUMP && arch===model.SplatArchetype.HII_NEBULA;
    if(!disc&&!hii) continue;
    const id=words[i+15];
    const u=words[i+13];
    const age=half(u&65535), z=half(u>>>16);
    const logAmp=splats[i+12];
    const lum=logAmp>20 ? logAmp : Math.log1p(Math.exp(logAmp));
    const neb=Math.max(0,Math.min(1,splats[i+7]));
    const group = hii ? 'hii' : age>=8.95 ? 'mature_disc' : 'younger_disc';
    packed.push({
      id,group, age, xyz:[splats[i],splats[i+1],splats[i+2]],
      sigma:[splats[i+4],splats[i+5],splats[i+6]],
      q:Array.from(splats.subarray(i+8,i+12)),
      continuum:disc?lum*interp(iBand,z,age):0,
      line: Math.max(0,lum*neb*interp(haBand,z,age)),
    });
  }
  rows[seed]={parents:structuredClone(model.primaryParents),curves,pitchDeg:scene.pitchDeg,packed,allPackedMacroSha256:digest(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength)),
              macroCount:result.count, coreRot:ctx.rCoreRot, omegaPattern:ctx.omegaPattern, winding:ctx.winding};
}
console.log(JSON.stringify({
  witness:'Unconvolved TypeScript arm response and packed macro-source CPU witness',
  baselineManifestPath:path.resolve(manifestPath), baselineManifestSha256:digest(readFileSync(manifestPath)),
  parentMeasurementsPath:path.resolve(measurementPath), parentMeasurementsSha256:digest(readFileSync(measurementPath)),
  archivedWitness, radiusArcsec, hr, theta, rows,
}));
