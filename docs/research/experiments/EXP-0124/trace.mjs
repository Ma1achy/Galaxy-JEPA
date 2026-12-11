/** Trace archived H II sampler identity without writing any source file. */
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import path from 'node:path';

const [webArg,sourceManifest]=process.argv.slice(2);
const web=path.resolve(webArg);
const sha=b=>createHash('sha256').update(b).digest('hex');
const original=readFileSync(sourceManifest);
for(const line of original.toString().trim().split('\n')){
  const [hash,relative]=line.trim().split(/\s+/);
  assert.equal(sha(readFileSync(path.join(web,'..',relative))),hash,relative);
}

function once(src,before,after){
  assert.equal(src.split(before).length,2,'Unrecognized source marker: '+before);
  return src.replace(before,after);
}

const req=createRequire(path.join(web,'package.json'));
const out=await req('esbuild').build({
  bundle:true,write:false,platform:'node',format:'esm',
  stdin:{resolveDir:web,contents:[
    "export { generateProceduralSplats } from './src/photometric/procedural.ts';",
    "export { findScenario } from './src/photometric/presets.ts';",
    "export { evalSpiralKinematics, spiralArmAngleAtR } from './src/photometric/subsystems/galaxy-field.ts';",
    "export { RADIATIVE_SPLAT_3D_FLOATS, SplatComponent, SplatArchetype } from './src/photometric/types.ts';",
  ].join('\n')},
  plugins:[{name:'trace-only',setup(build){
    build.onLoad({filter:/(galaxy-field|hii-nebulae)\.ts$/},(args)=>{
      let code=readFileSync(args.path,'utf8');
      if(args.path.endsWith('galaxy-field.ts')){
        const marker='      const kinG = evalSpiralKinematics(ctxObj, r1);';
        code=once(code,marker,'      globalThis.__exp124.parents.push({gma:g,armIdx,mode:hubMode,r:r1,phi:phi1,tangent:tang1});\n'+marker);
      } else {
        const inserts=[
          ['    const id = 10000 + i;',
           '    const id = 10000 + i;\n    let trialRoute = "other";\n    let trialHub = null;\n    let trialOffsets = null;'],
          ['          const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;',
           '          trialRoute = "flocc";\n          const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;'],
          ['          const hub = sampleSfComplexHub(ctx, u1)!;',
           '          trialRoute = "hub";\n          const uniform = globalThis.__exp124.mode === "uniform_hub";\n          const originalHub = sampleSfComplexHub(ctx, u1)!;\n          const hub = uniform ? ctx.sfComplexes[Math.min(ctx.sfComplexes.length-1,Math.floor(u1*ctx.sfComplexes.length))]! : globalThis.__exp124.mode === "tempered_hub" ? globalThis.__exp124.tempered(ctx,originalHub,u1) : originalHub;'],
          ['          const dPar = rLoc * Math.cos(thLoc) * 1.48 + g1 * hub.radius * 0.22;',
           '          const isotropic = globalThis.__exp124.mode === "isotropic_offsets";\n          const dPar = rLoc * Math.cos(thLoc) * (isotropic ? Math.sqrt(1.48*0.64) : 1.48) + g1 * hub.radius * (isotropic ? Math.sqrt(0.22*0.16) : 0.22);'],
          ['          const dPerp = rLoc * Math.sin(thLoc) * 0.64 + g3 * hub.radius * 0.16;',
           '          const dPerp = rLoc * Math.sin(thLoc) * (isotropic ? Math.sqrt(1.48*0.64) : 0.64) + g3 * hub.radius * (isotropic ? Math.sqrt(0.22*0.16) : 0.16);\n          trialHub = ctx.sfComplexes.indexOf(hub);\n          trialOffsets = {rHub:hub.rShock,phiHub,hubRadius:hub.radius,dPar,dPerp,rLoc};'],
          ['          const sIdx = i % ctx.spurs.length;',
           '          trialRoute = "spur";\n          const sIdx = i % ctx.spurs.length;'],
          ['          const armK = i % ctx.armsEff;',
           '          trialRoute = "direct_arm";\n          const armK = i % ctx.armsEff;'],
          ['      const o = i * HII_STRIDE;',
           '      globalThis.__exp124.points[i] = {id:50000+i,trialRoute,trialHub,trialOffsets,rAge:age,rDrawInput:u1,branchSelect:u2,weight,individualDrawRadius:Math.hypot(x,y)};\n      const o = i * HII_STRIDE;'],
        ];
        for(const [before,after] of inserts) code=once(code,before,after);
      }
      return {contents:code,loader:'ts'};
    });
  }}],
});
const api=await import('data:text/javascript;base64,'+Buffer.from(out.outputFiles[0].contents).toString('base64'));
const result={source_manifest_sha256:sha(original),rows:{}};
// Redistribute mass across distinct GMAs inside each unchanged inherited mode/arm/radial cell.
// Keep the within-GMA proportions. Invert the same draw's conditional coordinate.
function conditionalTemper(ctx,original,u) {
  const list=ctx.sfComplexes;
  const index=list.indexOf(original);
  const parents=globalThis.__exp124.parents;
  const originalParent=parents[Math.floor(index/9)];
  const cell=Math.floor(original.rShock/.30);
  const parentMass=new Map();
  const peers=[];
  const globalLo=index>0?ctx.sfComplexCdf[index-1]:0;
  const unit=(u-globalLo)/Math.max(ctx.sfComplexCdf[index]-globalLo,1e-12);
  let position=0;
  let oldTotal=0;
  for(const [j,hub] of list.entries()){
    const g=Math.floor(j/9), parent=parents[g];
    if(parent.mode!==originalParent.mode || parent.armIdx!==originalParent.armIdx || Math.floor(hub.rShock/.30)!==cell) continue;
    if(j<index) position+=hub.massWeight;
    oldTotal+=hub.massWeight;
    parentMass.set(g,(parentMass.get(g)??0)+hub.massWeight);
    peers.push([g,hub]);
  }
  if(parentMass.size<2) return original;
  position=(position+Math.min(Math.max(unit,0),1)*original.massWeight)/oldTotal;
  const total=[...parentMass.values()].reduce((cum,m)=>cum+Math.sqrt(m),0);
  let acc=0;
  for(const [g,hub] of peers){
    acc+=hub.massWeight/Math.sqrt(parentMass.get(g));
    if(acc>=position*total) return hub;
  }
  return peers.at(-1)[1];
}

for(const seed of [7,628,941]){
  result.rows[seed]={};
  for(const mode of ['trace','isotropic_offsets','uniform_hub','tempered_hub']){
    globalThis.__exp124={mode,parents:[],points:[],tempered:conditionalTemper};
    const params={...api.findScenario('spiral').params,seed,nFgStars:0};
    const {structureCtx:ctx,splats}=api.generateProceduralSplats(params);
    const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
    const classified=[];
    for(let i=0;i<splats.length;i+=api.RADIATIVE_SPLAT_3D_FLOATS){
      const component=words[i+3]>>>8&15,archetype=words[i+3]>>>20&7;
      if(component!==api.SplatComponent.CLUMP||archetype!==api.SplatArchetype.HII_NEBULA) continue;
      const uid=words[i+15];
      const {trialHub,trialRoute,...trace}=globalThis.__exp124.points[uid-50000];
      assert.equal(uid,trace.id);
      const parent=trialHub===null?null:globalThis.__exp124.parents[Math.floor(trialHub/9)];
      const xyz=Array.from(splats.subarray(i,i+3));
      const r=Math.hypot(xyz[0],xyz[1]),phi=Math.atan2(xyz[1],xyz[0]);
      const wrap=(d)=>Math.atan2(Math.sin(d),Math.cos(d));
      const kin=api.evalSpiralKinematics(ctx,r);
      const dust=Array.from({length:ctx.armsEff},(_,j)=>api.spiralArmAngleAtR(ctx,j,r,kin.dustPhaseRad));
      const phaseHii=kin.dustPhaseRad+kin.driftPerUnitTime*(0.20+10**(trace.rAge-6)*.05);
      const against=Array.from({length:ctx.armsEff},(_,j)=>api.spiralArmAngleAtR(ctx,j,r,phaseHii));
      const delta=phase=>wrap(phi-phase);
      let tangentSlope=null;
      if(parent?.mode===0) {
        const phiAt=rr=>{
          const k=api.evalSpiralKinematics(ctx,rr);
          return api.spiralArmAngleAtR(ctx,parent.armIdx,rr,
                k.dustPhaseRad+k.driftPerUnitTime*(0.20+10**(trace.rAge-6)*.05));
        };
        tangentSlope=wrap(phiAt(r*Math.exp(.0001))-phiAt(r*Math.exp(-.0001)))/.0002;
      }
      classified.push({uid,xyz,r,phi,trialRoute,trialHub,parent_gma:parent?.gma??null,
        parent_arm:parent?.armIdx??null,parent_mode:parent?.mode??null,dust_main_near_delta:Math.min(...dust.map(x=>Math.abs(delta(x)))),
        propagated_main_near_delta:Math.min(...against.map(x=>Math.abs(delta(x)))),
        signed_delta_parent_main:parent?.mode===0?delta(against[parent.armIdx]):null,tangentSlope,
        traced_hub_offsets:trace.trialOffsets,weight:trace.weight});
    }
    assert.equal(classified.length,704);
    assert.equal(ctx.sfComplexes.length,9*globalThis.__exp124.parents.length);
    result.rows[seed][mode]={all_packed_sha256:sha(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength)),
      armStrength:params.armStrength,parent_rows:globalThis.__exp124.parents,spurs:ctx.spurs.length,arms:ctx.armsEff,
      cdf:Array.from(ctx.sfComplexCdf),centres:classified};
  }
}
console.log(JSON.stringify(result));
