import path from 'node:path';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const web=path.resolve(process.argv[2] ?? '.worktrees/s0-splats/web');
const require=createRequire(path.join(web,'package.json'));
const result=await require('esbuild').build({stdin:{
  contents:`
  export { findScenario } from './src/photometric/presets.ts';
  export { gmaDiagnostics, buildGalaxyStructureContext, evalSpiralPotentialResponse, evalSpiralResponse, evalSpiralKinematics, spiralArmAngleAtR } from './src/photometric/subsystems/galaxy-field.ts';`,
  resolveDir:web},bundle:true,write:false,format:'esm',platform:'node',
  plugins:[{name:'capture-main-gma-geometry',setup(build){
    build.onLoad({filter:/galaxy-field\.ts$/},({path:source})=>{
      const code=readFileSync(source,'utf8');
      const insert=[['export function buildGalaxyStructureContext(params: ProceduralGalaxyParams): GalaxyStructureContext {',
        'export const gmaDiagnostics = [];\nexport function buildGalaxyStructureContext(params: ProceduralGalaxyParams): GalaxyStructureContext {\n  gmaDiagnostics.length = 0;'],
       ['      const scaleR1 =', '      gmaDiagnostics.push({g, armIdx, hubMode, r:r1, phi:phi1, w:m1});\n      const scaleR1 =']];
      let modified=code;
      for(const [value,replacement] of insert){
        if(modified.split(value).length!==2) throw Error('Diagnostic source marker must occur exactly once: '+value);
        modified=modified.replace(value,replacement);
      }
      return {contents:modified,loader:'ts'};
    });
  }}]});
const m=await import('data:text/javascript;base64,'+ Buffer.from(result.outputFiles[0].contents).toString('base64'));
const wrap=d=>Math.atan2(Math.sin(d), Math.cos(d));
const numericallyNearest=(ctx,x,y,shock,pinnedArm)=>{
  const R=Math.hypot(x,y);
    const family=pinnedArm==null ? [0,1] : [pinnedArm];
  let best=null;
  for(const arm of family){
    const distAt = (u) => {
      const r=R*Math.exp(u);
      const kin=shock ? m.evalSpiralKinematics(ctx,r).dustPhaseRad : 0;
      const a=m.spiralArmAngleAtR(ctx,arm,r,kin);
      return Math.hypot(x-r*Math.cos(a),y-r*Math.sin(a));
    };
    let brU=0, brD=Infinity;
    const delta=.008;
    for(let s=-110;s<=110;s++){
      const d=distAt(s*delta);
      if(d<brD){ brD=d; brU=s*delta; }
    }
    let lo=brU-delta, hi=brU+delta;
    for(let k=0;k<24;k++){
      const u=lo+(hi-lo)/3, v=hi-(hi-lo)/3;
      if(distAt(u)<distAt(v)) hi=v;
      else lo=u;
    }
    const d=distAt((lo+hi)/2);
    if(best===null||d<best.d) best={d,arm};
  }
  return best.d;
};
const quant=(values,field)=>{
 const arr=values.filter(v=>v.w>0).sort((a,b)=>a[field]-b[field]);
 const total=arr.reduce((sum,item)=>sum+item.w,0);
 if(!arr.length) return null;
 return [.16,.5,.84].map(q=>{
   let sum=0;
   return arr.find(item=>(sum+=item.w)>=q*total)[field];
 });
};
const radii=[.75,1,1.5,2,2.4];
const seeds=[628,7,941];
const sourceHashes=Object.fromEntries(['src/photometric/subsystems/galaxy-field.ts','src/photometric/presets.ts','src/photometric/subsystems/hii-nebulae.ts','src/photometric/subsystems/star-clusters.ts'].map(rel=>[rel,createHash('sha256').update(readFileSync(path.join(web,rel))).digest('hex')]));
const data={sourceHashes,design:'Current live CPU model. Panel parameters are established experimental controls, independent of archive capture settings.',seeds:{},test:'Same radii, same weights, one random rotation per nine-child GMA (test preserves ring occupancy and GMA coherence).'};
for(const seed of seeds){
 const params={...m.findScenario('spiral').params,seed};
 const ctx=m.buildGalaxyStructureContext(params);
 const hubRows = ctx.sfComplexes.map((h,i)=>{
   const shock=m.evalSpiralKinematics(ctx,h.rShock).dustPhaseRad;
   const ref=m.spiralArmAngleAtR(ctx,h.armIdx,h.rShock,shock);
   const off=wrap(h.phiShock-ref);
   const randPhi=2*Math.PI*((Math.sin((Math.floor(i/9)+311)*12345.678+seed)*37000+1e6)%1);
   return {g:Math.floor(i/9),r:h.rShock,phi:h.phiShock,w:h.massWeight,primary:!h.isSpurOrBranch,
     angOff:Math.abs(off),
     intrinsic:numericallyNearest(ctx,h.rShock*Math.cos(h.phiShock),h.rShock*Math.sin(h.phiShock),true),
     random:numericallyNearest(ctx,h.rShock*Math.cos(h.phiShock+randPhi),h.rShock*Math.sin(h.phiShock+randPhi),true)};
 });
 const rings=radii.map(r=>{
  return [0,1].map(a=>{
    const p=m.spiralArmAngleAtR(ctx,a,r);
    const old0=m.evalSpiralPotentialResponse(ctx,r,p);
    const young0=m.evalSpiralResponse(ctx,r,p).ridge;
    const old=[null,null], young=[null,null];
    for(let i=1;i<=840;i++){
      const d=i*.001;
      for(let s of [0,1]){
        const p1=p+d*(s===0?-1:1);
        if(old[s]===null&&m.evalSpiralPotentialResponse(ctx,r,p1)<.5*old0) old[s]=d;
        if(young[s]===null&&m.evalSpiralResponse(ctx,r,p1).ridge<.5*young0) young[s]=d;
      }
    }
    const step=1e-4;
    const slope=(m.spiralArmAngleAtR(ctx,a,r*Math.exp(step))-m.spiralArmAngleAtR(ctx,a,r*Math.exp(-step)))/(2*step);
    const normalScale=r/Math.hypot(1,slope);
    return {arm:a,r,oldHalfOffsetsRad:old,youngHalfOffsetsRad:young,
      oldLocalFwhm:old.includes(null)?null:(old[0]+old[1])*normalScale,
      youngLocalFwhm:young.includes(null)?null:(young[0]+young[1])*normalScale};
  });
 }).flat();
 const range=hubRows.filter(h=>h.r>=.74&&h.r<=2.4);
 const primaryGmas=m.gmaDiagnostics.filter(g=>g.hubMode===0 && g.r>=.74 && g.r<=2.4).map(g=>({
    ...g,intrinsic:numericallyNearest(ctx,g.r*Math.cos(g.phi),g.r*Math.sin(g.phi),true,g.armIdx)
 }));
 const childOffsets=range.filter(h=>h.primary).map(h=>{
   const g=m.gmaDiagnostics[h.g];
   const chord=Math.hypot(h.r*Math.cos(h.phi)-g.r*Math.cos(g.phi),h.r*Math.sin(h.phi)-g.r*Math.sin(g.phi));
   return {...h,chord};
 });
 const primary=range.filter(h=>h.primary);
 data.seeds[seed]={nPrimaryGmas:primaryGmas.length,primaryGmaIntrinsicDistancesH_R_q16_50_84:quant(primaryGmas,'intrinsic'),primaryChildParentChordH_R_q16_50_84:quant(childOffsets,'chord'),totalHubs:hubRows.length,radialPopulation:range.length,radialPrimary:primary.length,
     primaryWeightShare:primary.reduce((s,x)=>s+x.w,0)/range.reduce((s,x)=>s+x.w,0),
     allHubOffsetsH_R_q16_50_84:quant(range,'intrinsic'),
     allNullOffsetsH_R_q16_50_84:quant(range,'random'),
     primaryHubOffsetsH_R_q16_50_84:quant(primary,'intrinsic'),
     primaryNullOffsetsH_R_q16_50_84:quant(primary,'random'),
     primaryHubAngularOffsetsRad_q16_50_84:quant(primary,'angOff'),rings};
}
console.log(JSON.stringify(data,null,2));
