import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
const here=dirname(fileURLToPath(import.meta.url));
const load=p=>JSON.parse(readFileSync(resolve(here,p)));
const hash=b=>createHash('sha256').update(b).digest('hex');
const bytes=b=>Buffer.from(b.buffer,b.byteOffset,b.byteLength);
const prior=load('exp0094-inputs.json');
const origin=load('ancestry/cpu-replay.json');
for(const line of readFileSync(resolve(here,'control-source.sha256'),'utf8').trim().split('\n')){
  const [digest,rel]=line.split(/\s+/);
  assert.equal(hash(readFileSync(resolve(here,'control',rel))),digest);
}
const web=resolve(here,'control/web');
const require=createRequire(resolve(web,'package.json'));
const build=await require('esbuild').build({stdin:{resolveDir:web,contents:`
 export {findScenario} from './src/photometric/presets.ts';
 export {generateProceduralSplats} from './src/photometric/procedural.ts';
 export {CameraStarfieldRefiner} from './src/photometric/subsystems/camera-starfield.ts';
 export {evalSpiralKinematics,spiralArmAngleAtR} from './src/photometric/subsystems/galaxy-field.ts';
`},bundle:true,write:false,format:'esm',platform:'node'});
const api=await import('data:text/javascript;base64,'+Buffer.from(build.outputFiles[0].contents).toString('base64'));
const half=w=>{
  const exp=(w>>>10)&31, mant=w&1023;
  assert(exp!==31);
  return (w&32768?-1:1)*(exp ? 2**(exp-15)*(1+mant/1024) : mant*2**-24);
};
const phaseError=(a,b)=>Math.abs(Math.atan2(Math.sin(a-b),Math.cos(a-b)));
const q=(a,p)=>a.slice().sort((u,v)=>u-v)[Math.round((a.length-1)*p)];
const manifest={source:'EXP-0067 archived 51-source checks',mode:'post-packing XY rotation only',ageThresholdLogYr:7,
  sidecarColumns:['ordinal','analyticArm','rHr','oldClockMyr','packedAgeMyr','driftRadPerClockUnit',
    'stockXDbl','stockYDbl','signedDeltaRad','birthPhase'],
  results:{}};
for(const seed of [7,628,941]){
  const rec=origin.seeds[seed];
  const params={...api.findScenario('spiral').params,seed,nFgStars:0};
  assert.deepEqual(params,rec.params);
  // At full phase placement these fixture parameters make the phase shift a pure rotation.
  assert(params.armStrength>=.38 && (params.lopsidedM1??0)===0 && (params.ramPressure??0)===0);
  const model=api.generateProceduralSplats(params);
  assert.equal(hash(bytes(model.splats.subarray(0,model.count*16))),rec.roots.sha256);
  const sf=new api.CameraStarfieldRefiner();
  const {baseStars,baseCount}=sf.setModel('full:'+JSON.stringify(params),model.structureCtx,model.resolvedStarLum1e6LsunR);
  const baselineHash=hash(bytes(baseStars));
  assert.equal(baselineHash,rec.base.sha256);
  assert.equal(baseCount,26000);
  const traceRaw=readFileSync(resolve(here,'ancestry',rec.traceFile));
  assert.equal(hash(traceRaw),rec.traceSha256);
  const trace=new Float64Array(traceRaw.buffer,traceRaw.byteOffset,traceRaw.byteLength/8);
  const words=new Uint32Array(baseStars.buffer,baseStars.byteOffset,baseStars.length);
  const target=[];
  let phaseBirthError=0,phaseOldError=0,zeroDriftError=0,maxRadiusError=0;
  const shifts=[];
  const rotate=(x,y,shift)=>[x*Math.cos(shift)-y*Math.sin(shift),x*Math.sin(shift)+y*Math.cos(shift)];
  function intervention(enabled){
    const copy=new Float32Array(baseStars);
    if(!enabled)return copy;
    for(let i=0;i<baseCount;i++){
      const at=i*16, src=i*14;
      assert.equal(words[at+15],200000+trace[src]);
      const ageLog=half(words[at+13]&65535);
      if(trace[src+1]!==3||ageLog>=7) continue;
      const ageMyr=10**(ageLog-6), oldClock=trace[src+4], arm=trace[src+3];
      const x=trace[src+10],y=trace[src+11],r=Math.hypot(x,y);
      const kin=api.evalSpiralKinematics(model.structureCtx,r);
      const jitter=trace[src+6]-trace[src+5];
      const draw=(clock,drift)=>api.spiralArmAngleAtR(model.structureCtx,arm,r,
        kin.dustPhaseRad+drift*(.24+clock*.03))+jitter;
      const actualOld=Math.atan2(y,x);
      phaseOldError=Math.max(phaseOldError,phaseError(draw(oldClock,kin.driftPerUnitTime),actualOld));
      const k=kin.driftPerUnitTime;
      const delta=k*.03*(ageMyr-oldClock);
      const birthPosition=rotate(x,y,-k*.03*oldClock);
      const actualBirth=Math.atan2(birthPosition[1],birthPosition[0]);
      phaseBirthError=Math.max(phaseBirthError,phaseError(draw(0,k),actualBirth));
      zeroDriftError=Math.max(zeroDriftError,phaseError(draw(oldClock,0),draw(ageMyr,0)));
      [copy[at],copy[at+1]]=rotate(x,y,delta);
      assert(phaseError(Math.atan2(copy[at+1],copy[at]),draw(ageMyr,k))<2e-7);
      maxRadiusError=Math.max(maxRadiusError,Math.abs(Math.hypot(copy[at],copy[at+1])-Math.hypot(baseStars[at],baseStars[at+1])));
      target.push([i,arm,r,oldClock,ageMyr,k,x,y,delta,actualBirth]);
      shifts.push(delta);
    }
    assert(phaseOldError<2e-12 && phaseBirthError<2e-12 && zeroDriftError===0);
    return copy;
  }
  const off=intervention(false);
  const candidate=intervention(true);
  assert.equal(hash(bytes(off)),baselineHash);
  const after=new Uint32Array(candidate.buffer);
  const ids=new Set(target.map(x=>x[0]));
  let changed=0;
  for(let i=0;i<baseCount;i++){
    const base=i*16;
    for(let j=0;j<16;j++){
      if(!ids.has(i)||j>=2)assert.equal(after[base+j],words[base+j]);
    }
    if(after[base]!==words[base]||after[base+1]!==words[base+1])changed++;
  }
  assert.equal(changed,target.length);
  const side=new Float64Array(target.flat());
  const candidateFile=seed+'-age-coupled.f32',sidecarFile=seed+'-counterfactual.f64';
  writeFileSync(resolve(here,candidateFile),bytes(candidate));
  writeFileSync(resolve(here,sidecarFile),bytes(side));
  manifest.results[seed]={baselineHash,offHash:hash(bytes(off)),candidateSha256:hash(bytes(candidate)),
    candidateFile,sidecarFile,sidecarSha256:hash(bytes(side)),target:target.length,changed,
    phaseOldError,phaseBirthError,zeroDriftError,maxRadiusError,
    signedShiftRadQ10Q50Q90:[.1,.5,.9].map(p=>q(shifts,p)),
    absoluteShiftRadQ10Q50Q90:[.1,.5,.9].map(p=>q(shifts.map(Math.abs),p))};
}
console.log(JSON.stringify(manifest,null,2));
