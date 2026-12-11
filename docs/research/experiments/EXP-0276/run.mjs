import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
const file=name=>readFileSync(new URL(name,import.meta.url));
const hash=x=>createHash('sha256').update(x).digest('hex');
const a=file('exp0268-source.mjs'),b=file('exp0270-source.mjs'),c=file('exp0274-source.mjs');
const x=a.toString(),y=b.toString(),z=c.toString();
const slice=(s,a,b)=>{
 const i=s.indexOf(a),j=s.indexOf(b,i+1);assert.ok(i>=0&&j>i);return s.slice(i,j);
};
const replace=(s,a,b)=>{assert.equal(s.split(a).length,2,a);return s.replace(a,b);};
const aCore=slice(x,'const sum=','function straight(');
const bCore=slice(y,'function rootsWindow','const truth=');
let cDyn=slice(z,'function adaptive(f,rotated=false){','const report=[];');
cDyn=replace(cDyn,'function adaptive(f,rotated=false){','function adaptive(f,rotated=false,rule="mapped"){');
cDyn=replace(cDyn,'const sch=schedule({x,v,q,intra:f.intra},h,true);',
 'const sch=rule==="mapped"?schedule({x,v,q,intra:f.intra},h,true):directSchedule(h);');
cDyn=replace(cDyn,'let weightResidual=0,mostNodes=0;','let weightResidual=0,mostNodes=0,acceptedImpulses=0;');
cDyn=replace(cDyn,'const delta=-Math.expm1','acceptedImpulses++;\n   const delta=-Math.expm1');
cDyn=replace(cDyn,'refinements,depthHits,mostNodes,frozenBlockWork,weightResidual,capped:','refinements,depthHits,mostNodes,acceptedImpulses,frozenBlockWork:rule==="mapped"?frozenBlockWork:null,weightResidual,capped:');
const direct=[
 'function directSchedule(h){',
 ' const timeline=four.x.map((x,i)=>({t:h*(1+x)/2,duration:h*four.w[i]/2}));',
 ' return {timeline,evals:0,refinements:0,depthHits:0,blockSum:0};',
 '}'
].join('\n');
const R=.22,soft=.006,inner2=1e-8,tRef=.056,tier={maxDt:.0035,maxPath:.005},cutoff=1e-10;
const maxDepth=5,absolute=2e-13,relative=.002,cap=2000;
const H=new Function('assert','R','soft','inner2','tRef','tier','maxDepth','absolute','relative','cap',
 aCore+bCore+slice(z,'const two=','function adaptive(f,rotated=false){')+direct+cDyn+
 'return {norm,sub,rotate,angle,adaptive,reference};')(assert,R,soft,inner2,tRef,tier,maxDepth,absolute,relative,cap);
const {norm,sub,rotate,angle,adaptive,reference}=H;
const held=[
 {id:'retrospective-0270-grazing',x:[-.35,.21980,0],v:[1.25,0,0],T:.57,q:.33,retro:true},
 {id:'held-grazing-elevated',x:[-.415,0,.21988],v:[1.97,0,0],T:.465,q:.26},
 {id:'held-grazing-low-loss',x:[.345,-.219931,.0012],v:[-1.918,0,0],T:.395,q:.71},
 {id:'held-grazing-geometric-only',x:[-.52,.21991,0],v:[1.44,0,0],T:.62,q:.27},
 {id:'held-exact-tangent',x:[.45,0,.22],v:[-2.31,0,0],T:.555,q:.53},
 {id:'held-quasi-sonic-active',x:[.153,0,0],v:[-.04500017,0,0],T:.37,q:.43},
 {id:'held-quasi-sonic-inactive',x:[-.113,0,0],v:[.0449999998,0,0],T:.365,q:.55},
 {id:'held-backside-fast-crossing',x:[1.06,-.074,.048],v:[-5.71,.105,.016],T:.435,q:.23},
 {id:'held-light-oblique',x:[-.31,-.081,.036],v:[1.35,.034,-.046],T:.663,q:.085},
 {id:'held-intra-threshold-positive',x:[-.138,.003,.003],v:[.240275,0,0],T:.382,q:1,intra:true},
 {id:'held-intra-threshold-negative',x:[.158,.004,0],v:[-.2399997,0,0],T:.425,q:1,intra:true}
];
const reports=[];
for(const f of held){
 const lo=reference(f,8192),hi=reference(f,32768),active=hi.work>cutoff;
 const refPosition=norm(sub(lo.relativePosition,hi.relativePosition)),refVelocity=norm(sub(lo.relativeVelocity,hi.relativeVelocity));
 assert.ok(refPosition<1e-6&&refVelocity<1e-6&&hi.energyResidual<2e-7,f.id+' reference');
 const evaluate=mode=>{
  const trial=adaptive(f,false,mode),moved=adaptive(f,true,mode);
  const p=norm(sub(trial.relativePosition,hi.relativePosition)),v=norm(sub(trial.relativeVelocity,hi.relativeVelocity));
  const invariance={p:norm(sub(moved.relativePosition,rotate(trial.relativePosition,angle))),v:norm(sub(moved.relativeVelocity,rotate(trial.relativeVelocity,angle))),
    work:Math.abs(moved.work-trial.work)};
  const classified=trial.work>cutoff;
  const pass=!trial.capped&&classified===active&&trial.work>=0&&[p,v,trial.work].every(Number.isFinite)&&Math.max(p,v)<1e-3&&
    Math.max(trial.weightResidual,trial.energyLedger,trial.momentumLedger,trial.angularLedger)<1e-10&&
    Math.max(invariance.p,invariance.v,invariance.work)<1e-9;
  return {trial,p,v,workError:trial.work-hi.work,invariance,classified,pass};
 };
 reports.push({f,lo,hi,active,refPosition,refVelocity,mapped:evaluate('mapped'),direct:evaluate('direct')});
}
const fresh=reports.filter(x=>!x.f.retro),summary={};
for(const name of ['mapped','direct']){
 const rows=fresh.map(x=>x[name]);
 const sums={};
 for(const k of ['forceNodes','candidateNodes','acceptedImpulses','loops','freeSteps','refinements','depthHits']){
  sums[k]=rows.reduce((a,x)=>a+x.trial[k],0);
 }
 summary[name]={pass:rows.every(r=>r.pass),sums,maxPosition:Math.max(...rows.map(x=>x.p)),maxVelocity:Math.max(...rows.map(x=>x.v)),
    maxAbsWork:Math.max(...rows.map(x=>Math.abs(x.workError)))};
}
console.log(JSON.stringify({sources:[hash(a),hash(b),hash(c)],platform:process.platform,node:process.version,
 tier,cutoff,summary,reports},null,2));
