import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const read=name=>readFileSync(new URL(name,import.meta.url));
const digest=x=>createHash('sha256').update(x).digest('hex');
const prior=read('exp0282-source.mjs').toString();
const root=read('exp0278-source.mjs').toString();
const raw=read('capture.json'), capture=JSON.parse(raw);
const block=(s,a,b)=>{const i=s.indexOf(a),j=s.indexOf(b,i+1);assert.ok(i>=0&&j>i);return s.slice(i,j);};
const patch=(s,a,b)=>{assert.equal(s.split(a).length,2,a);return s.replace(a,b);};
const original=block(root,'function stepped','function ode');
const helpersRaw=block(root,'const R=','function ode').replace(original,'');
const bridge=new Function('assert','readFileSync','URL','here','helpers','original','read','copy','patch',
 block(prior,'const certificate=','const a=build').replace('URL,import.meta.url,copy','URL,here,copy')+'return build;');
const make=(cap,arm,trace)=>{
 const helpers=patch(helpersRaw,'cap=4000','cap='+cap);
 return bridge(assert,readFileSync,URL,import.meta.url,helpers,original,read,block,patch)(arm,trace);
};
const tier=[.007,.01], hiCap=450000,loCap=5000;
const loaded=capture.results.map(f=>{
 assert.equal(digest(JSON.stringify(f.raw)),f.rawHash);
 assert.equal(f.selection.sites.length,f.n);
 const ids=f.selection.sites.map((_,i)=>i),m=ids.length;
 const interleave=ids.map(i=>i%2===0?i/2:m-1-(i-1)/2);
 assert.equal(new Set(interleave).size,m);
 return {name:f.id,crowd:f.crowd,f:{id:f.id,T:.112,sites:f.selection.sites},orders:[ids,[...ids].reverse(),interleave],
  gid:f.selection.sites.map(s=>[f.preset,f.seed,s.gid]),sourceStep:f.raw.step,geometry:f.selection.geometry};
});
const reports=[];
for(const cap of [hiCap,loCap]){
 const a=make(cap,'baseline',true),b=make(cap,'candidate',true);
 for(const other of loaded){
  const rows=[];
  for(const [k,order] of other.orders.entries())for(const rotated of [false,true]){
   const old=a.stepped(other.f,order,tier,rotated),candidate=b.stepped(other.f,order,tier,rotated);
   const {schedule,ordered,...dyn}=candidate;
   const {ordered:witness,...baselineDyn}=old;
   assert.deepEqual(dyn,baselineDyn,other.name+' dynamic');
   assert.deepEqual(ordered,witness,other.name+' event order');
   assert.ok(dyn.total>=0&&[dyn.clock,dyn.total,dyn.energyLedger,dyn.momentumLedger,dyn.angularLedger].every(Number.isFinite));
   assert.ok(Math.max(dyn.energyLedger,dyn.momentumLedger,dyn.angularLedger)<1e-10);
   assert.equal(schedule.rootExact+schedule.rootSkips,dyn.rootQueries);
   assert.equal(schedule.forceExact+schedule.forceSkips,dyn.currentChecks);
   rows.push({k,rotated,order,dyn,schedule,debt:dyn.cap?other.f.T-dyn.clock:0,statesHash:digest(JSON.stringify(dyn)),
    evidence:{orderedDigest:digest(JSON.stringify(ordered)),actualEntries:ordered.length,
     earliest:ordered.slice(0,12),latest:ordered.slice(-12)}});
  }
  reports.push({cap,fixture:other.name,gid:other.gid,sourceStep:other.sourceStep,geometry:other.geometry,rows});
 }
}
const a=make(hiCap,'baseline',false),b=make(hiCap,'candidate',false);
const scalar=(f,order)=>a.stepped(f.f,order,tier);
const certificate=(f,order)=>b.stepped(f.f,order,tier);
const fallback=(f,order)=>(f.crowd?scalar:certificate)(f,order);
function batch(arm,fixtures){
 let sum=0;
 for(let repeat=0;repeat<4;repeat++)for(const f of fixtures)for(const order of f.orders){
  const z=arm(f,order);sum+=z.clock+z.total;
 }
 return sum;
}
const medium=loaded.filter(x=>!x.crowd),crowded=loaded.filter(x=>x.crowd),timings=[];
for(const [name,suite,test] of (process.argv.includes('--evidence-only')?[]:[['medium',medium,certificate],['crowded-always-on',crowded,certificate],['crowded-fallback',crowded,fallback]])){
 for(const arm of [scalar,test,scalar,test])batch(arm,suite);
 const trials=[];
 for(let i=0;i<7;i++){
  const run=arm=>{const t=performance.now(),result=batch(arm,suite);return {time:performance.now()-t,result};};
  const pair=(i%2?[test,scalar]:[scalar,test]).map(run);
  if(i%2)pair.reverse();
  assert.equal(pair[0].result,pair[1].result);
  trials.push({i,baseline:pair[0],candidate:pair[1]});
 }
 timings.push({name,cases:suite.length*3,repetitions:4,trials});
}
console.log(JSON.stringify({captureHash:digest(raw),driverHash:digest(prior),platform:process.platform,node:process.version,
 tier,hiCap,loCap,reports,timings},null,2));
