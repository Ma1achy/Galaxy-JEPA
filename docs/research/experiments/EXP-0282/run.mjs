import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const read=x=>readFileSync(new URL(x,import.meta.url));
const hash=x=>createHash('sha256').update(x).digest('hex');
const rootBytes=read('exp0278-source.mjs'),root=rootBytes.toString();
const controls0278=JSON.parse(read('prior-exp0278.json').toString());
const copy=(s,a,b)=>{const i=s.indexOf(a),j=s.indexOf(b,i+1);assert.ok(i>=0&&j>i);return s.slice(i,j);};
const patch=(s,a,b)=>{assert.equal(s.split(a).length,2,a);return s.replace(a,b);};
const original=copy(root,'function stepped','function ode');
const helpers=copy(root,'const R=','function ode').replace(original,'');
const inputs=[...controls0278.controls.map(x=>x.fixture)];
const particle=(x,v,m,gal)=>({x,v,m,gal});
const added=[
 {id:'fresh-mixed-separated',T:.63,sites:[
  particle([-.69,.085,-.024],[2.71,.018,.063],1,0),
  particle([.37,-.015,.034],[-1.91,.041,-.05],.23,1),
  particle([.46,.44,.072],[-.27,0,-.004],1,0),
  particle([.61,-.23,.036],[-1.04,-.02,0],.23,1)]},
 {id:'fresh-dense-short',T:.24,sites:[
  particle([-.051,.016,-.015],[.34,.023,.03],1,0),
  particle([.044,-.015,.025],[-.31,.021,.054],.17,1),
  particle([.018,.039,-.016],[-.225,-.12,.009],1,0),
  particle([.072,-.011,-.024],[-.21,.07,.005],.17,1)]},
 {id:'fresh-dense-tilted',T:.30,sites:[
  particle([-.071,-.012,.042],[.42,.03,-.01],1,0),
  particle([.056,-.006,.001],[-.37,.03,-.015],.40,1),
  particle([.016,.049,-.016],[-.12,-.10,.045],1,0),
  particle([.053,.059,.027],[-.33,-.11,-.01],.40,1)]}
];
const certificate=[
 'function expiration(a,b,av,bv,clock,R){',
 ' const padded=R+1e-12;',
 ' let expiry=-Infinity;',
 ' for(let k=0;k<3;k++){',
 '  const gap=b[k]-a[k], speed=bv[k]-av[k];',
 '  const sign=gap>padded?1:gap<-padded?-1:0;',
 '  if(!sign)continue;',
 '  const inward=-sign*speed;',
 '  if(inward<=0)return Infinity;',
 '  const t=(sign*gap-padded)/inward;',
 '  const safe=clock+t*(1-1e-12)-64*Number.EPSILON*Math.max(clock,1);',
 '  expiry=Math.max(expiry,safe);',
 ' }',
 ' return expiry;',
 '}'
].join('\n');
const local=[
 ' const epochs=new Int32Array(n), certI=new Int32Array(pe.length).fill(-1), certJ=new Int32Array(pe.length).fill(-1), expires=new Float64Array(pe.length);',
 ' let rootExact=0, forceExact=0, certComputations=0, certReuses=0, certInvalidations=0, rootSkips=0, forceSkips=0;',
 ' for(let qi=0;qi<pe.length;qi++)pe[qi].index=qi;',
 ' function outside(p,until){',
 '  const {i,j,index}=p;',
 '  if(certI[index]===epochs[i]&&certJ[index]===epochs[j]){',
 '   CERT_REUSE',
 '   return until<expires[index];',
 '  }',
 '  CERT_COMPUTE',
 '  if(certI[index]>=0){CERT_INVALIDATE}',
 '  certI[index]=epochs[i];certJ[index]=epochs[j];',
 '  const e=expiration(x[i],x[j],v[i],v[j],clock,R);',
 '  if(!(e>clock))certI[index]=-1;',
 '  expires[index]=e;',
 '  return until<e;',
 ' }'
].join('\n');
function build(mode,trace){
 const candidate=mode==='candidate';
 let s=original;
 if(trace) s=patch(s,' let x=sites.map',' const ordered=[];\n let x=sites.map');
 if(candidate){
  s=patch(s,' const epsilon=64',local
    .replace('CERT_REUSE',trace?'certReuses++;':'').replace('CERT_COMPUTE',trace?'certComputations++;':'')
    .replace('CERT_INVALIDATE',trace?'certInvalidations++;':'')+'\n const epsilon=64');
  s=patch(s,'const w=rootsWindow(d,dv,remaining,sites[p.i].gal===sites[p.j].gal);',
    'if(outside(p,T)){'+(trace?'rootSkips++;':'')+'continue;}\n   '+(trace?'rootExact++;':'')+
    'const w=rootsWindow(d,dv,remaining,sites[p.i].gal===sites[p.j].gal);');
  s=patch(s,'const c=pairStatus(x,v,si,sj,i,j);',
    'const safe=outside(p,clock);'+(trace?'if(safe)forceSkips++;else forceExact++;':'')+
    'const c=safe?null:pairStatus(x,v,si,sj,i,j);');
  s=patch(s,'v[i]=sub(v[i],mul(dv,sj.m/w));v[j]=sum(v[j],mul(dv,si.m/w));',
    'v[i]=sub(v[i],mul(dv,sj.m/w));v[j]=sum(v[j],mul(dv,si.m/w));epochs[i]++;epochs[j]++;');
 }
 if(trace){
  s=patch(s,'total+=loss;pairWork[key]+=loss;applied++;hits++;',
    'total+=loss;pairWork[key]+=loss;applied++;hits++;ordered.push([clock,i,j,c.s,...dv]);');
  s=patch(s,'return {x,v,clock,total,pairWork,','return {ordered,'+
    (candidate?'schedule:{rootExact,forceExact,certComputations,certReuses,certInvalidations,rootSkips,forceSkips},':'')+'x,v,clock,total,pairWork,');
 }else{
  s=s.replace(/   const naive=new Map\(pe\.map\(p=>\{[\s\S]*?\}\)\);\n/g,'');
  s=s.replace(/    if\([^\n]*?(?:plannedMiss|plannedStale|sameNodeNew|sameNodeRevoked)[^\n]*?\n/g,'');
 }
 const make=new Function('assert','readFileSync','URL','here','cut','sa','sb',helpers
  .replaceAll('import.meta.url','here')+certificate+'\n'+s+'\nreturn {stepped,permutations,tiers,expiration,rootsWindow,R};');
 return make(assert,readFileSync,URL,import.meta.url,copy,read('exp0268-source.mjs').toString(),read('exp0270-source.mjs').toString());
}
const a=build('baseline',true),b=build('candidate',true);
const witnesses=[];
for(const [tag,a0,b0,av,bv,t] of [
 ['inward',[0,0,0],[.57,.2,.06],[0,0,0],[-.33,0,0],.19],
 ['outward',[0,0,0],[.51,.02,0],[0,0,0],[.33,0,0],0],
 ['translated',[25,-4,2],[25.51,-3.98,2],[.11,.2,.8],[-.64,.2,.8],.41],
 ['grazing',[0,0,0],[.71,.22000000001,0],[0,0,0],[-2.1,0,0],0],
 ['rotated',[0,0,0],[.35,.45,.065],[0,0,0],[-.21,-.22,0],.13],
 ['padded-boundary',[0,0,0],[.22000000000001,0,0],[0,0,0],[-.33,0,0],0]
]){
 const expiry=b.expiration(a0,b0,av,bv,t,b.R);
 const d=b0.map((z,i)=>z-a0[i]),dv=bv.map((z,i)=>z-av[i]);
 if(expiry>t){
  const h=Number.isFinite(expiry)?expiry-t:1e5;
  const w=a.rootsWindow(d,dv,h,false);
  assert.equal(w,null,tag);
 }
 witnesses.push({tag,expiry:Number.isFinite(expiry)?expiry:String(expiry)});
}
const before=b.expiration([0,0,0],[.65,0,0],[0,0,0],[+.1,0,0],0,b.R);
const after=b.expiration([0,0,0],[.65,0,0],[+.21,0,0],[-.45,0,0],0,b.R);
assert.equal(before,Infinity);assert.ok(after>0&&after<1);
witnesses.push({tag:'both-endpoint-velocity-change',before:'Infinity',after});
const reports=[];
for(const f of [...inputs,...added]){
 const orders=a.permutations(f.sites.map((_,i)=>i)),prior=controls0278.controls.find(q=>q.fixture.id===f.id);
 const rows=[];
 for(const [k,tier] of a.tiers.entries()){
  const scenarios=[];
  for(const [j,order] of orders.entries())for(const rotated of [false,true]){
   const old=a.stepped(f,order,tier,rotated),candidate=b.stepped(f,order,tier,rotated);
   const {schedule,ordered,...dyn}=candidate;
   assert.deepEqual(dyn,Object.fromEntries(Object.entries(old).filter(([k])=>k!=='ordered')),f.id+' stable state');
   assert.deepEqual(ordered,old.ordered,f.id+' impulse order');
   if(prior&&!rotated)assert.deepEqual(dyn,prior.rows[k].records[j].v,f.id+' custody');
   assert.equal(schedule.rootExact+schedule.rootSkips,dyn.rootQueries);
   assert.equal(schedule.forceExact+schedule.forceSkips,dyn.currentChecks);
   scenarios.push({rotated,order,digest:hash(JSON.stringify(dyn)),orderedDigest:hash(JSON.stringify(ordered)),dynamics:dyn,schedule});
  }
  rows.push({tier,scenarios});
 }
 reports.push({fixture:f,rows});
}
const ta=build('baseline',false),tb=build('candidate',false);
const makeBatch=fixtures=>fixtures.flatMap(f=>a.permutations(f.sites.map((_,i)=>i)).map(order=>({f,order,tier:a.tiers[2]})));
const mixed=makeBatch([...inputs,added[0]]),dense=makeBatch(added.slice(1));
function batch(arm,cases,repeats){
 let result=0;
 for(let r=0;r<repeats;r++)for(const q of cases){
  const z=arm.stepped(q.f,q.order,q.tier,false);
  result+=z.total+z.clock;
 }
 return result;
}
const times=[];
for(const [name,cases,repeats] of [['mixed',mixed,2],['dense',dense,4]]){
 for(const arm of [ta,tb,ta,tb])batch(arm,cases,repeats);
 const trials=[];
 for(let i=0;i<7;i++){
  const run=arm=>{const t=performance.now(),sum=batch(arm,cases,repeats);return {wall:performance.now()-t,sum};};
  const pair=(i%2?[tb,ta]:[ta,tb]).map(run);if(i%2)pair.reverse();
  assert.equal(pair[0].sum,pair[1].sum);
  trials.push({i,baseline:pair[0],candidate:pair[1]});
 }
 times.push({name,cases:cases.length,repeats,trials});
}
console.log(JSON.stringify({source:hash(rootBytes),platform:process.platform,node:process.version,witnesses,reports,times},null,2));
