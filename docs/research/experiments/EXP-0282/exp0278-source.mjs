import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const read=name=>readFileSync(new URL(name,import.meta.url));
const a=read('exp0268-source.mjs'),b=read('exp0270-source.mjs'),sa=a.toString(),sb=b.toString();
const cut=(s,a,b)=>{const x=s.indexOf(a),y=s.indexOf(b,x+1);assert.ok(x>=0&&y>x);return s.slice(x,y);};
const R=.22,soft=.006,inner2=1e-8,tRef=.056,cutoff=1e-10,cap=4000;
const bridge=new Function('R','soft','inner2','tRef',
 cut(sa,'const sum=','function split(')+cut(sb,'function rootsWindow','function independentInterval')+
 'return {sum,sub,mul,dot,norm,cross,rotate,angle,boost,localContact,rootsWindow};');
const {sum,sub,mul,dot,norm,cross,rotate,angle,boost,localContact,rootsWindow}=bridge(R,soft,inner2,tRef);
const four={x:[-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526],
 w:[.3478548451374538,.6521451548625461,.6521451548625461,.3478548451374538]};
const tiers=[[.028,.04],[.014,.02],[.007,.01],[.0035,.005]];
const particle=(x,v,m,gal)=>({x,v,m,gal});
const fixtures=[
 {id:'mixed-overlap-trio',T:.89,sites:[
  particle([-.32,.045,-.013],[.85,-.026,.023],1,0),
  particle([.24,-.015,.025],[-.91,.061,-.015],.32,1),
  particle([.06,.093,-.016],[-.115,-.043,.009],1,0)]},
 {id:'mediated-near-threshold-trio',T:1.06,sites:[
  particle([-.139,.007,.002],[.0419,0,0],1,0),
  particle([0,0,0],[0,0,0],.12,1),
  particle([.275,.008,.007],[-.53,.005,-.002],1,0)]},
 {id:'fast-oblique-four',T:.54,sites:[
  particle([-.83,.048,.034],[4.28,.04,.085],1,0),
  particle([.39,-.021,.048],[-3.15,.04,-.065],.17,1),
  particle([-.275,-.11,-.023],[.72,.02,.015],1,0),
  particle([.56,.041,.022],[-2.37,-.06,.005],.17,1)]},
 {id:'coupled-grazing-four',T:.62,sites:[
  particle([-.4,.21985,0],[1.6,0,0],.46,1),
  particle([0,0,0],[0,0,0],1,0),
  particle([.158,-.072,.011],[-.248,.023,.002],.46,1),
  particle([-.09,.015,.095],[.09,.032,-.016],1,0)]},
 {id:'same-host-quiet-four',T:.53,sites:[
  particle([-.104,0,0],[.071,.022,0],1,0),
  particle([.098,.022,0],[-.071,.01,0],1,0),
  particle([.041,-.04,.03],[.041,.045,0],1,0),
  particle([-.05,-.06,.024],[.023,-.043,0],1,0)]}
];
function pairs(ids){
 const out=[];
 for(let i=0;i<ids.length;i++)for(let j=ids.length-1;j>i;j--){
  const x=ids[i],y=ids[j];
  out.push({i:x,j:y,key:[Math.min(x,y),Math.max(x,y)].join('-')});
 }
 return out;
}
function permutations(ids){
 if(ids.length===0)return [[]];
 return ids.flatMap((i,k)=>permutations(ids.filter((_,j)=>j!==k)).map(o=>[i,...o]));
}
function pairStatus(x,v,si,sj,i,j){
 const c=localContact(sub(x[j],x[i]),sub(v[j],v[i]),si.gal===sj.gal);
 return c&&c.s>c.c?c:null;
}
function budget(sites,x,v){
 let p=[0,0,0],l=[0,0,0],k=0;
 for(let i=0;i<sites.length;i++){
  const m=mul(v[i],sites[i].m);
  p=sum(p,m);
  l=sum(l,cross(x[i],m));
  k+=.5*dot(v[i],m);
 }
 return {p,l,k};
}
function stepped(f,order,tier,transformed=false){
 const {sites,T}=f, [maxDt,maxPath]=tier,n=sites.length,pe=pairs(order);
 let x=sites.map(s=>transformed?rotate(s.x,angle):[...s.x]);
 let v=sites.map(s=>transformed?sum(rotate(s.v,angle),boost):[...s.v]);
 const e0=budget(sites,x,v), pairWork=Object.fromEntries(pe.map(p=>[p.key,0]));
 let clock=0,loops=0,drifts=0,blocks=0,stageNodes=0,rootQueries=0,currentChecks=0,applied=0,baselineChecks=0;
 let plannedStale=0,plannedMiss=0,sameNodeRevoked=0,sameNodeNew=0,nonemptyNodes=0,total=0,minBlock=Infinity;
 const epsilon=64*Number.EPSILON*Math.max(T,1);
 function drift(h){x=x.map((r,i)=>sum(r,mul(v[i],h)));clock+=h;}
 while(clock<T&&loops+currentChecks<cap){
  loops++;
  const remaining=T-clock;
  if(remaining<epsilon){drift(remaining);break;}
  let earliest=Infinity,clip=remaining,fastest=0;
  const plan=new Set();
  for(const p of pe){
   const d=sub(x[p.j],x[p.i]),dv=sub(v[p.j],v[p.i]);
   fastest=Math.max(fastest,norm(dv));rootQueries++;
   const w=rootsWindow(d,dv,remaining,sites[p.i].gal===sites[p.j].gal);
   if(!w)continue;
   if(w.begin>epsilon){earliest=Math.min(earliest,w.begin);continue;}
   clip=Math.min(clip,w.end);
   plan.add(p.key);
  }
  if(!plan.size){
   drift(Math.min(remaining,earliest));drifts++;
   continue;
  }
  const h=Math.min(maxDt,maxPath/fastest,clip,earliest,remaining);
  if(h<=epsilon){drift(h);continue;}
  if(loops+currentChecks+4*pe.length>cap)break;
  blocks++;minBlock=Math.min(minBlock,h);
  const start=clock;
  for(let stage=0;stage<four.x.length;stage++){
   stageNodes++;
   const target=start+h*(1+four.x[stage])/2,elapsed=target-clock;
   assert.ok(elapsed>=-epsilon);
   if(elapsed>0)drift(elapsed);
   // Snapshot node eligibility as an attribution witness only. Each force decision below recomputes it.
   const naive=new Map(pe.map(p=>{
    baselineChecks++;
    return [p.key,Boolean(pairStatus(x,v,sites[p.i],sites[p.j],p.i,p.j))];
   }));
   let hits=0;
   for(const p of pe){
    const {i,j,key}=p,si=sites[i],sj=sites[j];
    const c=pairStatus(x,v,si,sj,i,j);
    currentChecks++;
    if(c&&!plan.has(key))plannedMiss++;
    if(!c&&plan.has(key))plannedStale++;
    if(c&&!naive.get(key))sameNodeNew++;
    if(!c&&naive.get(key))sameNodeRevoked++;
    if(!c)continue;
    const dt=h*four.w[stage]/2,lossClosing=-Math.expm1(Math.log1p(-c.eta)*dt/tRef)*(c.s-c.c);
    const w=si.m+sj.m,mu=si.m*sj.m/w,dv=mul(c.u,lossClosing);
    v[i]=sub(v[i],mul(dv,sj.m/w));v[j]=sum(v[j],mul(dv,si.m/w));
    const loss=.5*mu*lossClosing*(2*c.s-lossClosing);
    total+=loss;pairWork[key]+=loss;applied++;hits++;
   }
   if(hits)nonemptyNodes++;
  }
  const rest=start+h-clock;
  if(rest>0)drift(rest);
 }
 const e=budget(sites,x,v);
 return {x,v,clock,total,pairWork,loops,drifts,blocks,stageNodes,rootQueries,currentChecks,baselineChecks,applied,
  plannedStale,plannedMiss,sameNodeRevoked,sameNodeNew,nonemptyNodes,minBlock:Number.isFinite(minBlock)?minBlock:null,
  cap:clock<T-1e-12,energyLedger:Math.abs(e0.k-e.k-total),momentumLedger:norm(sub(e.p,e0.p)),angularLedger:norm(sub(e.l,e0.l))};
}
function ode(f,n){
 const {sites,T}=f,s=sites.length,pe=pairs(sites.map((_,i)=>i)),D=6*s+pe.length;
 const state=new Float64Array(D), trial=new Float64Array(D);
 for(let i=0;i<s;i++){state.set(sites[i].x,6*i);state.set(sites[i].v,6*i+3);}
 const init=budget(sites,sites.map(x=>x.x),sites.map(x=>x.v));
 const derivative=(y,out)=>{
  out.fill(0);
  for(let i=0;i<s;i++)for(let k=0;k<3;k++)out[6*i+k]=y[6*i+3+k];
  for(let w=0;w<pe.length;w++){
   const {i,j}=pe[w],p=6*i,q=6*j;
   const dx=y[q]-y[p],dy=y[q+1]-y[p+1],dz=y[q+2]-y[p+2],r=Math.hypot(dx,dy,dz);
   if(!(r>.0001&&r<.22))continue;
   const same=sites[i].gal===sites[j].gal,c=same?.24:.045;
   const s=-(dx*(y[q+3]-y[p+3])+dy*(y[q+4]-y[p+4])+dz*(y[q+5]-y[p+5]))/r;
   if(s<=c)continue;
   const kernel=(1-r/.22)/(1+(soft/r)**2),fraction=kernel*(same?.42:.72);
   const rate=-Math.log(1-fraction)/tRef,mu=1/(1/sites[i].m+1/sites[j].m),flux=mu*rate*(s-c);
   const a=flux/r/sites[i].m,b=flux/r/sites[j].m;
   out[p+3]-=a*dx;out[p+4]-=a*dy;out[p+5]-=a*dz;
   out[q+3]+=b*dx;out[q+4]+=b*dy;out[q+5]+=b*dz;
   out[6*sites.length+w]=flux*s;
  }
 };
 const k1=new Float64Array(D),k2=new Float64Array(D),k3=new Float64Array(D),k4=new Float64Array(D),dt=T/n;
 function advance(k,h){for(let j=0;j<D;j++)trial[j]=state[j]+h*k[j];}
 for(let i=0;i<n;i++){
  derivative(state,k1); advance(k1,dt/2);
  derivative(trial,k2); advance(k2,dt/2);
  derivative(trial,k3); advance(k3,dt);
  derivative(trial,k4);
  for(let j=0;j<D;j++)state[j]+=dt*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6;
 }
 const x=sites.map((_,i)=>Array.from(state.slice(6*i,6*i+3))),v=sites.map((_,i)=>Array.from(state.slice(6*i+3,6*i+6)));
 const pairWork=Object.fromEntries(pe.map((p,i)=>[p.key,state[6*s+i]]));
 const total=Object.values(pairWork).reduce((a,x)=>a+x,0),e=budget(sites,x,v);
 return {x,v,total,pairWork,energyLedger:Math.abs(init.k-e.k-total)};
}
const diff=(a,b)=>norm(sub(a.flat(),b.flat()));
const controls=[];
for(const fixture of fixtures){
 const ord=permutations(fixture.sites.map((_,i)=>i)),lo=ode(fixture,8192),hi=ode(fixture,32768);
 const refPosition=diff(lo.x,hi.x),refVelocity=diff(lo.v,hi.v);
 const matched=refPosition<1e-6&&refVelocity<1e-6&&hi.energyLedger<2e-7;
 const rows=tiers.map(tier=>{
  const records=ord.map(order=>{
   const v=stepped(fixture,order,tier),g=stepped(fixture,order,tier,true);
   const boostPosition=diff(g.x,v.x.map(x=>sum(rotate(x,angle),mul(boost,v.clock))));
   const boostVelocity=diff(g.v,v.v.map(x=>sum(rotate(x,angle),boost)));
   const boostWork=Math.abs(g.total-v.total), boostClock=Math.abs(g.clock-v.clock);
   const pos=diff(v.x,hi.x),vel=diff(v.v,hi.v);
   const mismatches=Object.entries(v.pairWork).filter(([k,e])=>(e>cutoff)!==(hi.pairWork[k]>cutoff)).map(([k])=>k);
   const pass=matched&&!v.cap&&!g.cap&&v.total>=0&&[pos,vel,v.total].every(Number.isFinite)&&pos<1e-3&&vel<1e-3&&
    mismatches.length===0&&Math.max(boostPosition,boostVelocity,boostWork,boostClock)<1e-9&&Math.max(v.energyLedger,v.angularLedger,v.momentumLedger)<1e-10;
   return {order,v,pos,vel,boostPosition,boostVelocity,boostWork,boostClock,mismatches,pass};
  });
  const worst=k=>Math.max(...records.map(x=>x[k]));
  const spread=(k)=>Math.max(...records.flatMap((a,i)=>records.slice(i+1).map(b=>diff(a.v[k],b.v[k]))));
  const sums={};
  for(const k of ['plannedStale','plannedMiss','sameNodeRevoked','sameNodeNew','applied','currentChecks','rootQueries','blocks','drifts','stageNodes','loops']){
   sums[k]=records.reduce((s,r)=>s+r.v[k],0);
  }
  return {tier,records,worstPosition:worst('pos'),worstVelocity:worst('vel'),positionSpread:spread('x'),velocitySpread:spread('v'),
   caps:records.filter(r=>r.v.cap).length,allPass:records.every(r=>r.pass),sums};
 });
 controls.push({fixture,lo,hi,refPosition,refVelocity,matched,rows});
}
const source=[a,b].map(x=>createHash('sha256').update(x).digest('hex'));
console.log(JSON.stringify({source,cap,cutoff,platform:process.platform,node:process.version,
  tightPassed:controls.every(x=>x.rows.at(-1).allPass),controls},null,2));
