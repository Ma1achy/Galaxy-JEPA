import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const copy=name=>readFileSync(new URL(name,import.meta.url));
const bytes=copy('exp0270-source.mjs'),prior=bytes.toString();
const p26=copy('exp0268-source.mjs');
const sha=x=>createHash('sha256').update(x).digest('hex');
const importsEnd=prior.indexOf('const held='), funcsStart=prior.indexOf('function rootsWindow'), funcsEnd=prior.indexOf('const truth=');
assert.ok(importsEnd>0&&funcsStart>importsEnd&&funcsEnd>funcsStart);
const h26=p26.toString();
const hstart=h26.indexOf('const sum='),hend=h26.indexOf('function straight(');
const R=.22,soft=.006,inner2=1e-8,tRef=.056;
const bound=new Function('R','soft','inner2','tRef',
 h26.slice(hstart,hend)+prior.slice(funcsStart,funcsEnd)+
 'return {sum,sub,mul,dot,norm,cross,sumMass,rotate,boost,angle,localContact,reference,rootsWindow,independentInterval,quadrature,march};');
const H=bound(R,soft,inner2,tRef);
const {sum,sub,mul,dot,norm,cross,sumMass,rotate,boost,angle,localContact,reference,rootsWindow,independentInterval,quadrature,march}=H;
const cutoff=1e-10,tier={maxDt:.0035,maxPath:.005};
const absolute=2e-13,relative=.002,maxDepth=5,cap=2000;
const controls=[
 {id:'retrospective-0270-grazing',x:[-.35,.21980,0],v:[1.25,0,0],T:.57,q:.33,retro:true},
 {id:'held-grazing-west',x:[.32,.2199,.0003],v:[-3.31,0,0],T:.28,q:.19},
 {id:'held-grazing-east-weak',x:[-.37,.219944,0],v:[2.10,0,0],T:.44,q:.48},
 {id:'held-geometric-only',x:[-.49,.219925,0],v:[1.6,0,0],T:.57,q:.17},
 {id:'held-tangent-outside',x:[.38,.220000002,0],v:[-2.89,0,0],T:.48,q:.65},
 {id:'held-near-sonic-positive',x:[-.122,0,0],v:[.04500012,0,0],T:.32,q:.51},
 {id:'held-near-sonic-negative',x:[.131,0,0],v:[-.0449999999,0,0],T:.56,q:.22},
 {id:'held-fast-crossing',x:[-1.11,.0901,-.037],v:[6.31,.114,-.024],T:.49,q:.24},
 {id:'held-unequal-oblique',x:[-.27,.062,-.021],v:[1.18,.055,.023],T:.69,q:.09},
 {id:'held-intra-near-sonic',x:[.196,.017,0],v:[-.2399999,0,0],T:.21,q:1,intra:true}
];
const two={x:[-.5773502691896258,.5773502691896258],w:[1,1]};
const four={x:[-.8611363115940526,-.3399810435848563,.3399810435848563,.8611363115940526],
 w:[.3478548451374538,.6521451548625461,.6521451548625461,.3478548451374538]};
const mapping=u=>u*u*(3-2*u);
const jacobian=u=>6*u*(1-u);
function power(x,v,q,intra,t){
 const c=localContact(sum(x,mul(v,t)),v,intra);
 if(!c||c.s<=c.c)return 0;
 return q/(1+q)*c.s*(c.s-c.c)*-Math.log1p(-c.eta)/tRef;
}
function grid(seg,h,lo,hi,law,mapped){
 const center=(lo+hi)/2,half=(hi-lo)/2;
 let work=0;
 const terms=law.x.map((x,i)=>{
  const u=center+half*x,t=h*(mapped?mapping(u):u),duration=h*half*law.w[i]*(mapped?jacobian(u):1);
  const dW=duration*power(seg.x,seg.v,seg.q,seg.intra,t);
  work+=dW;
  return {t,duration,dW};
 });
 return {terms,work};
}
function schedule(seg,h,mapped=true){
 let evals=0, refinements=0,depthHits=0,blockSum=0;
 const timeline=[];
 function walk(lo,hi,depth){
  const g2=grid(seg,h,lo,hi,two,mapped),g4=grid(seg,h,lo,hi,four,mapped);
  evals+=6;
  const delta=Math.abs(g2.work-g4.work),bound=absolute*(hi-lo)+relative*Math.abs(g4.work);
  if(delta>bound&&depth<maxDepth){
   refinements++;
   const mid=(hi+lo)/2;
   walk(lo,mid,depth+1);walk(mid,hi,depth+1);return;
  }
  if(delta>bound)depthHits++;
  blockSum+=g4.work;
  timeline.push(...g4.terms);
 }
 walk(0,1,0);
 return {timeline,evals,refinements,depthHits,blockSum};
}
function frozen(f,interval){
 if(!interval)return null;
 const start=interval[0],h=interval[1]-start;
 const seg={x:sum(f.x,mul(f.v,start)),v:f.v,q:f.q,intra:f.intra};
 return {h,direct:grid(seg,h,0,1,four,false).work,midpoint:h*power(seg.x,seg.v,seg.q,seg.intra,h/2),
  directAdaptive:schedule(seg,h,false),mappedAdaptive:schedule(seg,h,true),
  oracle:quadrature(f,interval,128,true)};
}
function adaptive(f,rotated=false){
 const {q,T}=f,mu=q/(1+q);
 const center=[.14,-.2,.09],vc=[.07,.03,-.03];
 let a=sub(center,mul(f.x,q/(1+q))),b=sum(center,mul(f.x,1/(1+q)));
 let av=sub(vc,mul(f.v,q/(1+q))),bv=sum(vc,mul(f.v,1/(1+q)));
 if(rotated){
  a=rotate(a,angle);b=rotate(b,angle);
  av=sum(rotate(av,angle),boost);bv=sum(rotate(bv,angle),boost);
 }
 const mom0=sumMass(av,bv,q),ang0=sumMass(cross(a,av),cross(b,bv),q);
 const eng0=.5*(dot(av,av)+q*dot(bv,bv));
 const eventTime=64*Number.EPSILON*Math.max(T,1);
 let work=0,proxy=0,clock=0,forceNodes=0,loops=0,candidateNodes=0,freeSteps=0,refinements=0,depthHits=0,frozenBlockWork=0;
 let weightResidual=0,mostNodes=0;
 const drift=h=>{a=sum(a,mul(av,h)); b=sum(b,mul(bv,h));clock+=h;};
 while(clock<T&&loops+forceNodes<cap){
  loops++;
  const remaining=T-clock;
  if(remaining<eventTime){drift(remaining);break;}
  const x=sub(b,a),v=sub(bv,av),win=rootsWindow(x,v,remaining,f.intra);
  if(!win){freeSteps++;drift(remaining);break;}
  if(win.begin>eventTime){freeSteps++;drift(win.begin);continue;}
  const h=Math.min(remaining,win.end,tier.maxDt,tier.maxPath/norm(v));
  if(h<=eventTime){drift(h);continue;}
  const sch=schedule({x,v,q,intra:f.intra},h,true);
  if(loops+forceNodes+sch.timeline.length>cap)break;
  candidateNodes+=sch.evals;
  refinements+=sch.refinements;
  depthHits+=sch.depthHits;
  mostNodes=Math.max(mostNodes,sch.timeline.length);
  frozenBlockWork+=sch.blockSum;
  weightResidual=Math.max(weightResidual,Math.abs(h-sch.timeline.reduce((s,y)=>s+y.duration,0)));
  const begin=clock;
  for(const node of sch.timeline){
   forceNodes++;
   const inc=begin+node.t-clock;
   assert.ok(inc>=-eventTime&&node.duration>0);
   if(inc>0)drift(inc);
   const c=localContact(sub(b,a),sub(bv,av),f.intra);
   if(!c||c.s<=c.c)continue;
   const delta=-Math.expm1(Math.log1p(-c.eta)*node.duration/tRef)*(c.s-c.c);
   const impulse=mul(c.u,delta);
   av=sub(av,mul(impulse,q/(1+q)));bv=sum(bv,mul(impulse,1/(1+q)));
   work+=.5*mu*delta*(2*c.s-delta);
   proxy+=c.weightedProxy*node.duration;
  }
  const rest=begin+h-clock;
  if(rest>0)drift(rest);
 }
 const momentum=sumMass(av,bv,q),angular=sumMass(cross(a,av),cross(b,bv),q);
 const energyLoss=eng0-.5*(dot(av,av)+q*dot(bv,bv));
 return {work,energyLoss,proxy,relativePosition:sub(b,a),relativeVelocity:sub(bv,av),loops,forceNodes,candidateNodes,freeSteps,
   refinements,depthHits,mostNodes,frozenBlockWork,weightResidual,capped:clock<T-1e-12,energyLedger:Math.abs(work-energyLoss),
   momentumLedger:norm(sub(momentum,mom0)),angularLedger:norm(sub(angular,ang0))};
}
const report=[];
for(const f of controls){
 const hi=reference(f,32768),lo=reference(f,8192);
 const refPositionError=norm(sub(lo.relativePosition,hi.relativePosition)),refVelocityError=norm(sub(lo.relativeVelocity,hi.relativeVelocity));
 assert.ok(refPositionError<1e-6&&refVelocityError<1e-6&&hi.energyResidual<2e-7,f.id);
 const baseline=march(f,tier),candidate=adaptive(f),moved=adaptive(f,true);
 const measure=y=>({positionError:norm(sub(hi.relativePosition,y.relativePosition)),velocityError:norm(sub(hi.relativeVelocity,y.relativeVelocity)),
   signedWorkError:y.work-hi.work,classification:y.work>cutoff});
 const trial=measure(candidate),old=measure(baseline),active=hi.work>cutoff;
 const movedPosition=norm(sub(moved.relativePosition,rotate(candidate.relativePosition,angle)));
 const movedVelocity=norm(sub(moved.relativeVelocity,rotate(candidate.relativeVelocity,angle)));
 const movedWork=Math.abs(moved.work-candidate.work);
 const d=frozen(f,independentInterval(f.x,f.v,f.T,f.intra));
 const complete=!candidate.capped&&candidate.work>=0&&Object.values(trial).every(x=>Number.isFinite(Number(x)));
 const gate=complete&&trial.classification===active&&trial.positionError<1e-3&&trial.velocityError<1e-3&&
  Math.max(candidate.energyLedger,candidate.momentumLedger,candidate.angularLedger,candidate.weightResidual)<1e-10&&
  Math.max(movedPosition,movedVelocity,movedWork)<1e-9;
 report.push({f,hi,lo,refPositionError,refVelocityError,active,baseline,old,candidate,trial,movedPosition,movedVelocity,movedWork,frozen:d,gate});
}
console.log(JSON.stringify({source0270:sha(bytes),source0268:sha(p26),platform:process.platform,node:process.version,tier,absolute,relative,maxDepth,cap,cutoff,
 controls:report,freshPassed:report.filter(x=>!x.f.retro).every(x=>x.gate),retroPassed:report.filter(x=>x.f.retro).every(x=>x.gate)},null,2));
