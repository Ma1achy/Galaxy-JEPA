import assert from 'node:assert/strict';
const tRef=.056,R=.22,soft=.006,inner2=1e-8;
const steps=[1,2,4,8,16,32,64,128];
const cases=[
 {id:'incoming-broad',x:[-.36,.055,0],v:[.57,0,0],T:1.2,q:.33},
 {id:'short-crossing',x:[-.50,.109,.025],v:[4.8,.011,0],T:.60,q:.33},
 {id:'grazing-contact',x:[-.39,.216,.014],v:[.96,0,0],T:.80,q:.33},
 {id:'grazing-miss',x:[-.39,.224,.014],v:[.96,0,0],T:.80,q:.33},
 {id:'subthreshold-approach',x:[.16,.010,0],v:[-.028,.001,0],T:1,q:.33},
 {id:'receding-in-radius',x:[.09,.035,.012],v:[.33,.041,.013],T:.60,q:.33},
 {id:'minor-ratio',x:[-.28,.03,.014],v:[.83,-.01,.02],T:.75,q:.08},
 {id:'intragalaxy-oblique',x:[-.32,.065,-.016],v:[.85,.14,.012],T:.9,q:1,intra:true}
];
const sum=(a,b)=>a.map((x,i)=>x+b[i]),sub=(a,b)=>a.map((x,i)=>x-b[i]),mul=(a,n)=>a.map(x=>x*n);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),norm=a=>Math.hypot(...a);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const sumMass=(a,b,q)=>sum(a,mul(b,q));
const exactThreshold=(intra)=>intra?.24:.045;
const rotate=([x,y,z],a)=>[Math.cos(a)*x-Math.sin(a)*y,Math.sin(a)*x+Math.cos(a)*y,z];
const thresholds={truthLoss:1e-10,refPhase:1e-6,refLedger:2e-7,splitLedger:1e-10,finePhase:1e-3,coarsePhase:1e-3};
const boost=[1.8,-1.3,.9],angle=.673;
function localContact(r,v,intra){
 const r2=dot(r,r);
 if(r2>=R*R||r2<=inner2)return null;
 const radius=Math.sqrt(r2),u=mul(r,1/radius);
 const s=-dot(v,u),c=exactThreshold(intra);
 const w=1-radius/R,eta=(intra?.42:.72)*w*(r2/(r2+soft*soft));
 return {s,c,u,eta,weightedProxy:.5*(intra?1.1:3.2)*w*s*s};
}
function split(f,n,rotated=false){
 const {q,T}=f;
 const center=[.14,-.2,.09];
 const vCenter=[.07,.03,-.03];
 const pos0=[sub(center,mul(f.x,q/(1+q))),sum(center,mul(f.x,1/(1+q)))];
 const vel0=[sub(vCenter,mul(f.v,q/(1+q))),sum(vCenter,mul(f.v,1/(1+q)))];
 let [a,b]=rotated?pos0.map(x=>rotate(x,angle)):pos0, [av,bv]=rotated?vel0.map(v=>sum(rotate(v,angle),boost)):vel0;
 const p0=sumMass(av,bv,q),l0=sumMass(cross(a,av),cross(b,bv),q);
 const k0=.5*(dot(av,av)+q*dot(bv,bv)),mu=q/(1+q),h=T/n;
 let work=0,stockTally=0,rawProxyIntegral=0,insideSamples=0,activeSamples=0;
 let minRadius=Infinity,firstActive=null,lastActive=null,maxKickEnergyResid=0;
 for(let i=0;i<n;i++){
  a=sum(a,mul(av,h/2)); b=sum(b,mul(bv,h/2));
  const rel=sub(b,a),relVel=sub(bv,av);minRadius=Math.min(minRadius,norm(rel));
  const c=localContact(rel,relVel,f.intra);
  if(c){
   insideSamples++;
   if(c.s>c.c){
    const d=-Math.expm1(Math.log1p(-c.eta)*h/tRef)*(c.s-c.c);
    const dv=mul(c.u,d),prev=.5*(dot(av,av)+q*dot(bv,bv));
    av=sub(av,mul(dv,q/(1+q)));bv=sum(bv,mul(dv,1/(1+q)));
    const loss=.5*mu*d*(2*c.s-d);
    const after=.5*(dot(av,av)+q*dot(bv,bv));
    maxKickEnergyResid=Math.max(maxKickEnergyResid,Math.abs((prev-after)-loss));
    work+=loss;
    stockTally+=c.weightedProxy;
    rawProxyIntegral+=h*c.weightedProxy;
    firstActive??=(i+.5)*h;lastActive=(i+.5)*h;
    activeSamples++;
   }
  }
  a=sum(a,mul(av,h/2));b=sum(b,mul(bv,h/2));
 }
 const relativePosition=sub(b,a),relativeVelocity=sub(bv,av);
 const energyLoss=k0-.5*(dot(av,av)+q*dot(bv,bv)),p1=sumMass(av,bv,q),l1=sumMass(cross(a,av),cross(b,bv),q);
 return {a,b,av,bv,relativePosition,relativeVelocity,energyLoss,work,stockTally,rawProxyIntegral,
  insideSamples,activeSamples,minRadius,firstActive,lastActive,maxKickEnergyResid,
  energyResidual:Math.abs(energyLoss-work),momentumResidual:norm(sub(p1,p0)),angularResidual:norm(sub(l1,l0))};
}
function reference(f,n){
 // Evolve only relative displacement and velocity. Reconstruct coefficients from physical parameters,
 // independently of the lab-frame split code. Pass the work and proxy through the same RK stages.
 const mass=f.q/(1+f.q),intra=f.intra===true,h=f.T/n,cs=intra?.24:.045;
 const state=[...f.x,...f.v,0,0,0,0];
 let earliest=null,latest=null,min=Infinity,contactMin=Infinity;
 const derivative=(y)=>{
  const x=y.slice(0,3),v=y.slice(3,6),r=Math.hypot(...x),qv=x.reduce((s,q,i)=>s+q*v[i],0);
  const valid=r<.22&&r>.0001;
  const out=[...v,0,0,0,0,0,valid?1:0,0];
  if(!valid)return out;
  const s=-qv/r;
  if(s<=cs)return out;
  const w=(.22-r)/.22,centerTaper=1/(1+(soft/r)**2);
  const k=-Math.log(1-(intra?.42:.72)*w*centerTaper)/tRef;
  const amp=k*(s-cs);
  for(let i=0;i<3;i++)out[3+i]=x[i]*amp/r;
  out[6]=mass*s*amp;
  out[7]=(.5*(intra?1.1:3.2))*s*s*w;
  out[9]=1;
  return out;
 };
 for(let i=0;i<n;i++){
  const k1=derivative(state);
  const k2=derivative(sum(state,mul(k1,h/2)));
  const k3=derivative(sum(state,mul(k2,h/2)));
  const k4=derivative(sum(state,mul(k3,h)));
  for(let j=0;j<state.length;j++)state[j]+=h*(k1[j]+2*k2[j]+2*k3[j]+k4[j])/6;
  const r=norm(state.slice(0,3));min=Math.min(min,r);
  if(k1[9]||k2[9]||k3[9]||k4[9]){
   earliest??=i*h;latest=(i+1)*h;contactMin=Math.min(contactMin,r);
  }
 }
 const relativePosition=state.slice(0,3),relativeVelocity=state.slice(3,6);
 const energyLoss=.5*mass*(dot(f.v,f.v)-dot(relativeVelocity,relativeVelocity));
 return {relativePosition,relativeVelocity,energyLoss,work:state[6],rawProxyIntegral:state[7],
  insideTime:state[8],activeTime:state[9],earliest,latest,minRadius:min,contactMin:Number.isFinite(contactMin)?contactMin:null,
  energyResidual:Math.abs(energyLoss-state[6])};
}
function straight(f){
 // Independent straight-line entrance witness. Decompose initial relative position into
 // components parallel and orthogonal to constant velocity. The positive-excess condition
 // supplies a second exit in addition to the geometric radius and inner exclusion.
 const speed=norm(f.v),along=dot(f.x,f.v)/speed,impact2=Math.max(0,dot(f.x,f.x)-along*along);
 const t=Math.max(0,Math.min(f.T,-along/speed)),r=norm(sum(f.x,mul(f.v,t))),cs=exactThreshold(f.intra);
 if(impact2>=R*R||speed<=cs)return {closestTime:t,closestRadius:r,hasGeometryContact:r<R,activeInterval:null};
 const entry=-Math.sqrt(R*R-impact2),atThreshold=-cs*Math.sqrt(impact2/(speed*speed-cs*cs));
 const innerEntry=impact2<inner2?-Math.sqrt(inner2-impact2):0;
 const t0=Math.max(0,(entry-along)/speed),t1=Math.min(f.T,(Math.min(atThreshold,innerEntry)-along)/speed);
 return {closestTime:t,closestRadius:r,hasGeometryContact:r<R,activeInterval:t0<t1?[t0,t1]:null};
}
const result=[];
for(const f of cases){
 const control=reference(f,4096), ref=reference(f,16384);
 const referencePositionResidual=norm(sub(control.relativePosition,ref.relativePosition));
 const referenceVelocityResidual=norm(sub(control.relativeVelocity,ref.relativeVelocity));
 assert.ok(referencePositionResidual<thresholds.refPhase&&referenceVelocityResidual<thresholds.refPhase&&ref.energyResidual<thresholds.refLedger);
 const active=ref.energyLoss>thresholds.truthLoss;
 const rows=[];
 for(const n of steps){
  const m=split(f,n), transformed=split(f,n,true);
  const galileanPosition=norm(sub(transformed.relativePosition,rotate(m.relativePosition,angle)));
  const galileanVelocity=norm(sub(transformed.relativeVelocity,rotate(m.relativeVelocity,angle)));
  const galileanLedger=Math.abs(transformed.work-m.work);
  const pos=norm(sub(m.relativePosition,ref.relativePosition)), vel=norm(sub(m.relativeVelocity,ref.relativeVelocity));
  assert.ok([pos,vel,m.work,m.energyLoss,m.angularResidual,m.momentumResidual,m.energyResidual].every(Number.isFinite));
  assert.ok(m.work>=0&&m.energyResidual<thresholds.splitLedger&&m.angularResidual<thresholds.splitLedger&&m.momentumResidual<thresholds.splitLedger);
  assert.ok(galileanPosition<1e-10&&galileanVelocity<1e-10&&galileanLedger<1e-10);
  const detected=m.work>thresholds.truthLoss;
  rows.push({n,...m,galileanPosition,galileanVelocity,galileanLedger,
   miss:active&&!detected,falseContact:!active&&detected,positionError:pos,velocityError:vel,
   workError:Math.abs(m.work-ref.work),proxyIntegralError:Math.abs(m.rawProxyIntegral-ref.rawProxyIntegral)});
 }
 result.push({f,straight:straight(f),control,ref,active,referencePositionResidual,referenceVelocityResidual,rows});
}
const cuts=steps.map(n=>{
 const rows=result.map(x=>x.rows.find(y=>y.n===n));
 return {n,misses:rows.filter(x=>x.miss).length,falseContacts:rows.filter(x=>x.falseContact).length,
  worstPosition:Math.max(...rows.map(x=>x.positionError)),worstVelocity:Math.max(...rows.map(x=>x.velocityError))};
});
const first=cuts[0], fine=cuts.at(-1),penultimate=cuts.at(-2);
const pass=(row,tol)=>row.misses===0&&row.falseContacts===0&&row.worstPosition<tol&&row.worstVelocity<tol;
console.log(JSON.stringify({R,soft,tRef,thresholds,boost,angle,platform:process.platform,node:process.version,
 coarseGate:pass(first,thresholds.coarsePhase),fineGate:pass(fine,thresholds.finePhase)&&fine.worstPosition<penultimate.worstPosition&&fine.worstVelocity<penultimate.worstVelocity,
 cuts,result},null,2));
