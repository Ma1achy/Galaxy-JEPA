import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
const referenceBytes=readFileSync(new URL('./exp0268-source.mjs',import.meta.url));
const prior=referenceBytes.toString();
const sourceHash=createHash('sha256').update(referenceBytes).digest('hex');
const start=prior.indexOf('const sum='),end=prior.indexOf('function straight(');
assert.ok(start>=0&&end>start);
const R=.22,soft=.006,inner2=1e-8,tRef=.056;
const helpers=new Function('R','soft','inner2','tRef',
 prior.slice(start,end)+'return {sum,sub,mul,dot,norm,cross,sumMass,rotate,exactThreshold,localContact,split,reference,boost,angle};');
const {sum,sub,mul,dot,norm,cross,sumMass,rotate,exactThreshold,localContact,split,reference,boost,angle}=helpers(R,soft,inner2,tRef);
const held=[
 {id:'broad-offset',x:[-.48,.04,.11],v:[.72,-.023,-.043],T:1.2,q:.25},
 {id:'early-fast-crossing',x:[-.75,.0791,-.024],v:[7.35,.023,.007],T:.42,q:.29},
 {id:'late-fast-crossing',x:[-1.75,.06,.055],v:[4.98,-.055,.025],T:.40,q:.16},
 {id:'near-tangent-active',x:[-.35,.21980,0],v:[1.25,0,0],T:.57,q:.33},
 {id:'near-tangent-subthreshold',x:[-.35,.21986,0],v:[1.25,0,0],T:.57,q:.33},
 {id:'near-tangent-outside',x:[-.35,.22000000001,0],v:[1.25,0,0],T:.57,q:.33},
 {id:'exact-tangent',x:[-.35,.22,0],v:[1.25,0,0],T:.57,q:.33},
 {id:'exact-sound-threshold',x:[-.146,0,0],v:[.045,0,0],T:.28,q:.33},
 {id:'near-threshold-active',x:[-.146,0,0],v:[.0450002,0,0],T:.28,q:.33},
 {id:'near-threshold-inactive',x:[-.146,0,0],v:[.04499999998,0,0],T:.28,q:.33},
 {id:'minor-close',x:[-.11,.013,-.003],v:[.64,.02,-.015],T:.43,q:.08},
 {id:'intra-oblique',x:[-.43,.09,-.03],v:[1.1,.07,.021],T:.73,q:1,intra:true}
];
const tiers=[
 {name:'swept-1',maxDt:.028,maxPath:.04},
 {name:'swept-2',maxDt:.014,maxPath:.02},
 {name:'swept-3',maxDt:.007,maxPath:.01},
 {name:'swept-4',maxDt:.0035,maxPath:.005}
];
function rootsWindow(r,v,dt,intra){
 const a=dot(v,v),rate=Math.sqrt(a),c=exactThreshold(intra);
 if(!(rate>c))return null;
 const b=2*dot(r,v),impactVector=cross(r,v),impact=dot(impactVector,impactVector)/a;
 const sep=R*R-impact;
 if(sep<=0)return null;
 const space=Math.sqrt(a*sep);
 const signed=-.5*b-(b>=0?space:-space);
 if(signed===0)return null;
 const d=dot(r,r)-R*R;
 const roots=[signed/a,d/signed].sort((x,y)=>x-y);
 const closest=-.5*b/a;
 const threshold=closest-c*Math.sqrt(impact/(a-c*c))/rate;
 const inward=impact<inner2?closest-Math.sqrt((inner2-impact)/a):closest;
 const begin=Math.max(0,roots[0]),end=Math.min(dt,roots[1],threshold,inward);
 if(!(end-begin>64*Number.EPSILON*Math.max(dt,1)))return null;
 return {begin,end,outerRoots:roots,threshold,inward,impact:Math.sqrt(impact)};
}
function independentInterval(r,v,dt,intra){
 const velocity=Math.hypot(...v),c=intra?.24:.045;
 if(velocity<=c)return null;
 const u=v.map(x=>x/velocity),p=r.reduce((s,x,i)=>s+x*u[i],0);
 const b=Math.hypot(...r.map((x,i)=>x-p*u[i]));
 if(b>=R)return null;
 const start=Math.max(0,(-Math.sqrt((R-b)*(R+b))-p)/velocity);
 const limit=-c*b/Math.sqrt((velocity-c)*(velocity+c));
 const inner=b<Math.sqrt(inner2)?-Math.sqrt(inner2-b*b):0;
 const stop=Math.min(dt,(Math.min(limit,inner)-p)/velocity);
 return stop>start?[start,stop]:null;
}
const nodes=[-.9602898564975363,-.7966664774136267,-.525532409916329,-.1834346424956498,
 .1834346424956498,.525532409916329,.7966664774136267,.9602898564975363];
const weights=[.1012285362903763,.2223810344533745,.3137066458778873,.362683783378362,
 .362683783378362,.3137066458778873,.2223810344533745,.1012285362903763];
function flightPower(f,t){
 const d=sum(f.x,mul(f.v,t)),raw=localContact(d,f.v,f.intra);
 if(!raw||raw.s<=raw.c)return 0;
 return f.q/(1+f.q)*raw.s*(raw.s-raw.c)*(-Math.log1p(-raw.eta)/tRef);
}
function quadrature(f,interval,splits,gauss){
 if(!interval)return 0;
 const h=(interval[1]-interval[0])/splits;
 let tally=0;
 for(let i=0;i<splits;i++){
  const center=interval[0]+(i+.5)*h;
  if(gauss)for(let j=0;j<nodes.length;j++)tally+=h/2*weights[j]*flightPower(f,center+h/2*nodes[j]);
  else tally+=h*flightPower(f,center);
 }
 return tally;
}
function march(f,tier,rotated=false){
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
 let work=0,raw=0,clock=0,steps=0,activeSteps=0,freeSteps=0,zeros=0;
 const drift=h=>{a=sum(a,mul(av,h)); b=sum(b,mul(bv,h));clock+=h;};
 while(clock<T&&steps<2000){
  steps++;
  const remaining=T-clock;
  if(remaining<64*Number.EPSILON*Math.max(T,1)){drift(remaining);break;}
  const d=sub(b,a),dv=sub(bv,av),win=rootsWindow(d,dv,remaining,f.intra);
  if(!win){freeSteps++;drift(remaining);break;}
  const eventTime=64*Number.EPSILON*Math.max(T,1);
  if(win.begin>eventTime){freeSteps++;drift(win.begin);continue;}
  const dt=Math.min(remaining,win.end,tier.maxDt,tier.maxPath/norm(dv));
  if(dt<=eventTime){zeros++;drift(dt);continue;}
  drift(dt/2);
  const c=localContact(sub(b,a),sub(bv,av),f.intra);
  if(c&&c.s>c.c){
   const delta=-Math.expm1(Math.log1p(-c.eta)*dt/tRef)*(c.s-c.c);
   const change=mul(c.u,delta);
   av=sub(av,mul(change,q/(1+q)));bv=sum(bv,mul(change,1/(1+q)));
   work+=.5*mu*delta*(2*c.s-delta);
   raw+=c.weightedProxy*dt;
   activeSteps++;
  }else zeros++;
  drift(dt/2);
 }
 const mom=sumMass(av,bv,q),ang=sumMass(cross(a,av),cross(b,bv),q);
 const loss=eng0-.5*(dot(av,av)+q*dot(bv,bv));
 return {relativePosition:sub(b,a),relativeVelocity:sub(bv,av),work,loss,raw,clock,
  steps,activeSteps,freeSteps,zeros,capped:clock<T-1e-12,energyError:Math.abs(loss-work),
  momentumError:norm(sub(mom,mom0)),angularError:norm(sub(ang,ang0))};
}
const truth=1e-10,results=[];
for(const f of held){
 const ref=reference(f,32768),control=reference(f,8192);
 const dp=norm(sub(ref.relativePosition,control.relativePosition)),dv=norm(sub(ref.relativeVelocity,control.relativeVelocity));
 assert.ok(dp<1e-6&&dv<1e-6&&ref.energyResidual<2e-7,f.id+' reference insufficient');
 const exact=rootsWindow(f.x,f.v,f.T,f.intra),window=exact?[exact.begin,exact.end]:null;
 const independent=independentInterval(f.x,f.v,f.T,f.intra);
 assert.equal(Boolean(window),Boolean(independent),f.id+' geometry contrast');
 const intervalError=window?norm(sub(window,independent)):0;
 assert.ok(intervalError<1e-9);
 const workFlight=quadrature(f,window,32,true),referenceFlight=quadrature(f,independent,131072,false);
 assert.ok(workFlight>=0&&Math.abs(workFlight-referenceFlight)<2e-8);
 const baseline=split(f,1);
 const active=ref.work>truth;
 const rows=tiers.map(tier=>{
  const m=march(f,tier),trans=march(f,tier,true);
  const boostP=norm(sub(trans.relativePosition,rotate(m.relativePosition,angle)));
  const boostV=norm(sub(trans.relativeVelocity,rotate(m.relativeVelocity,angle)));
  const boostWork=Math.abs(trans.work-m.work);
  const errPos=norm(sub(m.relativePosition,ref.relativePosition)),errVel=norm(sub(m.relativeVelocity,ref.relativeVelocity));
  const detect=m.work>truth;
  assert.ok([m.loss,m.work,errPos,errVel].every(Number.isFinite)&&m.work>=0);
  return {tier:tier.name,m,boostP,boostV,boostWork,errPos,errVel,errLoss:Math.abs(m.work-ref.work),
   miss:active&&!detect,falseContact:!active&&detect};
 });
 results.push({f,ref,control,dp,dv,active,exact,independent,intervalError,workFlight,referenceFlight,
  baseline:{...baseline,miss:active&&baseline.work<=truth,falseContact:!active&&baseline.work>truth,
   errPos:norm(sub(baseline.relativePosition,ref.relativePosition)),errVel:norm(sub(baseline.relativeVelocity,ref.relativeVelocity))},
   rows});
}
const stats=[{tier:'single-midpoint',rows:results.map(x=>x.baseline),baseline:true},
 ...tiers.map((x,i)=>({tier:x.name,rows:results.map(r=>r.rows[i])}))].map(z=>{
 const {tier,rows}=z,worst=k=>Math.max(...rows.map(x=>x[k]));
 return {tier,mp:rows.filter(r=>r.miss).length,fp:rows.filter(r=>r.falseContact).length,errPos:worst('errPos'),errVel:worst('errVel'),
   capped:rows.filter(r=>r.m?.capped).length,maxSteps:Math.max(...rows.map(x=>x.m?.steps??1)),
   failures:rows.filter(r=>r.boostP>=1e-9||r.boostV>=1e-9||r.boostWork>=1e-9||r.m?.energyError>=1e-10||
      r.m?.momentumError>=1e-10||r.m?.angularError>=1e-10).length};
});
const fine=stats.at(-1),prev=stats.at(-2);
const passed=fine.mp===0&&fine.fp===0&&fine.capped===0&&fine.failures===0&&fine.errPos<1e-3&&fine.errVel<1e-3&&
 fine.errPos<=prev.errPos&&fine.errVel<=prev.errVel;
console.log(JSON.stringify({sourceHash,platform:process.platform,node:process.version,tiers,truth,stats,passed,results},null,2));
