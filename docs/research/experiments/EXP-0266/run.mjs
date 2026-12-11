import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {fileURLToPath} from 'node:url';
const priorPath=fileURLToPath(new URL('./prior-exp0264.json',import.meta.url));
const priorBytes=readFileSync(priorPath);
const inputHash=createHash('sha256').update(priorBytes).digest('hex');
const prior=JSON.parse(priorBytes);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const plus=(a,b)=>a.map((x,i)=>x+b[i]);
const minus=(a,b)=>a.map((x,i)=>x-b[i]);
const mul=(a,b)=>a.map(x=>x*b);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>Math.hypot(...a);
const flat=z=>z.flat();
const tref=.056;
const levels=[1,2,4,8,16,32,64];
function budgets(z,u){
 let momentum=[0,0,0],angular=[0,0,0],energy=0;
 for(let i=0;i<z.length;i++){
  const v=u[i],p=mul(v,z[i].m);
  momentum=plus(momentum,p);
  angular=plus(angular,cross(z[i].x,p));
  energy+=.5*dot(v,p);
 }
 return {momentum,angular,energy};
}
function pairConfig(z,i,j,tidal){
 const dx=minus(z[j].x,z[i].x),r2=dot(dx,dx);
 if(r2>=.22*.22||r2<=1e-8)return null;
 const inter=z[i].gal!==z[j].gal;
 if(!inter&&!tidal)return null;
 const r=Math.sqrt(r2),w=1-r/.22,m0=z[i].m,m1=z[j].m;
 const etaRef=(inter?.72:.42)*w;
 return {i,j,u:mul(dx,1/r),mu:m0*m1/(m0+m1),f0:m1/(m0+m1),f1:m0/(m0+m1),
   sound:inter?.045:.24,etaRef,rate:-Math.log1p(-etaRef)/tref,proxyWeight:(inter?3.2:1.1)*w};
}
function edges(z,order,tidal){
 const out=[];
 for(let i=0;i<order.length;i++)for(let j=order.length-1;j>i;j--){
  const e=pairConfig(z,order[i],order[j],tidal);
  if(e)out.push(e);
 }
 return out;
}
function march(z,steps,order,which,dtTotal=tref,precision='f64',tidal=true){
 const pairs=edges(z,order,tidal),initial=z.map(t=>t.v),v=initial.map(w=>[...w]);
 const dt=dtTotal/steps,f=precision==='f32'?Math.fround:x=>x;
 let gross=0,tally=0,hits=0;
 for(let k=0;k<steps;k++)for(const p of pairs){
  const s=-dot(minus(v[p.j],v[p.i]),p.u);
  if(s<=p.sound)continue;
  const eta=which==='legacy'?p.etaRef:-Math.expm1(-p.rate*dt);
  const impulse=eta*(s-p.sound),delta=mul(p.u,impulse);
  // Product form avoids cancellation in the tiny-step energy witness.
  gross+=.5*p.mu*impulse*(2*s-impulse);
  tally+=.5*s*s*p.proxyWeight;
  hits++;
  v[p.i]=minus(v[p.i],mul(delta,p.f0)).map(f);
  v[p.j]=plus(v[p.j],mul(delta,p.f1)).map(f);
 }
 const old=budgets(z,initial),next=budgets(z,v),actual=old.energy-next.energy;
 return {v,hits,gross,tally,actual,energyLedgerError:Math.abs(actual-gross),
  momentumError:norm(minus(next.momentum,old.momentum)),angularError:norm(minus(next.angular,old.angular))};
}
function simultaneous(z,steps,dtTotal){
 // Reconstruct independent lexicographic pair geometry and decay coefficients.
 const calc=(v)=>{
  const a=z.map(()=>[0,0,0]);
  for(let i=0;i<z.length;i++)for(let j=i+1;j<z.length;j++){
   const dx=minus(z[j].x,z[i].x),r=norm(dx);
   if(r>=.22||r<=1e-4)continue;
   const u=mul(dx,1/r),between=z[i].gal!==z[j].gal;
   const excess=Math.max(0,dot(minus(v[i],v[j]),u)-(between?.045:.24));
   const rate=-Math.log(1-(between?.72:.42)*(1-r/.22))/tref;
   // Re-express acceleration as signed force divided by mass to avoid sharing integration code.
   const force=mul(u,excess*rate/(1/z[i].m+1/z[j].m));
   a[i]=minus(a[i],mul(force,1/z[i].m));
   a[j]=plus(a[j],mul(force,1/z[j].m));
  }
  return a;
 };
 const dt=dtTotal/steps,advance=(v,a,h)=>v.map((p,i)=>plus(p,mul(a[i],h)));
 let y=z.map(p=>p.v);
 for(let i=0;i<steps;i++){
  const k1=calc(y),k2=calc(advance(y,k1,dt/2)),k3=calc(advance(y,k2,dt/2)),k4=calc(advance(y,k3,dt));
  y=y.map((p,j)=>plus(p,mul(plus(plus(k1[j],mul(k2[j],2)),plus(mul(k3[j],2),k4[j])),dt/6)));
 }
 return y;
}
const fromPrior=m=>m.c.slots.map((p,i)=>({m:p.gal===0?1:m.c.q,gal:p.gal,x:m.stages[0].x.slice(i*3,i*3+3),v:m.stages[0].v.slice(i*3,i*3+3)}));
const pair=[];
for(const m of prior.pairs){
 const z=fromPrior(m),init=z.map(t=>t.v),[cfg]=edges(z,[0,1],m.c.tidal);
 const expectedInitial=m.stages[1].v;
 const reference=march(z,1,[0,1],'scaled',tref,'f32',m.c.tidal);
 assert.ok(norm(minus(flat(reference.v),expectedInitial))<5e-7);
 for(const dt of [tref/2,tref,tref*3]){
  const target=(!cfg||m.ref.speed<=cfg.sound)?m.ref.speed:
    cfg.sound+(m.ref.speed-cfg.sound)*Math.exp(-cfg.rate*dt);
  for(const n of levels){
   const y=march(z,n,[0,1],'scaled',dt,'f64',m.c.tidal);
   const v64Error=cfg?Math.abs(dot(minus(y.v[0],y.v[1]),cfg.u)-target):norm(minus(flat(y.v),flat(init)));
   const y32=march(z,n,[0,1],'scaled',dt,'f32',m.c.tidal);
   const v32Error=cfg?Math.abs(dot(minus(y32.v[0],y32.v[1]),cfg.u)-target):norm(minus(flat(y32.v),flat(init)));
   assert.ok(v64Error<1e-13 && y.energyLedgerError<1e-13 && y.momentumError<1e-13 && y.angularError<1e-13);
   pair.push({r:m.r,inter:m.inter,mach:m.mach,q:m.q,oblique:m.oblique??false,tidal:m.c.tidal,n,dt,
    target,v64Error,v32Error,y,y32,legacyError:norm(minus(flat(reference.v),expectedInitial))});
  }
 }
}
function orders(ix){
 if(!ix.length)return [[]];
 return ix.flatMap((x,i)=>orders(ix.filter((_,j)=>j!==i)).map(y=>[x,...y]));
}
function transformed(z,t,boost){
 const turn=([x,y,w])=>[Math.cos(t)*x-Math.sin(t)*y,Math.sin(t)*x+Math.cos(t)*y,w];
 return z.map(p=>({...p,x:turn(p.x),v:plus(turn(p.v),boost)}));
}
const tetra=[
 {m:1,gal:0,x:[0,0,0],v:[.24,.11,.12]},
 {m:.12,gal:1,x:[.10,.008,.003],v:[-.24,.089,.04]},
 {m:.12,gal:1,x:[.031,.108,.015],v:[.074,-.33,.035]},
 {m:1,gal:0,x:[.025,.034,.101],v:[.006,-.044,-.2]}
];
const stats=[],vehicles=[['prior-trio',fromPrior(prior.orders[0])],['tetrahedral',tetra]];
for(const [id,z] of vehicles){
 const coarse=simultaneous(z,1024,tref),ref=simultaneous(z,2048,tref);
 const err=norm(minus(flat(ref),flat(coarse)));
 assert.ok(err<1e-11);
 const all=orders(z.map((_,i)=>i)),rows=[];
 for(const n of levels){
  const scenarios=[];
  for(const order of all){
   const scaled=march(z,n,order,'scaled'),legacy=march(z,n,order,'legacy'),scaled32=march(z,n,order,'scaled',tref,'f32');
   assert.ok(scaled.momentumError<1e-13&&scaled.angularError<1e-13&&scaled.actual>=0&&scaled.energyLedgerError<1e-13);
   const trg=transformed(z,.91,[1.25,-.65,2.125]), y=march(trg,n,order,'scaled');
   const transformedOutput=transformed(z.map((p,i)=>({...p,v:scaled.v[i]})),.91,[1.25,-.65,2.125]);
   const galileanResidual=norm(minus(flat(y.v),flat(transformedOutput.map(p=>p.v))));
   assert.ok(galileanResidual<1e-13);
   scenarios.push({order,scaled,legacy,scaled32,galileanResidual,
      scaledError:norm(minus(flat(scaled.v),flat(ref))),legacyError:norm(minus(flat(legacy.v),flat(ref))),
      scaled32Error:norm(minus(flat(scaled32.v),flat(ref)))});
  }
  const worst=k=>Math.max(...scenarios.map(x=>x[k]));
  const spread=k=>Math.max(...scenarios.flatMap(a=>scenarios.map(b=>norm(minus(flat(a[k].v),flat(b[k].v))))));
  rows.push({n,scenarios,error:worst('scaledError'),legacyError:worst('legacyError'),f32Error:worst('scaled32Error'),
   spread:spread('scaled'),legacySpread:spread('legacy')});
 }
 const final=rows.slice(-3);
 const descending=key=>final[0][key]>final[1][key]&&final[1][key]>final[2][key];
 const passes=descending('error')&&descending('spread')&&rows[3].error/rows[6].error>=4;
 stats.push({id,z,ref,err,rows,passes});
}
console.log(JSON.stringify({inputHash,platform:process.platform,node:process.version,pair,stats},null,2));
