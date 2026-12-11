import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join,resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const dir=fileURLToPath(new URL('.',import.meta.url));
const web=resolve(process.argv[2],'web');
const source=readFileSync(join(web,'src/photometric/sim/merger-sim.ts'),'utf8');
const sha=x=>createHash('sha256').update(x).digest('hex');
assert.equal(sha(source),'682b9a8314d2520431de5b79a3c3d77ae507f556773c8dd3c5d690fe6c5d5267');
const esbuild=createRequire(join(web,'package.json'))('esbuild');
const between=(a,b)=>{const x=source.indexOf(a),y=source.indexOf(b,x);assert.ok(x>=0&&y>x);return source.slice(x,y);};
const declarations=source.split('\n').filter(x=>/^const (MERGER_DT|GAS_COLL_EVERY|HASH_GRID_N|HASH_GRID_SPAN) = /.test(x)).join('\n');
const collisionRaw=between('  const runCollisionalGasAndTailSelfGravity =','  const recordSnap =');
const kick=between('  const kickTracers =','  let snapPtr =');
const arrays=between('  const nCells =','  const runCollisionalGasAndTailSelfGravity =');
const preamble=[
 'export function run(c:any){',
 ' const nGasTotal=c.slots.length,nTracers=nGasTotal,gasStart=0,q=c.q;',
 ' const xs=Float32Array.from(c.slots.flatMap((p:any)=>p.x)),vs=Float32Array.from(c.slots.flatMap((p:any)=>p.v));',
 ' const gasDens=new Float32Array(nGasTotal),gasShock=new Float32Array(nGasTotal).fill(c.initialShock??0);',
 ' const galArr=Uint8Array.from(c.slots.map((p:any)=>p.gal)),roleArr=Uint8Array.from(c.slots.map((p:any)=>p.role??3));',
 ' const cp=c.core||[-.37,0,0,.37,0,0];',
 ' const trackVelocity=c.coreV??0;',
 ' const coreTrackPos=Float32Array.from([...cp,...cp.map((x:number,i:number)=>i%3===2?x+trackVelocity*MERGER_DT:x)]);',
 ' const coreTrackAcc=new Float32Array(12),satHaloShare=new Float32Array(2);',
 ' const a0Out=new Float64Array(3),a1Out=new Float64Array(3);',
 ' const accelFromGalaxy3D=(_g:any,_x:number,_y:number,_z:number,_w:number,out:Float64Array)=>out.fill(0);',
 ' const gals=[0,1].map(()=>({rd:c.rd,rmax:100,n:[0,0,1]}));',
 ' const firstPeriStep=c.tidal?1:2;',
 ' let curShockSfrMult=1;const observed:any[]=[];',
 ' const remember=()=>({x:Array.from(xs),v:Array.from(vs),density:Array.from(gasDens),shock:Array.from(gasShock),sfr:curShockSfrMult});',
 ' observed.push(remember());'
].join('\n');
const collision=collisionRaw.replace('while (h >= 0 && guard < 18)','while (h > g)')
 .replace('if (isOuterTail && cM > 2.5 * mI)','if (c.mode!=="diss" && isOuterTail && cM > 2.5 * mI)')
 .replace('if (isOuterTail) {','if (c.mode!=="diss" && isOuterTail) {')
 .replace('if (vNorm < -vSound) {','if (c.mode!=="gravity" && vNorm < -vSound) {');
assert.equal((collisionRaw.match(/while \(h >= 0 && guard < 18\)/g)||[]).length,1);
const body=declarations+'\n'+preamble+'\n'+arrays+collision+kick+'\n'+
 ' for(let i=0;i<c.steps;i++){if(c.mode==="cool")kickTracers(1,c.dt);else runCollisionalGasAndTailSelfGravity(1,c.dt);observed.push(remember());} return observed; }\n';
const file=join(dir,'extracted.mjs');
const compiled=await esbuild.transform(body,{loader:'ts',format:'esm'});
writeFileSync(file,compiled.code);
const {run}=await import(pathToFileURL(file));
const v3=(x,i)=>x.slice(3*i,3*i+3);
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const scale=(a,b)=>a.map(x=>b*x);
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const sub=(a,b)=>a.map((x,i)=>x-b[i]);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norms=a=>Math.hypot(...a);
const item=(name,x,v,gal=0,role=3)=>({name,x,v,gal,role});
const nominal=.056;
const shell=(slots,q=.33,mode='joint',dt=nominal,steps=1,rd=1,tidal=true)=>({slots,q,mode,dt,steps,rd,tidal});
const mass=(c,i)=>c.slots[i].gal===0?1:c.q;
function budgets(c,z){
 let p=[0,0,0],l=[0,0,0],k=0,mt=0;
 for(let i=0;i<c.slots.length;i++){
  const m=mass(c,i),v=v3(z.v,i),mv=scale(v,m);
  p=add(p,mv);l=add(l,cross(v3(z.x,i),mv));k+=.5*m*dot(v,v);mt+=m;
 }
 return {p,l,k,comV:scale(p,1/mt)};
}
function measure(c){
 const stages=run(c);
 const start=budgets(c,stages[0]),end=budgets(c,stages.at(-1));
 return {c,stages,changes:{p:sub(end.p,start.p),comV:sub(end.comV,start.comV),l:sub(end.l,start.l),k:end.k-start.k,
   stepK:stages.slice(1).map((x,i)=>budgets(c,x).k-budgets(c,stages[i]).k)}};
}
function referencePair(m){
 const c=m.c,b=m.stages[0],e=m.stages[1];
 const a=v3(b.x,0),d=sub(v3(b.x,1),a),r=norms(d),u=scale(d,1/r);
 const v0=v3(b.v,0),v1=v3(b.v,1),relative=sub(v1,v0),speed=-dot(relative,u);
 const m0=mass(c,0),m1=mass(c,1),sum=m0+m1,mu=m0*m1/sum;
 const inter=c.slots[0].gal!==c.slots[1].gal,cs=inter?.045:.24;
 const w=(r<.22&&r>1e-4)?1-r/.22:0;
 const eta=(inter?.72:.42)*w,active=(inter||c.tidal)&&w>0&&speed>cs;
 const loss=active ? eta*(speed-cs) : 0;
 const expected=[...sub(v0,scale(u,m1/sum*loss)),...add(v1,scale(u,m0/sum*loss))];
 const deltaK=.5*mu*((speed-loss)**2-speed**2);
 const expectedShock=active?.5*speed**2*w*(inter?3.2:1.1):0;
 const velError=norms(sub(e.v,expected));
 const kError=Math.abs(m.changes.k-deltaK);
 const expectedDensity=1+w;
 assert.ok(velError<4e-7 && kError<4e-7);
 assert.ok(norms(m.changes.p)<4e-7 && norms(m.changes.l)<4e-7);
 assert.ok(Math.abs(e.density[0]-expectedDensity)<2e-7 && Math.abs(e.density[1]-expectedDensity)<2e-7);
 assert.ok(e.shock.every(z=>Math.abs(z-expectedShock)<4e-7));
 return {inter,cs,speed,expected,deltaK,expectedShock,w,velError,kError,active};
}
const pairs=[];
for(const q of [.12,.33,1])for(const inter of [false,true])for(const r of [.02,.11,.214,.23])
 for(const mach of [-1.25,0,.5,1,1.01,2,6]){
 const s=mach*(inter?.045:.24);
 const c=shell([item('a',[-r/2,0,0],[s/2,.032,0]),item('b',[r/2,0,0],[-s/2,-.032,.012],inter?1:0)],q);
 const m=measure(c);pairs.push({q,inter,r,mach,...m,ref:referencePair(m)});
}
for(const inter of [false,true]){
 const c=shell([item('a',[-.04,0,0],[.28,0,0]),item('b',[.04,0,0],[-.28,0,0],inter?1:0)],.33,'joint',nominal,1,.1,false);
 // Explicit large separation disables the pre-pericenter near-core gate.
 c.rd=1;c.core=[-3,0,0,3,0,0];c.mode='diss';
 const m=measure(c);pairs.push({q:.33,inter,inactiveTidal:true,...m,ref:referencePair(m)});
}
const u=[2/3,-1/3,2/3], origin=[.13,-.17,.09];
for(const gals of [[0,1],[1,1]]){
 const c=shell([item('a',add(origin,scale(u,-.058)),[.36,-.09,.32],gals[0]),
                item('b',add(origin,scale(u,.058)),[-.36,.12,-.33],gals[1])],.12);
 const m=measure(c);pairs.push({q:.12,inter:gals[0]!==gals[1],oblique:true,...m,ref:referencePair(m)});
}
const small=[item('a',[-.081,.004,-.002],[.35,.04,.02]),item('b',[.006,-.009,0],[.06,-.02,.014],1),item('c',[.082,.008,.007],[-.29,.011,-.008])];
const permutations=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
const orders=permutations.map(indices=>{
 const m=measure(shell(indices.map(i=>small[i]),.33,'diss'));
 const final=m.stages.at(-1);
 return {...m,byId:small.map(p=>v3(final.v,m.c.slots.findIndex(s=>s.name===p.name)))};
});
const rotate=(a,t)=>[a[0],Math.cos(t)*a[1]-Math.sin(t)*a[2],Math.sin(t)*a[1]+Math.cos(t)*a[2]];
const around=[item('H0',[2.245,.017,.019],[.095,.04,.003]),item('H1',[2.212,-.019,.014],[.02,.02,-.008]),
 item('H2',[2.219,.015,-.031],[-.098,-.04,.024]),item('L0',[2.319,.044,.019],[-.12,.01,-.02],1),
 item('L1',[2.301,-.037,-.012],[.018,.023,.01],1),item('L2',[2.287,.014,-.040],[-.005,.034,-.01],1)];
const rotation=[];
for(const group of ['moving','rest'])for(const angle of [0,Math.PI/8,Math.PI/4,Math.PI/2,Math.PI/3]){
 const sites=around.map(s=>({...s,x:rotate(s.x,angle),v:group==='rest'?[0,0,0]:rotate(s.v,angle)}));
 for(const mode of ['gravity','diss','joint']){
 const m=measure(shell(sites,.12,mode));
 rotation.push({group,angle,mode,...m,unrotatedMomentum:rotate(m.changes.p,-angle)});
 }
}
const unilateral=measure(shell([item('primary',[2.2,.02,.015],[0,0,0]),item('secondary',[2.3,.02,.015],[0,0,0],1)],.12,'gravity'));
const gravityReference=(()=>{
 const init=unilateral.stages[0],m1=unilateral.c.q,x0=v3(init.x,0),x1=v3(init.x,1);
 const f=Math.fround, cellMass=f(1+m1);
 assert.ok(cellMass>2.5*m1 && cellMass<2.5);
 const center=x0.map((x,i)=>f(x+m1*x1[i])/cellMass);
 const r=sub(center,x1);
 const inv=(dot(r,r)+.025)**(-1.5);
 const v=scale(r,.0042*cellMass*nominal*inv);
 const predictedMomentum=scale(v,m1);
 const momentumResidual=norms(sub(predictedMomentum,unilateral.changes.p));
 assert.ok(momentumResidual<1e-8);
 return {cellMass,center,v,predictedMomentum,momentumResidual};
})();
const cadence=[];
for(const [label,sites,q] of [['pair',[item('a',[-.055,0,0],[.21,0,0]),item('b',[.055,0,0],[-.21,0,0],1)],.12],['outer',around,.12]]){
 for(const n of [1,2,4]){
  for(const mode of (label==='pair'?['diss']:['gravity','joint'])) cadence.push({label,n,mode,...measure(shell(sites,q,mode,nominal/n,n))});
 }
}
const uniform=measure(shell([item('gasA',[.11,.04,0],[0,0,.3]),item('gasB',[-.11,.04,0],[0,0,.3],1)],.12,'cool',.028));
const moving=measure({...uniform.c,coreV:.4});
const flow=measure(shell([item('collisionless',[0,0,0],[0,0,.3],0,2)],.12,'cool',.028));
const stationary=measure(shell([item('a',[0,0,0],[0,0,0]),item('b',[.04,0,0],[0,0,0]),item('c',[.07,0,0],[0,0,0],1)],.12));
const density=[];
for(const n of [2,6,14,24])for(const q of [.12,.33,1]){
 const sites=Array.from({length:n},(_,i)=>item('d'+i,[.06+.034*(i%4),.04+.029*(Math.floor(i/4)%3),.04+.025*Math.floor(i/12)],[0,0,0],i%2));
 const m=measure(shell(sites,q,'joint'));
 const last=m.stages.at(-1);
 density.push({n,q,...m,countDensity:last.density,massDensity:m.c.slots.map((_,i)=>{
  const xyz=v3(m.stages[0].x,i);
  return m.c.slots.reduce((s,_p,j)=>{if(i===j)return s; const dr=norms(sub(xyz,v3(m.stages[0].x,j)));return s+mass(m.c,j)*Math.max(0,1-dr/.22);},1);
 })});
}
writeFileSync(join(dir,'extracted.ts'),body);
console.log(JSON.stringify({source:sha(source),collisionSource:sha(collisionRaw),kickSource:sha(kick),fixtureSource:sha(body),platform:process.platform,node:process.version,
 pairs,orders,rotation,unilateral,gravityReference,cadence,density,cooling:{uniform,moving,flow,stationary}},null,2));
