import assert from 'node:assert/strict';
import fs from 'node:fs';

const stateFile=process.argv[2];
const data=JSON.parse(fs.readFileSync(stateFile,'utf8'));
const rt=[[.36,-.8,.48],[.48,.60,.64],[-.80,0.,.60]];
const turn=([x,y,z])=>[0,1,2].map(j=>x*rt[0][j]+y*rt[1][j]+z*rt[2][j]);
const triples=x=>Array.from({length:x.length/3},(_,i)=>x.slice(i*3,i*3+3));

function legacyForce(x, m, core, rd, g) {
  const q=28, span=9, inv=q/(2*span);
  const centre=core[0].map((x,i)=>.5*(x+core[1][i]));
  const mass=new Float32Array(q**3), xMom=new Float32Array(q**3);
  const yMom=new Float32Array(q**3), zMom=new Float32Array(q**3);
  const cid=(x,y,z)=>(z*q+y)*q+x;
  const indices=x.map(p=>p.map((c,j)=>Math.floor((c-centre[j]+span)*inv)));
  for(const [i,[ix,iy,iz]] of indices.entries()){
    if(ix<0||ix>=q||iy<0||iy>=q||iz<0||iz>=q)continue;
    const c=cid(ix,iy,iz),w=m[i];
    mass[c]=mass[c]+w;
    xMom[c]=xMom[c]+w*x[i][0];
    yMom[c]=yMom[c]+w*x[i][1];
    zMom[c]=zMom[c]+w*x[i][2];
  }
  let outer=0,outside=0;
  const accel=[];
  for(const [i,[ix,iy,iz]] of indices.entries()){
    const [px,py,pz]=x[i], [cx,cy,cz]=core[g[i]];
    let ax=0,ay=0,az=0;
    if(Math.hypot(px-cx,py-cy,pz-cz)>1.35*rd[g[i]]){
      outer++;
      if(ix<1||ix>=q-1||iy<1||iy>=q-1||iz<1||iz>=q-1){
        outside++;
      }else{
        for(let dz=-1;dz<=1;dz++){
          for(let dy=-1;dy<=1;dy++){
            for(let dx=-1;dx<=1;dx++){
              const c=cid(ix+dx,iy+dy,iz+dz), mc=mass[c];
              if(mc>2.5*m[i]){
                const ux=xMom[c]/mc-px,uy=yMom[c]/mc-py,uz=zMom[c]/mc-pz;
                const r2=ux*ux+uy*uy+uz*uz+.025;
                const scale=.0042*mc/(r2*Math.sqrt(r2));
                ax+=ux*scale;ay+=uy*scale;az+=uz*scale;
              }
            }
          }
        }
      }
    }
    accel.push([ax,ay,az]);
  }
  return {accel,outer,outside};
}
function stats(x,m,a){
  const total=m.reduce((a,b)=>a+b,0);
  const c=[0,1,2].map(j=>x.reduce((s,p,i)=>s+p[j]*m[i],0)/total);
  const f=a.map((p,i)=>p.map(d=>d*m[i]));
  const t=f.map(([fx,fy,fz],i)=>{
    const [dx,dy,dz]=x[i].map((q,j)=>q-c[j]);
    return [dy*fz-dz*fy,dz*fx-dx*fz,dx*fy-dy*fx];
  });
  const net=v=>Math.hypot(...[0,1,2].map(j=>v.reduce((s,p)=>s+p[j],0)));
  const frac=v=>{const den=v.reduce((s,p)=>s+Math.hypot(...p),0);return den?net(v)/den:0;};
  return {force_sum_fraction:frac(f),torque_sum_fraction:frac(t),net_com_accel:net(f)/total,
    accelerated_tracers:a.filter(p=>p.some(q=>q!==0)).length};
}
const output=[];
const measures=[];
for(const s of data){
  const x=triples(s.positions),h=triples(s.cores),m=s.galaxyIDs.map(id=>id===0?1:s.q);
  assert(x.flat().every(n=>n===Math.fround(n)));
  assert(h.flat().every(n=>n===Math.fround(n)));
  const rounds={};
  for(const [tag,y,c] of [['legacy',x,h],['rotated_legacy',x.map(turn),h.map(turn)],
    ['rotated_requantized',x.map(turn).map(v=>v.map(Math.fround)),h.map(turn).map(v=>v.map(Math.fround))]]){
    const {accel,outer,outside}=legacyForce(y,m,c,s.rds,s.galaxyIDs);
    rounds[tag]={accel,outer,outside};
    measures.push({scene:s.name,phase:s.mTime,tag,outer,outside,...stats(y,m,accel)});
  }
  output.push(rounds);
}
fs.writeFileSync('accelerations-review.json',JSON.stringify(output)+'\n');
console.log(JSON.stringify(measures,null,2));
