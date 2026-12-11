import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
import os from 'node:os';
const [base,path]=process.argv.slice(2);
const data=JSON.parse(readFileSync(join(base,'owners.json')));
const half=(bits)=>{
  const sign=(bits&0x8000)?-1:1;
  const power=(bits>>>10)&31;
  const value=bits&1023;
  return sign*(power?2**(power-15)*(1+value/1024):value*2**(-24));
};
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const norm=(a,b,c)=>Math.sqrt(a*a+b*b+c*c);
const raw=name=>{
  const b=readFileSync(join(path,name+'-1.bin'));
  const hash=createHash('sha256').update(b).digest('hex');
  if(hash!==data.provenance[name])throw Error('Bad '+name);
  return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);
};
const sraw=raw('splats'), rraw=raw('residuals'), w=new Float32Array(raw('weights'));
const s=new Float32Array(sraw), su32=new Uint32Array(sraw), su16=new Uint16Array(sraw);
const r=new Float32Array(rraw), ru16=new Uint16Array(rraw);
const obs=new Float32Array(raw('obs')),vol=new Float32Array(raw('volume'));
const fineScale=[vol[19],vol[19],vol[21]];
const sig=.58*2/(96*vol[15]);
const c1=Array.from(vol.subarray(16,19));
const exactSigs=data.owners.map(x=>x.slot);
const cpuslots=[...Array.from({length:data.macro},(_,i)=>i),
  ...Array.from({length:data.slots-data.macro-data.pool-data.base_star},(_,i)=>i+data.macro+data.pool+data.base_star),
];
function activeDust(full){
  const found=[];
  const n=full?data.slots:cpuslots.length;
  for(let i=0;i<n;i++){
    const slot=full?i:cpuslots[i];
    if(w[slot]<=1e-4)continue;
    const j=slot*16;
    if((su32[j+3]&(4<<14))===0)continue;
    const tau=w[slot]*Math.max(0,half(su16[2*j+28])+half(ru16[2*j+26]));
    if(tau<=1e-4)continue;
    found.push(slot);
  }
  return found;
}
function admit(slots){
  const found=[];
  for(const slot of slots){
    const j=slot*16;
    const p=[0,1,2].map(i=>Math.fround(s[j+i]+r[j+i])-c1[i]);
    if(Math.max(...p.map((x,i)=>Math.abs(x*fineScale[i])))>.76)continue;
    const sz=[4,5,6].map(i=>Math.max(obs[30],Math.fround(s[j+i]*Math.fround(Math.exp(Math.max(-4,Math.min(4,r[j+i])))))));
    if(Math.max(...sz)>sig)continue;
    const qv=[8,9,10,11].map(i=>s[j+i]+r[j+i]);
    const length=Math.hypot(...qv);
    const [x,y,z,q]=qv.map(v=>v/length);
    const matrix=[[1-2*(y*y+z*z),2*(x*y-q*z),2*(x*z+q*y)],
                  [2*(x*y+q*z),1-2*(x*x+z*z),2*(y*z-q*x)],
                  [2*(x*z-q*y),2*(y*z+q*x),1-2*(x*x+y*y)]];
    const rad=matrix.map(row=>6*norm(row[0]*sz[0],row[1]*sz[1],row[2]*sz[2]));
    if(Math.max(...p.map((value,i)=>(Math.abs(value)+rad[i])*fineScale[i]))<=.76)
      found.push(slot);
  }
  return found;
}
const dust=activeDust(true), mldust=activeDust(false);
const check=x=>JSON.stringify(x)===JSON.stringify(exactSigs);
if(!check(admit(dust))||!check(admit(mldust))||!check(admit(exactSigs)))
  throw Error('CPU reconstructed owner classification differs from archived 41');
const [cx,cy,back]=data.camera_rows;
const fw=back.map(x=>-x);
const origin=data.eye;
function makeOwners(owners){
  return owners.map(o=>({slot:o.slot,position:o.centre.map((v,i)=>v-origin[i]),
    rows:o.matrix.map(row=>row.map((v,j)=>v*o.axes[j]))}));
}
function planes(scale,tile){
  const width=data.viewport[0]*scale,height=data.viewport[1]*scale;
  const columns=Math.ceil(width/tile), rows=Math.ceil(height/tile);
  const out=new Float64Array(columns*rows*15);
  for(let iy=0;iy<rows;iy++)for(let ix=0;ix<columns;ix++){
    const x0=(ix*tile-data.centres[0]*scale)/(data.focal*scale);
    const x1=(Math.min(width,(ix+1)*tile)-data.centres[0]*scale)/(data.focal*scale);
    const y0=(iy*tile-data.centres[1]*scale)/(data.focal*scale);
    const y1=(Math.min(height,(iy+1)*tile)-data.centres[1]*scale)/(data.focal*scale);
    const k=(iy*columns+ix)*15;
    for(let d=0;d<3;d++){
      out[k+d]=cx[d]-fw[d]*x0;out[k+3+d]=-cx[d]+fw[d]*x1;
      out[k+6+d]=cy[d]-fw[d]*y0;out[k+9+d]=-cy[d]+fw[d]*y1;
      out[k+12+d]=fw[d];
    }
  }
  return {columns,rows,out,width,height,tile,scale};
}
function makeBuilder(set,grid){
  const columns=grid.columns,rows=grid.rows,n=columns*rows;
  const offsets=new Uint32Array(n+1);
  const ids=new Uint32Array(n*set.length);
  const perBuild={offsets,ids,count:0};
  function build(){
    let cursor=0;
    for(let tile=0;tile<n;tile++){
      offsets[tile]=cursor;
      const p=tile*15;
      owner:for(let i=0;i<set.length;i++){
        const {position,rows:m}=set[i];
        for(let k=p;k<p+15;k+=3){
          const xa=grid.out[k],ya=grid.out[k+1],za=grid.out[k+2];
          const x=xa*m[0][0]+ya*m[1][0]+za*m[2][0];
          const y=xa*m[0][1]+ya*m[1][1]+za*m[2][1];
          const z=xa*m[0][2]+ya*m[1][2]+za*m[2][2];
          if(xa*position[0]+ya*position[1]+za*position[2]+6*norm(x,y,z)<-1e-9)
            continue owner;
        }
        ids[cursor++]=i;
      }
    }
    offsets[n]=cursor;
    perBuild.count=cursor;
    return perBuild;
  }
  return build;
}
function ownerProjectBuilder(set,grid){
  const {columns,rows,width,height,tile,scale}=grid;
  const nTiles=columns*rows,nOwners=set.length;
  const chunks=Math.ceil(nOwners/32);
  const bitmap=new Uint32Array(nTiles*chunks);
  const offsets=new Uint32Array(nTiles+1);
  const ids=new Uint32Array(nTiles*nOwners);
  const covarianceBounds=set.map(({rows:m})=>m.map(row=>6*norm(...row)+1e-12));
  const select={offsets,ids,count:0,pairTests:0,frontPlaneFallbacks:0,workBytes:bitmap.byteLength};
  function build(){
    bitmap.fill(0);
    let tested=0, fallback=0;
    for(let i=0;i<nOwners;i++){
      const {position,rows:m}=set[i];
      const ra=covarianceBounds[i];
      const depth=dot(position,fw);
      const slack=dot(fw.map(Math.abs),ra);
      let x0=0,x1=columns-1,y0=0,y1=rows-1;
      if(depth+slack<0)continue;
      if(depth-slack>1e-10){
        let ax=Infinity,ay=Infinity,bx=-Infinity,by=-Infinity;
        for(let j=0;j<8;j++){
          const p=[0,1,2].map(k=>position[k]+((j&(1<<k))?ra[k]:-ra[k]));
          const den=dot(p,fw);
          const pX=(data.centres[0]+data.focal*dot(p,cx)/den)*scale;
          const pY=(data.centres[1]+data.focal*dot(p,cy)/den)*scale;
          ax=Math.min(ax,pX);bx=Math.max(bx,pX);
          ay=Math.min(ay,pY);by=Math.max(by,pY);
        }
        // The reference deliberately uses a conservative plane test, which
        // can keep a false candidate outside the exact rectangle. Use the
        // side-plane/AABB envelope only with conservative right-angle AABB
        // handling. The evidence test below compares actual exact ray hits.
        // Clamp after adding a one-pixel numerical pad.
        if(bx+1<0||by+1<0||ax-1>width||ay-1>height)continue;
        x0=Math.max(0,Math.floor((ax-1)/tile));x1=Math.min(columns-1,Math.floor((bx+1)/tile));
        y0=Math.max(0,Math.floor((ay-1)/tile));y1=Math.min(rows-1,Math.floor((by+1)/tile));
      } else {
        fallback++;
      }
      for(let iy=y0;iy<=y1;iy++)for(let ix=x0;ix<=x1;ix++){
        const tileIndex=iy*columns+ix;
        const p=tileIndex*15;
        tested++;
        let keep=true;
        for(let k=p;k<p+15;k+=3){
          const xa=grid.out[k],ya=grid.out[k+1],za=grid.out[k+2];
          const x=xa*m[0][0]+ya*m[1][0]+za*m[2][0];
          const y=xa*m[0][1]+ya*m[1][1]+za*m[2][1];
          const z=xa*m[0][2]+ya*m[1][2]+za*m[2][2];
          if(xa*position[0]+ya*position[1]+za*position[2]+6*norm(x,y,z)<-1e-9){
            keep=false;
            break;
          }
        }
        if(keep)bitmap[tileIndex*chunks+(i>>>5)]|=1<<(i&31);
      }
    }
    let cursor=0;
    for(let tileIndex=0;tileIndex<nTiles;tileIndex++){
      offsets[tileIndex]=cursor;
      for(let chunk=0;chunk<chunks;chunk++){
        let word=bitmap[tileIndex*chunks+chunk];
        while(word!==0){
          const bit=word&(-word);
          ids[cursor++]=32*chunk+31-Math.clz32(bit);
          word=(word^bit)>>>0;
        }
      }
    }
    offsets[nTiles]=cursor;
    select.count=cursor;select.pairTests=tested;select.frontPlaneFallbacks=fallback;
    return select;
  }
  return build;
}
function replicate(bytes,params){
  const arr=new Uint8Array(bytes);
  return ()=>{
    arr.set(params,0);
    return arr[arr.length-1];
  };
}
let guard=0;
function measure(fn, reps, batch){
  for(let i=0;i<30;i++)guard+=(fn()??0);
  const values=[];
  for(let k=0;k<reps;k++){
    const t=process.hrtime.bigint();
    for(let i=0;i<batch;i++)guard+=(fn()??0);
    const e=process.hrtime.bigint();
    values.push(Number(e-t)/batch/1000);
  }
  values.sort((a,b)=>a-b);
  return {median_us:values[Math.floor(values.length*.5)],p95_us:values[Math.floor(values.length*.95)],
    minimum_us:values[0],repeats:reps,batch,raw_us:values};
}
const v={
  hardware:{cpu:os.cpus()[0]?.model,platform:os.platform(),release:os.release(),node:process.version},
  counts:{slots:data.slots,weighted_dust:dust.length,macro_append_slots:cpuslots.length,
    macro_append_dust:mldust.length,geometric_owners:data.owners.length},
  classification:{
    full_scan:measure(()=>admit(activeDust(true)).length,24,15),
    macro_append_scan:measure(()=>admit(activeDust(false)).length,24,15),
    preindexed_4657_candidates:measure(()=>admit(dust).length,24,15),
    cached_41_recheck_only:measure(()=>admit(exactSigs).length,24,25),
  },
  grids:[],
};
for(const [label,owners] of Object.entries({actual41:data.owners,stress185:data.stress_full_fine_centres})){
  if(label==='stress185'&&owners.length!==185)throw Error('Unexpected stress input');
  const oriented=makeOwners(owners);
  for(const resolutionScale of (label==='actual41'?[1,2,4]:[1,4]))for(const tile of [16,32]){
    const grid=planes(resolutionScale,tile), build=makeBuilder(oriented,grid);
    const out=build(), count=out.count;
    const sparseBuild=ownerProjectBuilder(oriented,grid);
    const sOut=sparseBuild();
    const sparsePayload=Buffer.concat([
      Buffer.from(sOut.offsets.buffer),
      Buffer.from(sOut.ids.buffer,0,sOut.count*4),
    ]);
    if(label==='actual41'&&resolutionScale===1)
      writeFileSync(join(base,'sparse-csr-'+tile+'.bin'),sparsePayload);
    const separateSlotBytes=4*owners.length;
    const perOwnerBytes=112*owners.length;
    const slotBitmapBytes=Math.ceil(data.slots/32)*4;
    const csrBytes=out.offsets.byteLength+count*4;
    const usedBytes=csrBytes+perOwnerBytes+separateSlotBytes+slotBitmapBytes;
    const payload=new Uint8Array(usedBytes);
    payload.set(new Uint8Array(out.offsets.buffer),0);
    payload.set(new Uint8Array(out.ids.buffer,0,count*4),out.offsets.byteLength);
    const rounds=24;
    const batch=resolutionScale>=4?2:8;
    v.grids.push({label,resolutionScale,tile,grid:[grid.columns,grid.rows],
      ids:count,csrBytes,perOwnerBytes,separateSlotBytes,slotBitmapBytes,usedBytes,
      csrHash:createHash('sha256').update(payload.subarray(0,csrBytes)).digest('hex'),
      planeSetup:measure(()=>planes(resolutionScale,tile).out.length,rounds,batch),
      csrBuild:measure(()=>build().count,rounds,batch),
      projectedCsrBuild:measure(()=>sparseBuild().count,rounds,batch),
      projectedList:{ids:sOut.count,csrBytes:sparsePayload.length,temporaryBitmapBytes:sOut.workBytes,
        allPairs:grid.columns*grid.rows*owners.length,testedPairs:sOut.pairTests,
        frontPlaneFallbacks:sOut.frontPlaneFallbacks,sha:createHash('sha256').update(sparsePayload).digest('hex')},
      cpuMemoryCopyOnly:measure(replicate(usedBytes,payload),rounds,40)});
  }
}
if(!Number.isFinite(guard)||guard===0)throw Error('Invalid timing harness');
console.log(JSON.stringify(v,null,2));
