import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';

const [source,dependency,ref]=process.argv.slice(2);
const web=resolve(source);
const require=createRequire(resolve(dependency,'package.json'));
const build=await require('esbuild').build({stdin:{resolveDir:web,contents:`
  export {findScenario} from './src/photometric/presets.ts';
  export {generateProceduralSplats} from './src/photometric/procedural.ts';
  export {FourArySplatHierarchy} from './src/photometric/lod-cache.ts';
  export {defaultCamera,resolveCameraGeometry} from './src/rosse-core/camera.ts';
`},bundle:true,platform:'node',format:'esm',write:false});
const api=await import('data:text/javascript;base64,'+Buffer.from(build.outputFiles[0].contents).toString('base64'));
const defaults=JSON.parse(readFileSync(resolve(web,'src/photometric/procedural_defaults.json'))).hierarchy;
const expected=JSON.parse(readFileSync(ref));
const makeHierarchy=()=>new api.FourArySplatHierarchy({
  maxLevel:defaults.max_level,childPoolCapacity:defaults.child_pool_capacity,
  hashCapacity:defaults.hash_table_capacity,maxSpawnsPerFrame:defaults.max_spawns_per_frame,
  rSplitPx:defaults.r_split_px,rFadePx:defaults.r_fade_px,etaSpread:defaults.eta_spread,
});
function half(word){
  const s=(word&32768) ? -1 : 1;
  const e=(word>>>10)&31, m=word&1023;
  return e===31 ? (m>0 ? NaN : s*Infinity) : e ? s*2**(e-15)*(1+m/1024) : s*m*2**-24;
}
const audited=[];
for(const record of expected){
  const preset=api.findScenario(record.preset);
  const scene=api.generateProceduralSplats({...preset.params,seed:record.seed});
  const {splats,residuals,count}=scene;
  const words=new Uint32Array(splats.buffer,splats.byteOffset,splats.length);
  const fullHash=createHash('sha256').update(Buffer.from(splats.buffer,splats.byteOffset,splats.byteLength)).digest('hex');
  assert.equal(fullHash,record.packedSha256);
  let below=0,sentinel=0;
  let eligible=0,belowExt=0,belowExtFlags=0,belowEmitFlags=0,belowEligible=0,nonzeroResidualWords=0,min=Infinity,max=-Infinity;
  const categories=new Map();
  for(const val of residuals)nonzeroResidualWords+=Number(val!==0);
  for(let i=0;i<count;i++){
    const at=16*i;
    const flags=(words[at+3]>>>14)&0x3ffff;
    const type=(flags>>>6)&7;
    const comp=(words[at+3]>>>8)&15;
    const noFg=(flags&2)===0;
    const can=noFg&&type!==4&&(count<1000||(type===0&&comp===6));
    const opacity=Boolean(flags&4)&&half(words[at+14]&65535)>0;
    const amp=splats[at+12]+residuals[at+3];
    eligible+=Number(can);
    sentinel+=Number(splats[at+12]===-22);
    if(amp<-16){
      below++;belowExt+=Number(opacity);belowExtFlags+=Number(Boolean(flags&4));belowEmitFlags+=Number(Boolean(flags&1));belowEligible+=Number(can);
      min=Math.min(min,amp);max=Math.max(max,amp);
      const k=[comp,type,noFg?0:1].join('/');
      categories.set(k,(categories.get(k)??0)+1);
    }
  }
  assert.equal(eligible,record.counts.geometricClassEligible);
  assert.equal(sentinel,record.counts.sentinel);
  assert.equal(below,record.counts.belowBandLogAmp);
  assert.equal(belowEligible,record.counts.eligibleBelowBandLogAmp);
  assert.equal(belowExt,record.counts.belowBandWithOpacity);
  assert.equal(nonzeroResidualWords,0);
  const poses=[];
  for(const zoom of [1,8,48]){
    const t=makeHierarchy();
    t.setBaseScene(splats,count,record.seed,defaults.brick_size);
    const geometry=api.resolveCameraGeometry({
      ...api.defaultCamera(960,540),...preset.camera,zoom,panGal:[0,0,0],
    },'native',scene.structureCtx.anchors);
    const {tasks}=t.update(geometry,new Float32Array(count+t.childPoolCapacity),false);
    const rootTaskCount=tasks.filter(task=>task.parentGlobalIndex<count).length;
    assert.equal(tasks.length,0);assert.equal(rootTaskCount,0);
    poses.push({zoom,totalTasks:tasks.length,rootTasks:rootTaskCount});
  }
  audited.push({preset:record.preset,seed:record.seed,count,eligible,below,sentinel,belowEligible,belowExt,belowExtFlags,belowEmitFlags,
    nonzeroResidualWords,minBelow:below?min:null,maxBelow:below?max:null,breakdown:Object.fromEntries(categories),poses});
}
const control=makeHierarchy();
const buf=new Float32Array(1000*16);
const u=new Uint32Array(buf.buffer);
for(let i=0;i<1000;i++){
  buf[i*16+4]=buf[i*16+5]=buf[i*16+6]=0.2;
  buf[i*16+11]=1;
  buf[i*16+12]=-22;
  u[i*16+3]=((i===0?6:4)<<8)>>>0;
}
control.setBaseScene(buf,1000,7,defaults.brick_size);
const pose={...api.defaultCamera(960,540),zoom:48,panGal:[0,0,0]};
const positive=control.update(pose,new Float32Array(1000+control.childPoolCapacity),false).tasks;
const positiveRoots=positive.filter(x=>x.parentGlobalIndex<1000).map(x=>x.parentGlobalIndex);
assert.deepEqual(positiveRoots,[0]);
console.log(JSON.stringify({defaults,audited,positive_control:{count:1000,eligibleFaintIndex:0,rootTaskIndices:positiveRoots}},null,2));
