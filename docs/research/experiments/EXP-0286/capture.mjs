import assert from 'node:assert/strict';
import {readFileSync,writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {resolve,join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const here=fileURLToPath(new URL('.',import.meta.url));
const web=resolve(process.argv[2],'web'),src=join(web,'src/photometric/sim/merger-sim.ts');
const sha=x=>createHash('sha256').update(x).digest('hex');
const original=readFileSync(src,'utf8');
assert.equal(sha(original),'682b9a8314d2520431de5b79a3c3d77ae507f556773c8dd3c5d690fe6c5d5267');
const esbuild=createRequire(join(web,'package.json'))('esbuild');
const entry=join(here,'capture-entry.ts'),out=join(here,'capture-bundle.mjs');
writeFileSync(entry,"export {evaluateDynamicalMerger,takeGas} from '"+src+"'; export {findScenario} from '"+join(web,'src/photometric/presets.ts')+"';");
const marker='      runCollisionalGasAndTailSelfGravity(nextSt, MERGER_DT * GAS_COLL_EVERY);';
assert.equal(original.split(marker).length,2);
const intro='let saved:any=null; export function takeGas(){const copy=saved;saved=null;return copy;}\n';
const extra=[
 '      if(nextSt>=firstPeriStep && nextSt<firstPeriStep+GAS_COLL_EVERY){',
 '        const gas=[];',
 '        for(let gid=0;gid<nGasTotal;gid++){',
 '          const index=gasStart+gid,o=index*3,gal=galArr[index]!;',
 '          gas.push({gid,index,gal,m:gal===0?1:q,x:[xs[o],xs[o+1],xs[o+2]],v:[vs[o],vs[o+1],vs[o+2]],',
 '            density:gasDens[gid],shock:gasShock[gid]});',
 '        }',
 '        saved={step:nextSt,firstPeriStep,totalSteps,dt:MERGER_DT,q,fullGas:nGasTotal,gas};',
 '      }'
].join('\n');
await esbuild.build({entryPoints:[entry],outfile:out,bundle:true,platform:'node',format:'esm',plugins:[{
 name:'logical-capture',setup(b){b.onLoad({filter:/\/merger-sim\.ts$/},a=>{
  assert.equal(a.path,src);
  return {loader:'ts',contents:intro+original.replace(marker,marker+'\n'+extra),resolveDir:join(web,'src/photometric/sim')};
 });}
}]});
const m=await import(pathToFileURL(out));
const baselineEntry=join(here,'untouched-entry.ts'),baselineOut=join(here,'untouched-bundle.mjs');
writeFileSync(baselineEntry,"export {evaluateDynamicalMerger} from '"+src+"';");
await esbuild.build({entryPoints:[baselineEntry],outfile:baselineOut,bundle:true,platform:'node',format:'esm'});
const baseline=await import(pathToFileURL(baselineOut));
const plan=[
 {id:'antennae-medium',preset:'antennae_merger',seed:1066,crowd:false,n:32},
 {id:'antennae-crowded',preset:'antennae_merger',seed:1709,crowd:true,n:48},
 {id:'mice-medium',preset:'rosse_merger_mice',seed:1097,crowd:false,n:32},
];
const d2=(a,b)=>a.reduce((s,x,i)=>s+(x-b[i])**2,0);
const results=[];
for(const f of plan){
 const params={...m.findScenario(f.preset).params,seed:f.seed,mTime:10};
 const published=m.evaluateDynamicalMerger(params),raw=m.takeGas();
 assert.equal(sha(JSON.stringify(published)),sha(JSON.stringify(baseline.evaluateDynamicalMerger(params))));
 assert.equal(raw.step,raw.firstPeriStep+(raw.firstPeriStep%2));
 assert.ok(raw.fullGas>=f.n);
 const centers=raw.gas.map(z=>{
  const nearest=raw.gas.map(o=>({gid:o.gid,d2:d2(o.x,z.x)})).sort((a,b)=>a.d2-b.d2||a.gid-b.gid).slice(0,f.n);
  return {gid:z.gid,nearest,radius:Math.sqrt(nearest.at(-1).d2)};
 }).sort((a,b)=>a.radius-b.radius||a.gid-b.gid);
 const center=centers[f.crowd?0:Math.floor(centers.length/2)];
 const sites=center.nearest.map(o=>raw.gas[o.gid]).sort((a,b)=>a.gid-b.gid);
 const geometry={overlaps:0,axisSeparated:0,total:0,primary:sites.filter(x=>x.gal===0).length,minPairDistance:Infinity,maxPairDistance:0,fastestRelative:0};
 for(let i=0;i<sites.length;i++)for(let j=i+1;j<sites.length;j++){
  const r=Math.sqrt(d2(sites[i].x,sites[j].x));
  geometry.total++;
  geometry.overlaps+=Number(r<.22&&r>.0001);
  geometry.axisSeparated+=Number(sites[i].x.some((e,k)=>Math.abs(e-sites[j].x[k])>.22+1e-12));
  geometry.minPairDistance=Math.min(geometry.minPairDistance,r);
  geometry.maxPairDistance=Math.max(geometry.maxPairDistance,r);
  geometry.fastestRelative=Math.max(geometry.fastestRelative,Math.sqrt(d2(sites[i].v,sites[j].v)));
 }
 results.push({...f,params,raw,rawHash:sha(JSON.stringify(raw)),publishedHash:sha(JSON.stringify(published)),
  selection:{center:center.gid,radius:center.radius,sites,geometry}});
}
console.log(JSON.stringify({source:sha(original),presetsSource:sha(readFileSync(join(web,'src/photometric/presets.ts'))),platform:process.platform,node:process.version,results},null,2));
