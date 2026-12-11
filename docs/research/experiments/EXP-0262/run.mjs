import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join,resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const web=resolve(process.argv[2],'web'), base=fileURLToPath(new URL('.',import.meta.url));
const target=join(web,'src/photometric/sim/merger-sim.ts');
const source=readFileSync(target,'utf8');
const sha=x=>createHash('sha256').update(x).digest('hex');
assert.equal(sha(source),'682b9a8314d2520431de5b79a3c3d77ae507f556773c8dd3c5d690fe6c5d5267');
const esbuild=createRequire(join(web,'package.json'))('esbuild');
const prior=JSON.parse(readFileSync(join(base,'prior-exp0255-report.json'),'utf8'));
const priorGrid=JSON.parse(readFileSync(join(base,'prior-exp0256-report.json'),'utf8'));
const append=(s,a,b)=>{assert.equal(s.split(a).length,2,a);return s.replace(a,a+b);};
const snippet=name=>readFileSync(join(base,name+'.txt'),'utf8');
const independent=readFileSync(join(base,'independent.txt'),'utf8');
async function compile(name,blocks,audit){
 const entry=join(base,'entry.ts'),outfile=join(base,name+'.mjs');
 writeFileSync(entry,"export * from '"+target+"'; export {findScenario} from '"+join(web,'src/photometric/presets.ts')+"';");
 let s='import {createHash} from "node:crypto";\nlet W:any; export function reset(){W={checked:0,empty:0,full:0,one:0,multi:0,scan:0,ms:0,steps:[],brute:0};} export function report(){return W;} reset();\n'+source;
 s=append(s,'    cellHead.fill(-1);','\n    const setupStart=performance.now();');
 if(blocks){
  s=append(s,'  const nextGas = new Int32Array(Math.max(nGasTotal, 1));',snippet('allocation'));
  s=append(s,'    cellHead.fill(-1);','\n    let usedCells=0;');
  s=append(s,'        nextGas[g] = cellHead[cid]!;',snippet('build'));
  s=append(s,'      let localNeighbors = 0.0;',snippet('envelope'));
  const start=s.indexOf('            let h = cellHead[cid]!;');
  const end=s.indexOf('              if (h > g) {',start);
  assert.ok(start>=0&&end>start);
  const query=snippet('query').replace(/AUDIT_([A-Z]+)/g,(_,k)=>audit?'W.'+k.toLowerCase()+'++;':'');
  s=s.slice(0,start)+query+(audit?'W.checked++;\n':'')+s.slice(end);
  assert.equal(s.split('h = nextGas[h]!;').length,3);
  s=s.replaceAll('h = nextGas[h]!;','h = subsequent;');
 }else{
  s=s.replace('while (h >= 0 && guard < 18) {','while (h > g) {');
  if(audit)s=append(s,'while (h > g) {',' W.checked++;');
 }
 s=append(s,'    let stepShockEnergy = 0.0;','\n    const tick=setupStart;'+(audit?'const ordered:number[]=[];':''));
 if(audit) s=append(s,'const wKern = 1.0 - rDist / hColl;',' ordered.push(g*nGasTotal+h);');
 const marker='    const meanShock = stepShockEnergy';
 assert.equal(s.split(marker).length,2);
 s=s.replace(marker,'    W.ms+=performance.now()-tick;\n'+(audit?independent:'')+marker);
 await esbuild.build({entryPoints:[entry],outfile,bundle:true,platform:'node',format:'esm',plugins:[{
  name:'private-witness',setup(b){b.onLoad({filter:/\/merger-sim\.ts$/},m=>{
   assert.equal(m.path,target);return {contents:s,loader:'ts',resolveDir:join(web,'src/photometric/sim')};
  });}
 }]});
 return pathToFileURL(outfile).href;
}
function run(m,preset,seed,mTime){
 m.reset();
 const p=m.findScenario(preset).params;
 const now=performance.now();
 const state=m.evaluateDynamicalMerger({...p,seed,mTime});
 return {wall:performance.now()-now,hash:sha(JSON.stringify(state)),...m.report()};
}
const a=await compile('complete-audit',false,true),b=await compile('grid-audit',true,true);
const mods=await Promise.all([a,b,a+'?fresh',b+'?fresh'].map(x=>import(x)));
const result=[];
for(const f of prior.complete)for(const ref of f.data){
 const [r,s,...again]=mods.map(m=>run(m,f.preset,f.seed,ref.mTime));
 assert.equal(r.hash,ref.stateHash);
 const pinned=priorGrid.result.find(x=>x.fixture===f.name&&x.mTime===ref.mTime);
 assert.deepEqual(r.steps,pinned.steps);
 for(const z of [s,...again]){assert.equal(z.hash,r.hash);assert.deepEqual(z.steps,r.steps);assert.equal(z.brute,r.brute);}
 assert.equal(r.brute>0,ref.mTime===1);
 result.push({fixture:f.name,mTime:ref.mTime,state:r.hash,steps:r.steps,independent:r.brute,walkFull:r.checked,walkBlocks:s.checked,
   empty:s.empty,full:s.full,one:s.one,multi:s.multi,scan:s.scan});
}
writeFileSync(join(base,'correctness.json'),JSON.stringify(result,null,2));
const l=await import(await compile('complete-timing',false,false)),r=await import(await compile('grid-timing',true,false));
for(const m of [l,r])for(const f of prior.complete)run(m,f.preset,f.seed,24);
const timing=[];
for(const [i,seed] of [701,719,733,761,787,809].entries()){
 const {preset}=prior.complete[i%4];
 const pair=(i%2?[r,l]:[l,r]).map(m=>run(m,preset,seed,24));
 if(i%2)pair.reverse();
 assert.equal(pair[0].hash,pair[1].hash);
 timing.push({i,seed,preset,complete:pair[0],grid:pair[1]});
}
console.log(JSON.stringify({source:sha(source),platform:process.platform,arch:process.arch,node:process.version,result,timing},null,2));
