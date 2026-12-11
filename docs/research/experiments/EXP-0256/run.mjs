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
const prior=JSON.parse(readFileSync(process.argv[3],'utf8'));
const append=(s,a,b)=>{assert.equal(s.split(a).length,2,a);return s.replace(a,a+b);};
const build=readFileSync(join(base,'block-build.txt'),'utf8');
const skip=readFileSync(join(base,'block-skip.txt'),'utf8');
const independent=readFileSync(join(base,'independent.txt'),'utf8');
async function compile(name,blocks,audit){
 const entry=join(base,'entry.ts'),outfile=join(base,name+'.mjs');
 writeFileSync(entry,"export * from '"+target+"'; export {findScenario} from '"+join(web,'src/photometric/presets.ts')+"';");
 let s='import {createHash} from "node:crypto";\nlet W:any; export function reset(){W={checked:0,jumped:0,eligible:0,occupied:0,ms:0,steps:[],brute:0};} export function report(){return W;} reset();\n'+source;
 s=append(s,'    cellHead.fill(-1);','\n    const setupStart=performance.now();');
 if(blocks){
  s=append(s,'  const nextGas = new Int32Array(Math.max(nGasTotal, 1));',
   '\n  const blockLength=new Uint8Array(nGasTotal), blockJump=new Int32Array(nGasTotal), box=new Float64Array(nGasTotal*6), occupied=new Int32Array(nGasTotal);\n  const lo=new Float64Array(3), hi=new Float64Array(3);');
  s=append(s,'    cellHead.fill(-1);','\n    let nOccupied=0;');
  s=append(s,'        nextGas[g] = cellHead[cid]!;','\n        if(nextGas[g]!<0) occupied[nOccupied++]=cid;');
  s=append(s,'    let stepShockEnergy = 0.0;',audit?build:build.replace(/W\.(?:occupied|eligible)\+\+;/g,''));
 }
 s=append(s,'    let stepShockEnergy = 0.0;','\n    const tick=setupStart;'+(audit?'const ordered:number[]=[];':''));
 s=s.replace('while (h >= 0 && guard < 18) {','while (h > g) {');
 s=append(s,'while (h > g) {',(blocks?(audit?skip:skip.replace('W.jumped += blockLength[h]!;','')):'')+(audit?' W.checked++;':''));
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
const a=await compile('complete-audit',false,true),b=await compile('blocks-audit',true,true);
const mods=await Promise.all([a,b,a+'?fresh',b+'?fresh'].map(x=>import(x)));
const result=[];
for(const f of prior.complete)for(const ref of f.data){
 const [r,s,...again]=mods.map(m=>run(m,f.preset,f.seed,ref.mTime));
 assert.equal(r.hash,ref.stateHash);
 for(const z of [s,...again]){assert.equal(z.hash,r.hash);assert.deepEqual(z.steps,r.steps);assert.equal(z.brute,r.brute);}
 assert.equal(r.brute>0,ref.mTime===1);
 result.push({fixture:f.name,mTime:ref.mTime,state:r.hash,steps:r.steps,independent:r.brute,walkFull:r.checked,walkBlocks:s.checked,
   jumpedRecords:s.jumped,eligibleCells:s.eligible,occupiedCells:s.occupied});
}
writeFileSync(join(base,'correctness.json'),JSON.stringify(result,null,2));
const l=await import(await compile('complete-timing',false,false)),r=await import(await compile('blocks-timing',true,false));
for(const m of [l,r])for(const f of prior.complete)run(m,f.preset,f.seed,24);
const timing=[];
for(const [i,seed] of [701,719,733,761,787,809].entries()){
 const {preset}=prior.complete[i%4];
 const pair=(i%2?[r,l]:[l,r]).map(m=>run(m,preset,seed,24));
 if(i%2)pair.reverse();
 assert.equal(pair[0].hash,pair[1].hash);
 timing.push({i,seed,preset,complete:pair[0],block:pair[1]});
}
console.log(JSON.stringify({source:sha(source),platform:process.platform,arch:process.arch,node:process.version,result,timing},null,2));
