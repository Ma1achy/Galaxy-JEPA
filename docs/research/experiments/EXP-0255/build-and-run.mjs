import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFileSync,writeFileSync} from 'node:fs';
import {createRequire} from 'node:module';
import {join,resolve} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
const [repo]=process.argv.slice(2);
const base=fileURLToPath(new URL('.',import.meta.url));
const web=resolve(repo,'web');
const require=createRequire(join(web,'package.json'));
const esbuild=require('esbuild');
const target=join(web,'src/photometric/sim/merger-sim.ts');
const source=readFileSync(target,'utf8');
const sha=x=>createHash('sha256').update(x).digest('hex');
const specs=[
  {name:'antennae-628',preset:'antennae_merger',seed:628},
  {name:'antennae-101',preset:'antennae_merger',seed:101},
  {name:'mice-628',preset:'rosse_merger_mice',seed:628},
  {name:'minor-628',preset:'rosse_merger_minor',seed:628},
];
function exactly(s,a,b){
  assert.equal(s.split(a).length,2,'Expected one occurrence of '+a);
  return s.replace(a,b);
}
function instrumentation(text,mode){
  let s=exactly(text,'function clamp(x: number, lo: number, hi: number): number {',
    'const mergerAuditState = {calls:0, stepPairs:0, missed:0, missedInter:0, missedConverging:0, maxMissedPerStep:0, stepsWithMissed:0, prePeriMissed:0, prePeriSameGalMissed:0, capSites:0, bruteSteps:0, brutePairs:0};\nexport function getMergerCollisionAudit(reset = false) { if (reset) mergerAuditState.maxMissedPerStep = 0; return {...mergerAuditState}; }\nfunction clamp(x: number, lo: number, hi: number): number {');
  s=exactly(s,'    let stepShockEnergy = 0.0;\n    let nuclearGasCount = 0;',
    '    let stepShockEnergy = 0.0;\n    let nuclearGasCount = 0;\n    let stepMissed = 0;\n    let stepVisited=0;\n    mergerAuditState.calls++;');
  s=exactly(s,'                  const wKern = 1.0 - rDist / hColl;',
    '                  const wKern = 1.0 - rDist / hColl;\n                  mergerAuditState.stepPairs++;stepVisited++;');
  s=exactly(s,'              h = nextGas[h]!;\n            }\n          }\n        }\n      }\n\n      gasDens[g] = gasDens[g]! + localNeighbors;',
    '              h = nextGas[h]!;\n            }\n            if (guard >= 18 && h > g) mergerAuditState.capSites++;\n              while (h > g) {\n                const other = (gasStart + h) * 3;\n                const dxM = xs[other]! - xi, dyM = xs[other+1]! - yi, dzM = xs[other+2]! - zi;\n                const r2M = dxM*dxM + dyM*dyM + dzM*dzM;\n                if(r2M < hColl2 && r2M > 1e-8) {\n                  const interM = galArr[gasStart+h] !== galI;\n                  stepMissed++;\n                  if(interM) mergerAuditState.missedInter++;\n                  if(stepK < firstPeriStep) {mergerAuditState.prePeriMissed++;if(!interM) mergerAuditState.prePeriSameGalMissed++;}\n                  const vN=((vs[other]!-vs[oi]!)*dxM+(vs[other+1]!-vs[oi+1]!)*dyM+(vs[other+2]!-vs[oi+2]!)*dzM)/Math.sqrt(r2M);\n                  if((interM || tidalActive) && vN < -(interM ? .045 : .24)) mergerAuditState.missedConverging++;\n                }\n                h=nextGas[h]!;\n            }\n          }\n        }\n      }\n\n      gasDens[g] = gasDens[g]! + localNeighbors;');
  s=exactly(s,'    const meanShock = stepShockEnergy',
    '    if(stepMissed>0)mergerAuditState.stepsWithMissed++;\n    mergerAuditState.missed+=stepMissed;\n    mergerAuditState.maxMissedPerStep=Math.max(mergerAuditState.maxMissedPerStep,stepMissed);\n    if(stepK===GAS_COLL_EVERY || Math.abs(stepK-firstPeriStep)<=1 || stepK>=totalSteps-1) {\n      let expected=0;\n      for(let i=0;i<nGasTotal;i++){\n        const ii=(gasStart+i)*3;\n        const bin=[\n          Math.floor((xs[ii]!-midBx+HASH_GRID_SPAN)*invCell),\n          Math.floor((xs[ii+1]!-midBy+HASH_GRID_SPAN)*invCell),\n          Math.floor((xs[ii+2]!-midBz+HASH_GRID_SPAN)*invCell),\n        ];\n        if(!bin.every(b=>b>=1&&b<HASH_GRID_N-1))continue;\n        for(let j=i+1;j<nGasTotal;j++){\n          const jj=(gasStart+j)*3;\n          const d=(xs[jj]!-xs[ii]!)**2+(xs[jj+1]!-xs[ii+1]!)**2+(xs[jj+2]!-xs[ii+2]!)**2;\n          if(d<hColl2&&d>1e-8)expected++;\n        }\n      }\n      if(expected!==stepVisited+stepMissed)throw Error("Spatial audit not equal to independent brute force");\n      mergerAuditState.bruteSteps++;\n      mergerAuditState.brutePairs+=expected;\n    }\n    const meanShock = stepShockEnergy');
  if(mode==='complete')
    s=exactly(s,'while (h >= 0 && guard < 18)', 'while (h > g)');
  return s;
}
async function run(mode){
  const entry=join(base,`entry-${mode}.ts`);
  const body=`import * as m from '${target}';\nexport {findScenario} from '${join(web,'src/photometric/presets.ts')}';\nexport const evaluate=m.evaluateDynamicalMerger;\nexport const audit=(reset=false)=>(m as any).getMergerCollisionAudit?.(reset);\n`;
  writeFileSync(entry,body);
  const options={entryPoints:[entry],bundle:true,platform:'node',format:'esm',outfile:join(base,`bundle-${mode}.mjs`),logLevel:'silent'};
  if(mode!=='plain')options.plugins=[{name:'private-one-source-witness',setup(build){
    build.onLoad({filter:/\/merger-sim\.ts$/},args=>{
      assert.equal(args.path,target);
      return {loader:'ts',contents:instrumentation(source,mode),resolveDir:join(web,'src/photometric/sim')};
    });
  }}];
  await esbuild.build(options);
  const mod=await import(pathToFileURL(options.outfile));
  const rows=[];
  for(const spec of specs){
    const p=mod.findScenario(spec.preset).params;
    if(!p)throw Error('Missing '+spec.preset);
    const prev=mod.audit(true)||{};
    const start=performance.now();
    const data=[];
    for(const mTime of [1,10,24]){
      const st=mod.evaluate({...p,seed:spec.seed,mTime});
      let gasDens=0,hot=0,totalShock=0,maxDens=0;
      for(const g of st.gasTracers){gasDens+=g.gasDens;totalShock+=g.shock;
        maxDens=Math.max(maxDens,g.gasDens);if(g.shock>.015)hot++;}
      data.push({
        mTime,gasCount:st.gasTracers.length,deltaDensityAverage:gasDens/Math.max(st.gasTracers.length,1)-1,
        hot,meanShock:totalShock/Math.max(st.gasTracers.length,1),maxDens,
        shock:st.shockSfrMultiplier,baryMath:Math.hypot(...st.unframedBarycentre),
        coreStarHash:sha(JSON.stringify([st.core0,st.core1,st.tracers,st.sheets])),
        gasHash:sha(JSON.stringify(st.gasTracers)),stateHash:sha(JSON.stringify(st)),
      });
    }
    const wall_ms=performance.now()-start;
    const current=mod.audit()||{};
    const diff=Object.fromEntries(Object.entries(current).map(([k,x])=>[k,x-(prev[k]||0)]));
    // Current maximum is cumulative across scenes, so never report deltas of maxima.
    diff.maxMissedPerStep=Number(current.maxMissedPerStep??0);
    rows.push({...spec,wall_ms,data,counters:diff});
  }
  return rows;
}
const plain=await run('plain');
const stock=await run('audit');
const complete=await run('complete');
for(const [i,row] of stock.entries()) for(const [j,d] of row.data.entries()){
  assert.equal(plain[i].data[j].stateHash,d.stateHash,'Audit altered stock state');
  assert.equal(d.coreStarHash,complete[i].data[j].coreStarHash,'Gas candidate altered core/stars');
}
assert.ok(complete.every(x=>x.counters.missed===0));
console.log(JSON.stringify({solverSourceHash:sha(source),presetsSourceHash:sha(readFileSync(join(web,'src/photometric/presets.ts'))),
  plain,stock,complete},null,2));
