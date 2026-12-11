import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
const {chromium}=createRequire(resolve(here,'web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const settings={
  preset:'Grand design',
  survey:'hst_true_halpha',
  observation:{enableDeepField:true,deepFieldDensity:.35,enableMilkyWayStars:true,cirrusStrength:.14,
    volumetricScattering:1,godRayStrength:.85,dustAlbedo:.65,hgAnisotropyG:.65},
  camera:{width:1440,height:900,inclDeg:34,azDeg:20,zoom:1.2,panGal:[0,0,0]},
  frames:24,warmup:3,performanceGateMs:16.67,
};
const out={commit:readFileSync(resolve(here,'source-head.txt'),'utf8').trim(), settings,runs:[]};
try {
  for(const replica of [1,2]) {
    const page=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1});
    const errors=[];
    page.on('pageerror',err=>errors.push(err.message));
    page.on('console',msg=>{
      if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico')) errors.push(msg.text());
    });
    await page.addInitScript(()=>{
      const native=window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame=cb=>{
        function gated(now) {
          if(window.__auditPauseRaf) native(gated);
          else cb(now);
        }
        return native(gated);
      };
    });
    await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device);
    await page.locator('#stat-backend').waitFor();
    const result=await page.evaluate(async settings=>{
      const r=window.__galaxyRenderer;
      const v=window.__galaxyViewer;
      v.setPreset(settings.preset);
      v.setSurveyPreset(settings.survey);
      v.setObs(settings.observation);
      v.setCamera(settings.camera);
      const raw=v.getState();
      const pinned=JSON.parse(JSON.stringify({params:raw.params,obs:raw.obs,camera:raw.camera}));
      const direction=f=>({azDeg:20+f*.65,inclDeg:34+Math.sin(f*.2)*3});
      const warm=Array.from({length:settings.warmup},(_,i)=>({...pinned.camera,...direction(i)}));
      const cams=Array.from({length:settings.frames},(_,i)=>({...pinned.camera,...direction(i+settings.warmup)}));

      let manualCalls=0, ambientCalls=0;
      const original=r.render.bind(r);
      r.render=(...args)=>{ambientCalls++;return original(...args);};
      async function direct(hold) {
        window.__auditPauseRaf=hold;
        // Match the production test's manual camera mutation and final queue fence.
        for(const cam of warm) {
          const state=v.getState();
          Object.assign(state.camera,cam);
          const tel=original(state.params,state.camera,state.obs,false,false,false,100);
          if(tel.backend!=='webgpu')throw Error('Direct path is not WebGPU');
        }
        await r.device.queue.onSubmittedWorkDone();
        const beforeAmbient=ambientCalls;
        const start=performance.now();
        const rows=[];
        for(const cam of cams) {
          const state=v.getState();
          Object.assign(state.camera,cam);
          const begin=performance.now();
          const tel=original(state.params,state.camera,state.obs,false,false,false,100);
          rows.push({callWallMs:performance.now()-begin,reportedFrameMs:tel.frameMs,cpu:tel.cpuStages,
            activeSplatCount:tel.activeSplatCount,spawns:tel.hierarchy.spawnsThisFrame,
            dynamic:tel.starfield.dynamicPrimCount,modelRebuilds:tel.modelRebuilds});
          manualCalls++;
        }
        const submitEnd=performance.now();
        await r.device.queue.onSubmittedWorkDone();
        const finish=performance.now();
        return {rows,ambientDuringTimedWindow:ambientCalls-beforeAmbient,
          submitBatchMs:submitEnd-start,tailFenceMs:finish-submitEnd,
          avgTotalMs:(finish-start)/cams.length,avgSubmissionMs:(submitEnd-start)/cams.length,
          passes: (finish-start)/cams.length<settings.performanceGateMs};
      }
      await r.device.queue.onSubmittedWorkDone();
      const directRegular=await direct(false);
      const directWithoutRaf=await direct(true);
      const offscreen=await v.benchmarkCameraSequence(cams,{warmupFrames:settings.warmup,measureContinuity:false});
      window.__auditPauseRaf=false;
      const compositorRaf=await v.recordScriptedRafSequence(cams,{warmupFrames:settings.warmup,measureContinuity:false});
      await r.device.queue.onSubmittedWorkDone();
      r.render=original;
      const adapter=await navigator.gpu.requestAdapter();
      return {pinned,directRegular,directWithoutRaf,offscreen,compositorRaf,manualCalls,
        adapter:{vendor:adapter.info.vendor,architecture:adapter.info.architecture,
          description:adapter.info.description,userAgent:navigator.userAgent}};
    },settings);
    assert.deepEqual(errors,[]);
    assert.equal(result.manualCalls,48);
    assert.equal(result.pinned.params.qualityTier,'desktop_96k');
    assert.equal(result.pinned.camera.width,1440);
    assert.equal(result.pinned.camera.height,900);
    assert.equal(result.directWithoutRaf.ambientDuringTimedWindow,0);
    assert.equal(result.directRegular.rows.at(-1).activeSplatCount,33531);
    if(out.runs.length) {
      assert.deepEqual(result.pinned,out.runs[0].pinned);
      assert.deepEqual(result.adapter,out.runs[0].adapter);
    }
    out.runs.push({replica,...result});
    writeFileSync(resolve(here,'orbit-audit.json'),JSON.stringify(out,null,2)+'\n');
    console.log(replica,result.directRegular.avgTotalMs,result.directWithoutRaf.avgTotalMs);
    await page.close();
  }
}finally{
  await browser.close();
}
