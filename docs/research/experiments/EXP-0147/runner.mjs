import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base=path.dirname(fileURLToPath(import.meta.url));
const { chromium }=createRequire(path.join(base,'control/web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const side=1280;
const sceneArcsecPerHr=(3.7/8580)*(180/Math.PI)*3600;
const camera={
  mode:'orbit',inclDeg:22,azDeg:0,paDeg:0,winding:1,zoom:1,width:side,height:side,
  baseScale256:(256*sceneArcsecPerHr)/(side*.305),persp:0,panGal:[0,0,0],autoPersp:false,
};
const filters=['hst.acs.f814w','hst.acs.f814w','hst.acs.f814w'];
const summary={side,camera,sceneArcsecPerHr,scenePixelArcsec:.305,filters,captures:{}};
try {
  const adapterContext=await browser.newContext();
  const adapterPage=await adapterContext.newPage();
  await adapterPage.goto('http://127.0.0.1:'+process.argv[2]+'/');
  summary.adapter=await adapterPage.evaluate(async()=>{const a=await navigator.gpu.requestAdapter();return {vendor:a.info.vendor,architecture:a.info.architecture,description:a.info.description,ua:navigator.userAgent};});
  await adapterContext.close();
  for (const [variant,index] of [['control',2],['point',3],['cluster',4],['hii',5]]) {
    const context=await browser.newContext({viewport:{width:side,height:side},deviceScaleFactor:1});
    const page=await context.newPage();
    const errors=[];
    page.on('pageerror', e=>errors.push(String(e)));
    await page.goto('http://127.0.0.1:'+process.argv[index]+'/',{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer && window.__galaxyRenderer);
    summary.captures[variant]={};
    for(const seed of [628,7,941]) {
      const result = await page.evaluate(async ({seed,camera,filters})=>{
        const v=window.__galaxyViewer;
        v.setGuiVisible(false);
        v.setContinuousRender(false);
        v.setPreset('spiral');
        v.setParams({seed,nFgStars:0});
        v.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
        v.setCameraMode('orbit');
        v.setCamera(camera);
        return v.renderSceneLinearB64({
          width:camera.width,height:camera.height,stage:'raster',bandIds:filters,
          bandWavelengthsUm:[.8057,.8057,.8057],
        });
      },{seed,camera,filters});
      if(result.shape.join()!==`3,${side},${side}`) throw new Error(JSON.stringify(result.shape));
      const bytes=Buffer.from(result.b64,'base64');
      fs.writeFileSync(path.join(base,variant,`${seed}.f32`),bytes);
      summary.captures[variant][seed]=createHash('sha256').update(bytes).digest('hex');
      console.log(variant,seed,bytes.length);
    }
    if(errors.length) throw Error(errors.join('\n'));
    await context.close();
  }
} finally {
  await browser.close();
}
fs.writeFileSync(path.join(base,'manifest.json'),JSON.stringify(summary,null,2)+'\n');
