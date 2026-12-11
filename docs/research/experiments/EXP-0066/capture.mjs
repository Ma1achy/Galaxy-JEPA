import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';
import path from 'node:path';
import { createRequire } from 'node:module';

const [url, output] = process.argv.slice(2);
if (!url || !output) throw new Error('Usage: node experiment/capture.mjs VIEWER_URL OUTPUT_DIR');
fs.mkdirSync(output, { recursive:true });
const { chromium } = createRequire(new URL('../web/package.json', import.meta.url))('@playwright/test');
const browser = await chromium.launch({
  channel: 'chrome', headless: true,
  args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
});
try {
  const page = await browser.newPage({viewport:{width:640,height:480}});
  const errors=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('console',msg=>{
    if (msg.type()==='error' && /shader|WebGPU|device.lost/i.test(msg.text())) errors.push(msg.text());
  });
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>Boolean(window.__galaxyViewer && window.__galaxyRenderer));
  const setup = await page.evaluate(async()=>{
    const v=window.__galaxyViewer;
    v.setPreset('spiral');
    v.setSurveyPreset('hst_true_halpha');
    v.setGuiVisible(false);
    v.setContinuousRender(false);
    await window.__galaxyRenderer.waitForGpuIdle();
    return {params:{...v.getState().params},obs:{...v.getState().obs}};
  });
  assert.equal(setup.params.seed,628);
  const geometryCases=[
    {name:'auto_wide', zoom:3.5, autoPersp:true, persp:0, stage:'raster'},
    {name:'auto_near', zoom:16, autoPersp:true, persp:0, stage:'raster'},
    {name:'explicit_ortho', zoom:16, autoPersp:false, persp:0, stage:'raster'},
    {name:'explicit_weak', zoom:16, autoPersp:true, persp:.05, stage:'raster'},
    {name:'auto_scene', zoom:3.5, autoPersp:true, persp:0, stage:'scene'},
  ];
  const reports=[];
  for (const item of geometryCases) {
    const measured=await page.evaluate(async item=>{
      const {defaultCamera,toUnifiedPinholeCamera}=await import('/src/rosse-core/camera.ts');
      const v=window.__galaxyViewer,r=window.__galaxyRenderer;
      const width=320,height=256;
      const camera={...defaultCamera(width,height),inclDeg:24,azDeg:15,paDeg:0,panGal:[.08,0,0],
        baseScale256:48,mode:'orbit',autoPersp:item.autoPersp,persp:item.persp,zoom:item.zoom};
      v.setCamera(camera);
      const opts={width,height,stage:item.stage};
      const capture=async(cam,policy)=>{
        v.setCamera(cam);
        await r.waitForGpuIdle();
        const policyOpts=policy?{...opts,geometryPolicy:policy}:opts;
        await v.renderSceneLinearB64(policyOpts);
        return v.renderSceneLinearB64(policyOpts);
      };
      const defaultRaster=await capture(camera,undefined);
      const nativeGeometry=toUnifiedPinholeCamera(camera,r.getStructureAnchors());
      const explicitLiteral=await capture(camera,'literal');
      const nativeRaster=await capture(camera,'native');
      const explicitNative=await capture(nativeGeometry,'literal');
      const returnRaster=await capture(camera,undefined);
      return {camera,nativeGeometry,params:{...v.getState().params},rasters:{
        defaultRaster,explicitLiteral,nativeRaster,explicitNative,returnRaster,
      }};
    }, item);
    assert.deepEqual(measured.params,setup.params);
    const captures={};
    const raw={};
    for (const [name,value] of Object.entries(measured.rasters)) {
      assert.deepEqual(value.shape,[3,256,320]);
      const bytes=Buffer.from(value.b64,'base64');
      assert.equal(bytes.length,3*256*320*4);
      const filename=`${item.name}-${name}.f32`;
      fs.writeFileSync(path.join(output,filename),bytes);
      raw[name]=bytes;
      captures[name]={filename,sha256:createHash('sha256').update(bytes).digest('hex')};
    }

    const compare=(ref, test)=>{
      const a=raw[ref],b=raw[test];
      let mag=0,err=0,max=0;
      for(let i=0;i<a.length;i+=4){
        const x=a.readFloatLE(i), y=b.readFloatLE(i);
        if (!Number.isFinite(x)||!Number.isFinite(y)) throw new Error('Non-finite readback');
        const diff=Math.abs(x-y);
        mag+=Math.abs(x); err+=diff; max=Math.max(max,diff);
      }
      assert(mag>0);
      return {byteIdentical:a.equals(b),relativeL1:err/mag,maxAbs:max};
    };
    reports.push({...item,camera:measured.camera,nativeGeometry:measured.nativeGeometry,captures,
      checks:{
        default_vs_literal:compare('defaultRaster','explicitLiteral'),
        native_vs_literal_effective_pose:compare('nativeRaster','explicitNative'),
        default_vs_return:compare('defaultRaster','returnRaster'),
        literal_vs_native:compare('explicitLiteral','nativeRaster'),
      },
    });
  }
  assert.deepEqual(errors,[]);
  fs.writeFileSync(path.join(output,'summary.json'),JSON.stringify({version:1,setup,reports},null,2)+'\n');
} finally {
  await browser.close();
}
