import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here=dirname(fileURLToPath(import.meta.url));
const load=x=>JSON.parse(readFileSync(resolve(here,x)));
const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
const {chromium}=createRequire(resolve(here,'stock/web/package.json'))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const reference=load('exp0130-reference.json');
const history=load('exp0135-reference.json').runs[0].cases;
const {settings}=reference;
const pinned=reference.runs[0].pinned;
const cam=pinned.camera;
const orbit=i=>({...cam,azDeg:20+i*.65,inclDeg:34+Math.sin(i*.2)*3});
const deep=i=>({...orbit(i),zoom:48*Math.pow(1.015,i),panGal:[.94,.38,0]});
const fly=i=>({...cam,mode:'fly',flyPos:[.95,-1.25+i*.008,.18],
  flyQuat:[0,0,0,1],fovYDeg:60,zoom:1.2});
const skyOff={enableDeepField:false,deepFieldDensity:0,enableMilkyWayStars:false,cirrusStrength:0};
const casePlan={
  orbit:{camera:orbit(13),obs:{},archived:'stock-a'},
  deep:{camera:deep(7),obs:{}},
  fly:{camera:fly(7),obs:{}},
  'offline-mask-seed-fallback':{camera:orbit(13),obs:{},seed:941},
  'orbit-stellar-shell-off':{camera:orbit(13),obs:{enableMilkyWayStars:false},archived:'stellar-shell-off'},
  'orbit-deep-field-off':{camera:orbit(13),obs:{enableDeepField:false,deepFieldDensity:0},archived:'deep-field-off'},
  'orbit-stellar-shell-off':{camera:orbit(13),obs:{enableMilkyWayStars:false},archived:'stellar-shell-off'},
  'orbit-ifn-off':{camera:orbit(13),obs:{cirrusStrength:0},archived:'ifn-off'},
  'orbit-all-sky-off':{camera:orbit(13),obs:skyOff,archived:'all-sky-off'},
  'fly-foreground-flag-off':{camera:fly(7),obs:{enableMilkyWayStars:false}},
};
const out={commit:reference.commit,settings,casePlan,exact:false,snapshots:{},pairs:[]};
function save(){
  writeFileSync(resolve(here,'paired.json'),JSON.stringify(out,null,2)+'\n');
}
const errors=[];
async function open(port){
  const page=await browser.newPage({viewport:{width:1440,height:900},deviceScaleFactor:1});
  page.on('pageerror',err=>errors.push(err.message));
  page.on('console',msg=>{
    if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico')) errors.push(msg.text());
  });
  await page.addInitScript(()=>{
    const native=window.requestAnimationFrame.bind(window);
    window.requestAnimationFrame=cb=>native(t=>{if(!window.__hold)cb(t);});
    window.__hold=true;
  });
  await page.goto('http://127.0.0.1:'+port+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device);
  const init=await page.evaluate(settings=>{
    const v=window.__galaxyViewer;
    v.setPreset(settings.preset);
    v.setSurveyPreset(settings.survey);
    v.setObs(settings.observation);
    v.setCamera(settings.camera);
    const s=v.getState();
    return JSON.parse(JSON.stringify({params:s.params,camera:s.camera,obs:s.obs}));
  },settings);
  assert.deepEqual(init,pinned);
  return page;
}
async function exact(page,config){
  const record=await page.evaluate(async ({config,pinned})=>{
    const v=window.__galaxyViewer;
    const r=window.__galaxyRenderer;
    if (config.seed !== undefined) v.setParams({seed:config.seed});
    v.setObs({...pinned.obs,...config.obs});
    v.setCameraMode(config.camera.mode);
    v.setCamera(config.camera);
    const {width,height}=config.camera, out={};
    const digest=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
      s=>s.toString(16).padStart(2,'0')).join('');
    for(const stage of ['raster','scene']){
      await v.renderSceneLinearB64({width,height,stage});
      const {b64,shape}=await v.renderSceneLinearB64({width,height,stage});
      const bytes=Uint8Array.from(atob(b64),s=>s.charCodeAt(0));
      out[stage]={sha256:await digest(bytes),shape};
      if (stage==='scene') out.scene.b64=b64;
    }
    const format=r.format;
    if(format!=='bgra8unorm'&&format!=='rgba8unorm')
      throw Error('Unexpected display format '+format);
    const t=r.device.createTexture({size:[width,height],format,
      usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
    const view=t.createView(), stride=Math.ceil(width*4/256)*256;
    const b=r.device.createBuffer({size:stride*height,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    const s=v.getState();
    for(let f=0;f<3;f++){
      const {enc}=r.encodeSingleDisplayFrame(s.params,config.camera,s.obs,view,false,false,false);
      if(f===2) enc.copyTextureToBuffer({texture:t},{buffer:b,bytesPerRow:stride},[width,height]);
      r.device.queue.submit([enc.finish()]);
      await r.device.queue.onSubmittedWorkDone();
    }
    await b.mapAsync(GPUMapMode.READ);
    const padded=new Uint8Array(b.getMappedRange());
    const rgba=new Uint8Array(width*4*height);
    let lit=0;
    for(let y=0;y<height;y++){
      for(let x=0;x<width;x++){
        const i=y*stride+x*4,j=(y*width+x)*4;
        rgba[j]=padded[i+(format==='bgra8unorm'?2:0)];
        rgba[j+1]=padded[i+1];
        rgba[j+2]=padded[i+(format==='bgra8unorm'?0:2)];
        rgba[j+3]=padded[i+3];
        if(rgba[j]||rgba[j+1]||rgba[j+2])lit++;
      }
    }
    b.unmap();b.destroy();t.destroy();
    if(lit<10_000)throw Error('Display snapshot is blank');
    let displayBytes='';
    for (let i=0;i<rgba.length;i+=0x8000) {
      displayBytes+=String.fromCharCode(...rgba.subarray(i,i+0x8000));
    }
    out.display={rgbaSha256:await digest(rgba),width,height,format,lit,b64:btoa(displayBytes)};
    return out;
  },{config,pinned});
  return record;
}
function historyFingerprint(x){
  return {raster:{sha256:x.raster.sha256,shape:x.raster.shape},
    scene:{sha256:x.scene.sha256,shape:x.scene.shape},
    display:Object.fromEntries(['rgbaSha256','width','height','format','lit'].map(k=>[k,x.display[k]]))};
}

try {
  const ports=process.argv.slice(2);
  assert.equal(ports.length,2);
  for (const [branch,port] of [['stock-a',ports[0]],['stock-b',ports[0]],['branch',ports[1]]]) {
    const page=await open(port);
    for (const id of ['orbit','orbit-stellar-shell-off','orbit-deep-field-off','orbit-all-sky-off','offline-mask-seed-fallback']) {
      const shot=await exact(page,casePlan[id]);
      const stem=resolve(here,branch+'--'+id);
      const raw=Buffer.from(shot.scene.b64,'base64');
      delete shot.scene.b64;
      assert.equal(sha(raw),shot.scene.sha256);
      const display=Buffer.from(shot.display.b64,'base64');
      delete shot.display.b64;
      assert.equal(sha(display),shot.display.rgbaSha256);
      if(branch.startsWith('stock')&&casePlan[id].archived) assert.deepEqual(shot,historyFingerprint(history[casePlan[id].archived].frames));
      writeFileSync(stem+'.rgba8',display);
      writeFileSync(stem+'.f32',raw);
      writeFileSync(stem+'.json',JSON.stringify(shot,null,2)+'\n');
      console.log(branch,id,shot.scene.sha256);
    }
    await page.close();
  }
  assert.deepEqual(errors,[]);
} finally {
  await browser.close();
}
