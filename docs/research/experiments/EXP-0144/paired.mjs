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
const spectra={
  'hst-f657n-acs-optics':{survey:'custom_bands',obs:{
    cameraPreset:'hst_acs',spikeMode:'hst_4vane',displayPsfSigmaPx:.52,
    bandIds:['hst.wfc3.f657n','hst.acs.f814w','hst.wfc3.f438w'],
    bandWavelengthsUm:[.6567,.8057,.4326],
    bandLabels:['WFC3 F657N','ACS F814W','WFC3 F438W'],
    halphaNarrowbandWeight:0,
  }},
  'sdss-optical':{survey:'sdss_opt',obs:{}},
  'jwst-nircam':{survey:'jwst_nircam',obs:{}},
  'jwst-miri':{survey:'jwst_miri',obs:{}},
};
const geometry={
  orbit:{camera:orbit(13),obs:{}},
  lensed:{camera:orbit(13),obs:{enableLensing:true,einsteinRadius:.8}},
  interior:{camera:fly(7),obs:{}},
};
const casePlan={'archive-orbit':{camera:orbit(13),obs:{},archived:'stock-a'}};
for(const [instrument,passband] of Object.entries(spectra)){
  for(const [projection,pose] of Object.entries(geometry)){
    casePlan[instrument+'-'+projection]={survey:passband.survey,camera:pose.camera,
      obs:{...passband.obs,...pose.obs}};
  }
}
const out={commit:reference.commit,settings,casePlan,exact:false,snapshots:{}};
function save(){
  writeFileSync(resolve(here,'snapshot-parity.json'),JSON.stringify(out,null,2)+'\n');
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
    v.setObs(pinned.obs);
    if(config.survey) v.setSurveyPreset(config.survey);
    v.setObs(config.obs);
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
    out.display={rgbaSha256:await digest(rgba),width,height,format,lit};
    const state=v.getState();
    return {frames:out,state:JSON.parse(JSON.stringify({params:state.params,camera:state.camera,obs:state.obs}))};
  },{config,pinned});
  return record;
}
function historyFingerprint(x){
  return {raster:{sha256:x.raster.sha256,shape:x.raster.shape},
    scene:{sha256:x.scene.sha256,shape:x.scene.shape},
    display:Object.fromEntries(['rgbaSha256','width','height','format','lit'].map(k=>[k,x.display[k]]))};
}
try {
  const stock=await open(process.argv[2]), second=await open(process.argv[2]), candidate=await open(process.argv[3]);
  for(const [branch,page] of [['stock-a',stock],['stock-b',second],['candidate',candidate]]){
    const branchOutput=out.snapshots[branch]={};
    for(const [id,config] of Object.entries(casePlan)){
      const capture=await exact(page,config);
      branchOutput[id]=capture;
      save();
      if(config.archived&&branch!=='candidate')
        assert.deepEqual(capture.frames,historyFingerprint(history[config.archived].frames),'Archived '+branch+' '+id);
      assert.deepEqual(capture.state.params,pinned.params,branch+' intrinsic params drifted');
      assert.equal(capture.state.camera.mode,config.camera.mode,branch+' camera mode');
      assert.equal(capture.state.obs.surveyPreset,config.survey??'hst_true_halpha',branch+' named filter configuration');
      assert.equal(Boolean(capture.state.obs.enableLensing),Boolean(config.obs.enableLensing),branch+' lens flag');
      if(branch!=='stock-a') assert.deepEqual(capture,out.snapshots['stock-a'][id],branch+' '+id);
      console.log('exact',branch,id,capture.frames.display.rgbaSha256);
    }
  }
  out.exact=true;
  save();
  await second.close();
  assert.deepEqual(errors,[]);
}finally{
  out.errors=errors;
  save();
  await browser.close();
}
