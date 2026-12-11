import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createRequire} from 'node:module';
import {readFileSync, writeFileSync} from 'node:fs';
import {dirname, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const load = path => JSON.parse(readFileSync(resolve(here, path)));
const original = load('trace-manifest.json');
const sky = load('reference-manifest.json');
const points = load('trace-pixels.json');
const witnessPixels=load('witness-pixels.json');
const bank = load('packed-seeds.json');
const witness = load('floor-attribution.json');
const approved = new Map(bank.hii.map(s=>[s.slot,s]));
const {chromium} = createRequire(resolve(here, 'probe/web/package.json'))('@playwright/test');
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const browser = await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const out = {head:original.head, bands:original.bandIds, cases:{}};
try {
  const page = await browser.newPage({viewport:{width:sky.side,height:sky.side},deviceScaleFactor:1});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('console', msg => {
    if (msg.type()==='error' && !msg.location().url.endsWith('/favicon.ico')) errors.push(msg.text());
  });
  await page.addInitScript(() => {
    window.requestAnimationFrame = () => 0;
  });
  await page.goto('http://127.0.0.1:'+process.argv[2]+'/',{waitUntil:'networkidle'});
  await page.waitForFunction(() => window.__galaxyViewer && window.__galaxyRenderer);
  await page.evaluate(({camera,seed}) => {
    const viewer = window.__galaxyViewer;
    viewer.setGuiVisible(false);
    viewer.setContinuousRender(false);
    viewer.setPreset('spiral');
    viewer.setParams({seed,nFgStars:0});
    viewer.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
    viewer.setCameraMode('orbit');
    viewer.setCamera(camera);
  }, {camera:sky.camera,seed:original.seed});

  async function capture(config, diagnostic, pixels, nativeFile=null) {
    const result = await page.evaluate(async ({config,diagnostic,pixels,side,bandIds,nativeFile}) => {
      window.__exp0118Configuration = config;
      window.__exp0120Diagnostic = diagnostic;
      const viewer = window.__galaxyViewer;
      const renderer = window.__galaxyRenderer;
      const res = await viewer.renderSceneLinearB64({
        width:side, height:side, stage:'raster', bandIds, bandWavelengthsUm:[.6567,.6567,.8057],
      });
      if (!pixels.length) return {...res, raw:[], sources:[]};
      const device = renderer.device;
      async function read(blocks) {
        const bytes = blocks.reduce((sum,b) => sum+b.size,0);
        const staging = device.createBuffer({size:bytes,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
        const cmd = device.createCommandEncoder();
        let cursor = 0;
        for (const block of blocks) {
          cmd.copyBufferToBuffer(block.buffer,block.offset,staging,cursor,block.size);
          cursor += block.size;
        }
        device.queue.submit([cmd.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const contents = staging.getMappedRange().slice(0);
        staging.unmap();
        staging.destroy();
        return contents;
      }
      const data = new Float32Array(await read(pixels.flatMap(pixel => [
        {buffer:renderer.fgEmissionBuf,offset:pixel*16,size:16},
        {buffer:renderer.fgTransBuf,offset:pixel*16,size:16},
      ])));
      const raw = pixels.map((pixel,i) => ({
        pixel,
        emission:Array.from(data.subarray(i*8,i*8+4)),
        transmission:Array.from(data.subarray(i*8+4,i*8+8)),
      }));
      const ids = diagnostic===1 ? [...new Set(raw.map(p=>p.transmission[3]-1).filter(id=>id>=0))] : [];
      const sources = [];
      if (ids.length) {
        const words = new Uint32Array(await read(ids.flatMap(id => [
          {buffer:renderer.splatsBuf,offset:id*64,size:64},
          {buffer:renderer.projPrimsBuf,offset:id*80,size:80},
        ])));
        for (const [i,id] of ids.entries()) {
          const packed = words.subarray(i*36,i*36+16);
          const projected = words.subarray(i*36+16,i*36+36);
          sources.push({
            id,
            packedArchetype:(packed[3]>>>20)&7,
            projectedArchetype:projected[19]&7,
            microDetailHalf:packed[14]>>>16,
            packedSeed:packed[15],
            projectedPhaseSeed:projected[15],
            projectedProfileCode:projected[19]>>>24,
            mainProfileLog2:(projected[19]>>>24)/16,
            fallbackProfileLog2:Math.min(Math.fround(5.4),(projected[19]>>>24)/16),
            projectedFlux:Array.from(new Float32Array(projected.buffer,projected.byteOffset+16*4,3)),
          });
        }
      }
      let nativeB64=null, transSha=null;
      if(nativeFile){
        const size=side*side*16;
        const e=new Uint8Array(await read([{buffer:renderer.fgEmissionBuf,offset:0,size}]));
        const arr=[];
        for(let i=0;i<e.length;i+=32768)arr.push(String.fromCharCode(...e.subarray(i,i+32768)));
        nativeB64=btoa(arr.join(''));
        const t=await read([{buffer:renderer.fgTransBuf,offset:0,size}]);
        const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',t));
        transSha=Array.from(digest).map(i=>i.toString(16).padStart(2,'0')).join('');
      }
      return {...res, raw, sources, nativeB64, transSha};
    }, {config,diagnostic,pixels,side:sky.side,bandIds:original.bandIds,nativeFile});
    assert.deepEqual(result.shape,[3,sky.side,sky.side]);
    const bytes = Buffer.from(result.b64,'base64');
    let signedSha=null;
    if(nativeFile){
      const b=Buffer.from(result.nativeB64,'base64');
      assert.equal(b.length,sky.side*sky.side*16);
      writeFileSync(resolve(here,nativeFile),b);
      signedSha=sha(b);
    }
    return {signedSha,transSha:result.transSha,data:new Float32Array(bytes.buffer,bytes.byteOffset,bytes.byteLength/4),
      sha256:sha(bytes), raw:result.raw, sources:result.sources};
  }

  function stats(before, after, stock, off) {
    const pixels = sky.side*sky.side;
    return Array.from({length:3},(_,band) => {
      let changed=0, outsideFamily=0, signed=0, l1=0, maxAbs=0, decreased=0, increased=0, zeroToPositive=0, positiveToZero=0;
      let beforeSum=0;
      for (let i=band*pixels; i<(band+1)*pixels; i++) {
        const d=after[i]-before[i];
        beforeSum+=before[i];
        if (!d) continue;
        changed++;
        decreased += Number(d<0);
        increased += Number(d>0);
        zeroToPositive += Number(before[i]===0 && after[i]>0);
        positiveToZero += Number(before[i]>0 && after[i]===0);
        outsideFamily += Number(stock[i]===off[i]);
        signed+=d;
        l1+=Math.abs(d);
        maxAbs=Math.max(maxAbs,Math.abs(d));
      }
      return {changed,outsideFamily,signed,l1,maxAbs,decreased,increased,zeroToPositive,positiveToZero,beforeSum};
    });
  }

  const disabledFar=await capture(null,0,[0],'disabled-far-signed.f32');
  out.disabledFar=disabledFar.sha256;
  writeFileSync(resolve(here,'disabled-far-gate.json'),JSON.stringify({observed:out.disabledFar,expected:original.probeFarSha256,signed:disabledFar.signedSha},null,2)+'\n');
  assert.equal(out.disabledFar,original.probeFarSha256);
  const zoom='48',slot=3106;
  const fixture=original.cases[zoom];
  const expectedRoot=approved.get(slot);
  assert(fixture&&points[zoom]&&expectedRoot);
  await page.evaluate(camera => window.__galaxyViewer.setCamera(camera),fixture.camera);
  await capture(null,0,[]);
  const px=points[zoom];
  const nominalCfg={mode:0,root:original.root,expectedFade:fixture.captures.nominal.witness.expectedFade};
  const familyCfg={mode:1,root:original.root,expectedFade:fixture.captures['family-off'].witness.expectedFade};
  const nominal=await capture(nominalCfg,0,px);
  assert.equal(nominal.sha256,fixture.captures.nominal.sha256,zoom+' stock hash');
  assert.deepEqual(nominal.raw,fixture.captures.nominal.trace);
  const parentRemoved=await capture(familyCfg,0,px);
  assert.equal(parentRemoved.sha256,fixture.captures['family-off'].sha256,zoom+' parent-removal hash');
  assert.deepEqual(parentRemoved.raw,fixture.captures['family-off'].trace,zoom+' parent-removal signed samples');
  const variants={};
  for(const [arm,mode] of Object.entries({stock:0,removed:5,floor:6,compat:7})){
    const candidate=await capture(familyCfg,mode,witnessPixels,arm+'.f32');
    if(arm==='stock')assert.equal(candidate.sha256,parentRemoved.sha256);
    else{
      assert.notEqual(candidate.sha256,parentRemoved.sha256,arm+' no rendered intervention');
      assert.equal(candidate.transSha,variants.stock.trans_sha256,arm+' full frame transmittance/overdraw changed');
      assert.deepEqual(candidate.raw.map(p=>p.emission[3]),variants.stock.trace.map(p=>p.opacity));
    }
    variants[arm]={published_sha256:candidate.sha256,signed_sha256:candidate.signedSha,trans_sha256:candidate.transSha,
                   trace:candidate.raw.map(x=>({pixel:x.pixel,rgb:x.emission.slice(0,3),trans:x.transmission,opacity:x.emission[3]}))};
  }
  const restored=await capture(familyCfg,0,witnessPixels,'restored.f32');
  assert.equal(restored.sha256,parentRemoved.sha256);
  assert.equal(restored.signedSha,variants.stock.signed_sha256);
  assert.equal(restored.transSha,variants.stock.trans_sha256);
  out.cases[zoom]={stock_nominal_sha256:nominal.sha256,parent_removed_sha256:parentRemoved.sha256,
                  restored_sha256:restored.sha256,fixed_camera:fixture.camera,slot,variants};
  assert.deepEqual(errors,[]);
} finally {
  await browser.close();
}
writeFileSync(resolve(here,'root-witness.json'),JSON.stringify(out,null,2)+'\n');
