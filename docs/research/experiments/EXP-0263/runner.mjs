import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const archive = JSON.parse(fs.readFileSync(path.join(root,'archive/fixture.json')));
const tokens = ['ordinary-before', 'held-A', 'repeat-A', 'held-B', 'repeat-B', 'restore-A', 'ordinary-after'];
const payloads = {};
for (const [id,row] of Object.entries(archive.samples)) {
  const packed = fs.readFileSync(path.join(root,'archive',row.membership.file));
  assert.equal(sha(packed),row.membership.sha256);
  assert.equal(packed.length,4*row.membership.words);
  assert.equal(sha(fs.readFileSync(path.join(root,'archive',row.file))),row.sha256);
  payloads[id] = packed.toString('base64');
}
assert.equal(archive.samples.A.pressure.metadataHash,archive.samples.B.pressure.metadataHash);
assert.equal(archive.samples.A.macroHash,archive.samples.B.macroHash);
assert.equal(archive.samples.A.residualHash,archive.samples.B.residualHash);
assert.notEqual(archive.samples.A.sha256,archive.samples.B.sha256);
assert.notEqual(archive.samples.A.membership.sha256,archive.samples.B.membership.sha256);
if (process.argv.includes('--plan')) {
  console.log(JSON.stringify({archive,tokens},null,2));
  process.exit(0);
}
const [url,out] = process.argv.slice(2);
if (!out || !/^http:\/\/127\.0\.0\.1:\d+\/$/.test(url)) throw Error('Expected loopback URL and new output folder.');
fs.mkdirSync(out);
const { chromium } = createRequire(import.meta.url)('./candidate/web/node_modules/@playwright/test');
const browser = await chromium.launch({ channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu', '--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
] });
const report = { scene:archive.scene, time:0, browser:browser.version(), captures:[], errors:[] };
const save = () => fs.writeFileSync(path.join(out,'result.json'),JSON.stringify(report,null,2)+'\n');
const size = archive.size;
try {
  const ctx = await browser.newContext({ viewport:{width:size,height:size},deviceScaleFactor:1 });
  await ctx.addInitScript(() => {
    let blocked = 0;
    window.requestAnimationFrame = () => ++blocked;
    window.cancelAnimationFrame = () => {};
  });
  const page = await ctx.newPage();
  page.on('pageerror', e => report.errors.push(String(e)));
  page.on('console', m => {
    if(m.type()==='error'&&!m.location().url.endsWith('/favicon.ico'))report.errors.push(m.text());
  });
  await page.goto(url,{waitUntil:'networkidle'});
  await page.waitForFunction(()=>window.__galaxyViewer&&window.__galaxyRenderer?.device,null,{polling:50,timeout:60000});
  const live = await page.evaluate(({scene,pinned}) => {
    const v = window.__galaxyViewer;
    v.setContinuousRender(false); v.setGuiVisible(false);
    v.setPreset(scene); v.setParams(pinned.params); v.setCamera(pinned.camera); v.setObs(pinned.obs);
    const {params,camera,obs}=v.getState();
    return {params,camera,obs,format:window.__galaxyRenderer.format};
  },archive);
  for(const key of ['params','camera','obs','format']) assert.deepEqual(live[key],archive.pinned[key]);
  for (const token of tokens) {
    const selection = token.endsWith('A') ? 'A' : token.endsWith('B') ? 'B' : null;
    const result=await page.evaluate(async ({token,selection,payload,size,bands,expectedMetadata})=>{
      const r=window.__galaxyRenderer, v=window.__galaxyViewer, dev=r.device;
      const hash = async bytes => [...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))]
        .map(b=>b.toString(16).padStart(2,'0')).join('');
      let replayBuffer;
      const tiles=(size/16)**2;
      const prefixWords=Math.min(r.maxTilePairs,tiles*4096);
      const metadataBytes=20*tiles;
      const staging=dev.createBuffer({
        size:metadataBytes+4*prefixWords,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ,
      });
      try {
        if (selection) {
          if(window.__exp0263Meta.hash!==expectedMetadata) throw Error('Unsafe source topology');
          const bytes=Uint8Array.from(atob(payload),c=>c.charCodeAt(0));
          const packed=new Uint32Array(bytes.buffer);
          const {offsets,lengths}=window.__exp0263Meta;
          let start=2*tiles;
          const spans=[];
          for (let t=0;t<tiles;t++) {
            const want=packed[2*t+1];
            if(packed[2*t]!==start||want!==lengths[t]||offsets[t]+want>prefixWords) {
              throw Error('Archived held list does not fit native tile '+t);
            }
            if(want)spans.push([4*start,4*offsets[t],4*want]);
            start+=want;
          }
          if(start!==packed.length) throw Error('Wrong archived payload length');
          replayBuffer=dev.createBuffer({
            size:bytes.byteLength,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC,
          });
          dev.queue.writeBuffer(replayBuffer,0,bytes);
          r.exp0263Replay={source:replayBuffer,spans};
        }
        const pixel = await v.renderSceneLinearB64({
          width:size,height:size,stage:'raster',geometryPolicy:'literal',
          bandIds:bands,bandWavelengthsUm:[.8057,.6567,.53237],
        });
        const enc=dev.createCommandEncoder();
        enc.copyBufferToBuffer(r.tileCountsBuf,0,staging,0,8*tiles);
        enc.copyBufferToBuffer(r.tileCapsBuf,0,staging,8*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileCursorsBuf,0,staging,12*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileOffsetsBuf,0,staging,16*tiles,4*tiles);
        enc.copyBufferToBuffer(r.tileEntriesBuf,0,staging,metadataBytes,4*prefixWords);
        dev.queue.submit([enc.finish()]);
        await staging.mapAsync(GPUMapMode.READ);
        const mapped=staging.getMappedRange();
        const raw=new Uint32Array(mapped,0,metadataBytes/4);
        const entries=new Uint32Array(mapped,metadataBytes,prefixWords);
        const caps=raw.subarray(2*tiles,3*tiles);
        const offsets=raw.subarray(4*tiles,5*tiles);
        const lengths=caps.map(c=>c>>>13);
        const packed=new Uint32Array(2*tiles+lengths.reduce((x,y)=>x+y,0));
        let start=2*tiles;
        for(let t=0;t<tiles;t++) {
          const n=lengths[t];
          if(n>4096||offsets[t]+n>prefixWords)throw Error('Bad post-frame tile '+t);
          packed[2*t]=start;
          packed[2*t+1]=n;
          packed.set(entries.subarray(offsets[t],offsets[t]+n),start);
          start+=n;
        }
        const metadataHash=await hash(new Uint8Array(mapped,0,metadataBytes));
        if(token==='ordinary-before') {
          window.__exp0263Meta={hash:metadataHash,offsets:Array.from(offsets),lengths:Array.from(lengths)};
        }
        const data=r.currentData;
        const result={
          ...pixel, metadataHash, membershipHash:await hash(packed), macroHash:await hash(data.splats),
          residualHash:await hash(data.residuals), obsHash:await hash(r.obsU32),
          lutHash:await hash(r.cachedLut.lut), weightsHash:await hash(r.lodWeightsCpu.subarray(0,r.obsU32[60])),
          counts:[data.count,r.currentBaseStarCount,r.obsU32[60]], liveFrames:v.getState().lastTelemetry!==null,
        };
        staging.unmap();
        return result;
      } finally {
        delete r.exp0263Replay;
        replayBuffer?.destroy();
        staging.destroy();
      }
    },{token,selection,payload:payloads[selection],size,bands:archive.bands,
      expectedMetadata:archive.samples.A.pressure.metadataHash});
    assert.deepEqual(result.shape,[3,size,size]);
    assert.equal(result.liveFrames,false);
    const bytes=Buffer.from(result.b64,'base64');
    const file=token+'.f32';
    fs.writeFileSync(path.join(out,file),bytes);
    delete result.b64;
    report.captures.push({token,selection,file,sha256:sha(bytes),...result});
    save();
    assert.deepEqual(report.errors,[]);
    // Unsupported census changes could make the next injection target unsafe.
    assert.equal(result.metadataHash,archive.samples.A.pressure.metadataHash);
    assert.equal(result.macroHash,archive.samples.A.macroHash);
    assert.equal(result.residualHash,archive.samples.A.residualHash);
    for(const key of ['obsHash','lutHash','weightsHash','counts']) {
      assert.deepEqual(result[key],report.captures[0][key]);
    }
    console.log(token,report.captures.at(-1).sha256,result.membershipHash);
  }
  const held=report.captures.filter(c=>c.selection);
  report.exact = held.every(c=>c.sha256===archive.samples[c.selection].sha256
    && c.membershipHash===archive.samples[c.selection].membership.sha256);
  save();
  if (!report.exact) throw Error('A held archived payload or raster changed.');
} finally {
  save();
  await browser.close();
}
