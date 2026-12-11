import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const base = path.dirname(fileURLToPath(import.meta.url));
const read = name => JSON.parse(fs.readFileSync(path.join(base,name)));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const ref = read('reference-manifest.json');
const root = read('root-reference.json');
const targets = read('exp0109-reference.json');
const { chromium } = createRequire(path.join(base,'control/web/package.json'))('@playwright/test');
const browser = await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist','--enable-gpu-rasterization',
]});
const cases = targets.targets.flatMap(target=>[4,36].map(zoom=>({
  slot:target.slot,zoom,camera:{...ref.camera,zoom,panGal:target.xyz},
})));
const expectedRoot = root.expected_root_sha256_by_seed['628'];
const summary = {seed:628,filters:ref.filters,targets:cases,captures:{}};
const fixture = { seed:628, side:ref.side, filters:ref.filters };

try {
  for (const [variant,port] of [['stock',process.argv[2]],['probe',process.argv[3]]]) {
    const page = await browser.newPage({ viewport:{width:ref.side,height:ref.side},deviceScaleFactor:1 });
    const errors=[];
    page.on('pageerror',error=>errors.push(String(error)));
    page.on('console',msg=>{
      if(msg.type()==='error'&&!msg.location().url.endsWith('/favicon.ico'))errors.push(msg.text());
    });
    // Hold only the uncontrolled display animation. Direct linear API calls are unchanged.
    await page.addInitScript(()=>{
      const native = window.requestAnimationFrame.bind(window);
      window.requestAnimationFrame = frame => native(timestamp=>{
        if(!window.__exp0110Hold)frame(timestamp);
      });
      window.__exp0110Hold = true;
    });
    await page.goto('http://127.0.0.1:'+port+'/',{waitUntil:'networkidle'});
    await page.waitForFunction(()=>window.__galaxyViewer && window.__galaxyRenderer);
    await page.evaluate(seed=>{
      const v=window.__galaxyViewer;
      v.setGuiVisible(false);
      v.setContinuousRender(false);
      v.setPreset('spiral');
      v.setParams({seed,nFgStars:0});
      v.setObs({distanceMpc:8.58,redshiftZ:0,autoExposure:false,viewSurveyMode:'mode_a'});
      v.setCameraMode('orbit');
    },fixture.seed);
    const far = await page.evaluate(async ({camera,side,filters})=>{
      const v=window.__galaxyViewer;
      window.__exp0110Mode=0;
      v.setCamera(camera);
      return (await v.renderSceneLinearB64({width:side,height:side,stage:'raster',
         bandIds:filters,bandWavelengthsUm:[.6567,.6567,.8057]})).b64;
    },{camera:ref.camera,...fixture});
    const farSha=sha(Buffer.from(far,'base64'));
    assert.equal(farSha,ref.captures.control['628']);
    summary[variant+'FarControlSha256']=farSha;

    for(const pose of cases) {
      const {slot,zoom,camera}=pose;
      const id=slot+'-z'+zoom;
      const caps=summary.captures[id]??={};
      await page.evaluate(camera=>window.__galaxyViewer.setCamera(camera),camera);
      const modes=variant==='stock'
        ? [['priming',0],['stock',0],['stock-repeat',0]]
        : [['priming',0],['probe',0],['omit',2|(slot<<4)],['no-fade',4|(slot<<4)],['restore',0]];
      for (const [label,mode] of modes) {
        const first = label==='priming';
        const result = await page.evaluate(async ({mode,side,filters,slot,first,inspect})=>{
          const v=window.__galaxyViewer;
          const renderer=window.__galaxyRenderer;
          window.__exp0110Mode=mode;
          const render=await v.renderSceneLinearB64({
            width:side,height:side,stage:'raster',bandIds:filters,bandWavelengthsUm:[.6567,.6567,.8057],
          });
          if(first)return null;
          const hash=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
            x=>x.toString(16).padStart(2,'0')).join('');
          const roots=renderer.currentData.splats;
          const rootSha256=await hash(new Uint8Array(roots.buffer,roots.byteOffset,roots.byteLength));
          const count=renderer.currentData.count;
          const basePoints=renderer.currentBaseStarCount;
          const active=renderer.obsU32[60];
          const reserved=renderer.hierarchy.childPoolCapacity;
          const geometry={persp:renderer.obsF32[26],pinhole:renderer.obsF32[48],scalePx:renderer.obsF32[11]};
          const device=renderer.device;
          const copied = async blocks=>{
            const n=blocks.reduce((total,block)=>total+block[2],0);
            const out=device.createBuffer({size:n*4,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
            const enc=device.createCommandEncoder();
            let offset=0;
            for(const [buffer,start,words] of blocks) {
              enc.copyBufferToBuffer(buffer,start*4,out,offset*4,words*4);
              offset+=words;
            }
            device.queue.submit([enc.finish()]);
            await out.mapAsync(GPUMapMode.READ);
            const data=new Uint32Array(out.getMappedRange()).slice();
            out.unmap();
            out.destroy();
            return data;
          };
          let tileAudit;
          if(inspect){
            const tiles=side/16;
            const n=tiles*tiles;
            const head=await copied([
              [renderer.projPrimsBuf,slot*20,20],[renderer.tileBoundsBuf,slot*4,4],
              [renderer.tileOffsetsBuf,0,n],[renderer.tileCapsBuf,0,n],[renderer.tileCountsBuf,0,n*2],
            ]);
            const projectedWords=Array.from(head.slice(0,20));
            const bounds=Array.from(head.slice(20,24));
            const b=word=>(word&65535)-32768;
            const loX=Math.max(b(bounds[0]),0), hiX=Math.min(b(bounds[1]),tiles-1);
            const loY=Math.max(b(bounds[0]>>>16),0),hiY=Math.min(b(bounds[1]>>>16),tiles-1);
            const cells=[];
            for(let y=loY;y<=hiY;y++){
              for(let x=loX;x<=hiX;x++){
                const id=y*tiles+x;
                const start=head[24+id];
                const caps=head[24+n+id];
                const kept=caps>>>13;
                if(kept>0)cells.push([id,start,kept,caps&8191,head[24+2*n+2*id],head[24+2*n+2*id+1]]);
              }
            }
            if(!cells.length)throw new Error('No tile lists under selected root bounds');
            const begin=Math.min(...cells.map(cell=>cell[1]));
            const end=Math.max(...cells.map(cell=>cell[1]+cell[2]));
            const entries=await copied([[renderer.tileEntriesBuf,begin,end-begin]]);
            const admitted=[];
            const retainedHashes=[];
            for(const [id,start,kept,cap,multi,single] of cells){
              const list=entries.subarray(start-begin,start-begin+kept);
              const rank=list.findIndex(v=>(v&524287)===slot);
              if(rank!==-1){
                admitted.push([id,rank,kept,cap,multi,single]);
                retainedHashes.push(await hash(new Uint8Array(list.buffer,list.byteOffset,list.byteLength)));
              }
            }
            if(!admitted.length)throw new Error('Selected root absent from sorted tile lists');
            tileAudit={
              bounds,projectedWords,admittedTiles:admitted.map(row=>row[0]),
              admittedTilesCount:admitted.length,nonemptyBoundingTilesCount:cells.length,
              selectedAdmissionAndOrderSha256:await hash(new TextEncoder().encode(JSON.stringify([admitted,retainedHashes]))),
              cappedAdmittedTilesCount:admitted.filter(([, ,kept, ,multi,single])=>kept<multi+single).length,
            };
          }
          return {...render,rootSha256,count,basePoints,active,reserved,dynamicPoints:active-basePoints-count-reserved,
              geometry,tileAudit};
        },{mode,side:fixture.side,filters:fixture.filters,slot,first,inspect:variant==='probe'});
        if(first)continue;
        const {b64,...meta}=result;
        const bytes=Buffer.from(b64,'base64');
        const digest=sha(bytes);
        assert.equal(meta.shape.join(),`3,${fixture.side},${fixture.side}`);
        assert.equal(meta.rootSha256,expectedRoot);
        assert.equal(meta.count,8951);
        assert.equal(meta.basePoints,26000);
        assert.equal(meta.reserved,32768);
        assert.equal(meta.geometry.persp,0);
        assert.equal(meta.geometry.pinhole,0);
        if(!['stock-repeat','restore'].includes(label)){
          fs.writeFileSync(path.join(base,`${id}-${label}.f32`),bytes);
        }
        caps[label]={sha256:digest,...meta};
        const stock=caps.stock;
        if(label==='stock-repeat'||label==='probe'||label==='restore'){
          assert.equal(digest,stock.sha256,`${id} ${label}`);
        }
        assert.equal(meta.dynamicPoints,stock.dynamicPoints,`${id} ${label} dynamic count`);
        if(meta.tileAudit)assert.deepEqual(meta.tileAudit,caps.probe.tileAudit,`${id} ${label} admission`);
        console.log(id,label,digest,meta.dynamicPoints,meta.tileAudit?.admittedTilesCount);
      }
    }
    assert.deepEqual(errors,[]);
    await page.close();
  }
}finally{await browser.close();}
fs.writeFileSync(path.join(base,'output-manifest.json'),JSON.stringify(summary,null,2)+'\n');
