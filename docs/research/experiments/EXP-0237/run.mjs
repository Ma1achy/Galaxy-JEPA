import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {writeFileSync} from 'node:fs';
import {basename,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
const [anchor]=process.argv.slice(2);
const base=fileURLToPath(new URL('.',import.meta.url));
const origin='https://rosse-aligned-replay.invalid';
if(!anchor)throw Error('Expected installed Rosse web package.json');
const {chromium}=createRequire(resolve(anchor))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist']});
try{
  const results=[];
  const reports=[];
  for(const j of [0,1]){
    const page=await browser.newPage();
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.route('**/*',async route=>{
      const url=new URL(route.request().url());
      const n=url.pathname==='/'?'index.html':basename(url.pathname);
      const mime={html:'text/html',mjs:'text/javascript',json:'application/json',wgsl:'text/plain',rgba8:'application/octet-stream',bin:'application/octet-stream'}[n.split('.').at(-1)];
      if(url.origin!==origin||!mime||(url.pathname!=='/'&&url.pathname!=='/'+n))return route.abort();
      return route.fulfill({path:resolve(base,n),contentType:mime});
    });
    await page.goto(origin+'/',{waitUntil:'load'});
    await page.waitForFunction(()=>typeof window.runAligned==='function');
    const native=await page.evaluate(first=>window.runAligned(first),j===0);
    assert.deepEqual(errors,[]);
    if(j===0)
      for(const frame of native.captures){
        for(const key of ['emission','transmission'])
          if(frame[key])writeFileSync(resolve(base,frame.label+'-'+key+'.f32'),Buffer.from(frame[key],'base64'));
      }
    results.push({...native,captures:native.captures.map(({emission,transmission,...proof})=>proof)});
    await page.close();
  }
  assert.deepEqual(results[0],results[1]);
  for(const n of results) {
    const {captures,...rest}=n;
    reports.push({...rest,captures:captures.map(({emissionTile,transTile,...r})=>r)});
  }
  const report={nativeRepeats:reports};
  writeFileSync(resolve(base,'native-report.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify({adapter:reports[0].adapter,captures:reports[0].captures}));
} finally {
  await browser.close();
}
