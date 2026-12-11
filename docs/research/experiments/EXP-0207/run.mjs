import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import {basename,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {writeFileSync} from 'node:fs';

const [anchor,report]=process.argv.slice(2);
if(!anchor||!report)throw Error('Expected a Playwright package anchor and output report');
const here=fileURLToPath(new URL('.',import.meta.url));
const origin='https://rosse-finite-owner.invalid';
const {chromium}=createRequire(resolve(anchor))('@playwright/test');
const browser=await chromium.launch({channel:'chrome',headless:true,args:[
  '--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist']});
try{
  const page=await browser.newPage();
  await page.route('**/*',async route=>{
    const url=new URL(route.request().url());
    const n=url.pathname==='/'?'index.html':basename(url.pathname);
    const mime={html:'text/html',mjs:'text/javascript',json:'application/json',wgsl:'text/plain',bin:'application/octet-stream'}[n.split('.').at(-1)];
    if(url.origin!==origin||!mime||(url.pathname!=='/'&&url.pathname!=='/'+n))return route.abort();
    return route.fulfill({path:resolve(here,n),contentType:mime});
  });
  const errors=[];
  page.on('pageerror',err=>errors.push(err.message));
  await page.goto(origin+'/',{waitUntil:'load'});
  await page.waitForFunction(()=>typeof window.runFiniteOwner==='function');
  for(const attempt of [0,1]){
    const benchmark=await page.evaluate(()=>window.runFiniteOwner());
    const output=report.replace(/\.json$/,attempt===0?'.json':'.repeat.json');
    writeFileSync(output,JSON.stringify({attempt,...benchmark},null,2)+'\n');
    assert.equal(benchmark.fixtureBefore,benchmark.fixtureAfter);
    assert.deepEqual(benchmark.errors,[]);
    assert.equal(benchmark.stages.length,2);
    assert.deepEqual(benchmark.stages.map(x=>x.rays),[8405,129600]);
    assert.ok(benchmark.stages.every(x=>x.before===x.afterAlternate&&x.before===x.after&&x.rawTimings.length===50));
    assert.deepEqual(errors,[]);
  }
} finally {
  await browser.close();
}
