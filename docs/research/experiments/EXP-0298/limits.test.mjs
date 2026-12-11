import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { checkLimits } from './limits.mjs';
const g=JSON.parse(fs.readFileSync(new URL('./prospective.json',import.meta.url)));
const native=33554432;
const valid={maxTextureDimension2D:8192,maxBufferSize:268435456,
  maxStorageBufferBindingSize:134217728,maxComputeWorkgroupsPerDimension:65535};
test('actual enough for same full extent, worst count and private packed crop',()=>{
  const state=checkLimits(g,valid,native);
  assert.equal(state.supported,true);
  assert.equal(state.requirements.maxTextureDimension2D,1344);
  assert.equal(state.requirements.maxComputeWorkgroupsPerDimension,7056);
});
test('reject below viewport, full tile arena or dispatch limits',()=>{
  for(const [key,n] of [['maxTextureDimension2D',1343],['maxBufferSize',100],
      ['maxStorageBufferBindingSize',100],['maxComputeWorkgroupsPerDimension',7055]]) {
    const out=checkLimits(g,{...valid,[key]:n},native);
    assert.equal(out.supported,false);
    assert.equal(out.failed[0].key,key);
  }
  const out=checkLimits(g,valid,g.selection.worst_screen_tile_words-1);
  assert.equal(out.supported,false);
  assert.ok(out.failed.some(v=>v.key==='nativePairs'));
});
