import assert from 'node:assert/strict';
import test from 'node:test';
import { compareArenas } from './compare-arenas.mjs';
import { inputs } from './inputs.mjs';

test('payload and external SHA pins close on all reviewer native spans',()=>{
  const {layout,spans}=inputs();
  assert.equal(layout.nativePairs,33554432);
  assert.deepEqual(spans.map(({tile,start,words})=>[tile,start,start+words.length]),[
    [41,21799,25895],[71,48552,52096],[713,200189,203942],
  ]);
});
test('compares every full-range word including holes and far tail',()=>{
  const a=Uint32Array.of(3,2,5,4,5,6,7,8);
  const s=Uint32Array.of(3,2,8,4,5,2,7,8);
  const spans=[{start:2,words:[8]},{start:5,words:[2]}];
  assert.deepEqual(compareArenas(a,s,a,spans,true),{
    fullWords:8,outsideDifferences:0,wrongSelected:0,revertedDifferences:0,selectedDifferences:2,passed:true,
  });
  assert.equal(compareArenas(a,a,a,spans,false).passed,true);
  const restored=Uint32Array.from(a);
  restored[0]=100;
  s[7]=100;
  s[2]=100;
  const result=compareArenas(a,s,restored,spans,true);
  assert.deepEqual(result,{
    fullWords:8,outsideDifferences:1,wrongSelected:1,revertedDifferences:1,selectedDifferences:2,passed:false,
  });
  assert.throws(()=>compareArenas(a,a,a,[{start:1,words:[2,3]},{start:2,words:[3]}],false));
});
