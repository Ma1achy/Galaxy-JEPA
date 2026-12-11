import assert from 'node:assert/strict';
import test from 'node:test';
import { preflight, checkRecords } from './preflight.mjs';

const layout={width:2,height:1,activeSlots:12,nativePairs:8};
const words=(multi=3,cursor=3)=>Uint32Array.of(multi,0,1,0,2|(2<<13),1|(1<<13),cursor,1,0,2);
test('census preserves stock caps and one cursor and distinguishes no-pressure',()=>{
  assert.equal(preflight(layout,words(3,2)).kind,'no-pressure');
  const plan=preflight(layout,words());
  assert.equal(plan.kind,'ready');
  assert.deepEqual(Array.from(plan.markers),[1,0]);
  assert.deepEqual(Array.from(plan.words),[0,3,2,3,0]);
});
test('unsupported and cap cases are dry preflight stops',()=>{
  assert.equal(preflight({...layout,width:65537},words()).kind,'unsupported');
  assert.equal(preflight({...layout,activeSlots:0x80001},words()).kind,'unsupported');
  for(const limits of [{records:2},{tiles:0},{staged:1}]) {
    assert.equal(preflight(layout,words(),limits).kind,'cap-ineligible');
  }
});
test('native mismatch fails closed',()=>{
  const input=words();
  input[9]=1;
  assert.deepEqual(preflight(layout,input),{kind:'invalid',reason:'native-metadata',tile:0});
});
test('packed depth/rank/classes validate and collector flags and duplicates fail closed',()=>{
  const p=preflight(layout,words());
  const bounds=Uint32Array.of(0,0,3+(511<<13),1,0,0,2+(2<<13),1,0,0,4+(12<<13),2);
  const entries=Uint32Array.of(3<<19,511,2<<19|1,2,4<<19|2,65548);
  assert.deepEqual(checkRecords(p,bounds,Uint32Array.of(3,0),entries),
    {kind:'observed',tiles:[{tile:0,records:[[3<<19,511],[(2<<19)|1,2],[(4<<19)|2,65548]]}]});
  assert.equal(checkRecords(p,bounds,Uint32Array.of(4,2),entries).reason,'collector-census');
  entries[4]=entries[0];
  assert.equal(checkRecords(p,bounds,Uint32Array.of(3,0),entries).reason,'duplicate');
});
