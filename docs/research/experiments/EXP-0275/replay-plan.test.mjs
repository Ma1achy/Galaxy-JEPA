import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { prepareReplay } from './replay-plan.mjs';

const here = process.argv[1] ? path.dirname(process.argv[1]) : '.';
const d = process.env.ROSSE_0275_ELIGIBLE ?? '/tmp/rosse-exp0269.eZ006p/capture';
const source = JSON.parse(fs.readFileSync(path.join(d,'manifest.json')));
const distribution = JSON.parse(fs.readFileSync(path.join(here,'distributions.json')));
const fixture = source.captures[0];
const sha=b=>createHash('sha256').update(b).digest('hex');
function read(f) {
  const b=fs.readFileSync(path.join(d,f.file));
  assert.equal(sha(b),f.sha256);
  return new Uint32Array(Uint8Array.from(b).buffer);
}
const metadata=read(fixture.metadata), bounds=read(fixture.bounds), records=read(fixture.records);
const counts=Uint32Array.from(fixture.observerCounts);
const run=()=>prepareReplay(fixture.layout,metadata,bounds,counts,records,4038);
test('held winner payload independently matches all physical slot choices and common caps',()=>{
  const result=run();
  assert.equal(result.kind,'ready');
  let start=0;
  for(const [i, descriptor] of fixture.descriptors.entries()) {
    assert.equal(descriptor.tile,distribution.tiles[i].tile);
    const omitted=new Set(distribution.tiles[i].candidate4038_omitted.map(r=>r[0]));
    const all=records.subarray(descriptor.first*2,(descriptor.first+descriptor.cursor)*2);
    const expected=Array.from(all).filter((v,j)=>j%2===0&&!omitted.has(v)).sort((a,b)=>a-b);
    assert.equal(expected.length,descriptor.capacity);
    for(let j=0;j<expected.length;j++) {
      assert.deepEqual(Array.from(result.payload.subarray(start,start+3)),[descriptor.tile,j,expected[j]]);
      start+=3;
    }
  }
  assert.equal(start,result.payload.length);
  if(process.env.ROSSE_0275_PLAN_OUT) {
    const bytes=Buffer.from(result.payload.buffer);
    fs.writeFileSync(process.env.ROSSE_0275_PLAN_OUT,bytes);
    console.log(sha(bytes),bytes.length);
  }
});
test('full native archive input is order-independent within each held cursor',()=>{
  const permuted=new Uint32Array(records.length);
  for(const d of fixture.descriptors) {
    for(let i=0;i<d.cursor;i++) {
      const from=2*(d.first+d.cursor-1-i);
      permuted.set(records.subarray(from,from+2),2*(d.first+i));
    }
  }
  const a=run();
  const b=prepareReplay(fixture.layout,metadata,bounds,counts,permuted,4038);
  assert.deepEqual(a,b);
});
test('partial or duplicated eligible exchange produces no staged replacement',()=>{
  const incomplete=prepareReplay(fixture.layout,metadata,bounds,counts,records.subarray(0,-2),4038);
  assert.deepEqual(incomplete,{kind:'invalid',reason:'output-size'});
  const repeated=new Uint32Array(records);
  repeated.set(repeated.subarray(0,2),2);
  const duplicate=prepareReplay(fixture.layout,metadata,bounds,counts,repeated,4038);
  assert.equal(duplicate.kind,'invalid');
  assert.equal(duplicate.reason,'duplicate');
  assert.equal(duplicate.payload,undefined);
});
