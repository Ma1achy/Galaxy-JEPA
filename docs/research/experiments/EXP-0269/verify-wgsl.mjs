import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root=path.dirname(fileURLToPath(import.meta.url));
const reflectPath=new URL('./web/node_modules/wgsl_reflect/wgsl_reflect.module.js',import.meta.url);
const { WgslReflect }=await import(reflectPath);
const shaderDir=path.join(root,'web/src/shaders/photometric');
export function resolveShader(file) {
  const abs=path.join(shaderDir,file);
  return fs.readFileSync(abs,'utf8').replace(/^\/\/\s*#import\s+\.\/(\S+)\s*$/gm,(_m,filename)=>resolveShader(filename));
}
const scatter=resolveShader('tile-prefix-scatter.wgsl');
const collector=resolveShader('inherited-overflow-observer.wgsl');
const stock=new WgslReflect(scatter);
const obs=new WgslReflect(collector);
const entry=obs.entry.compute.find(e=>e.name==='observe_eligible');
assert.deepEqual(entry.resources.map(r=>r.name).sort(),
  ['counts','descriptor_index','eligible','obs','pressure','tile_bounds']);
assert.deepEqual(obs.storage.filter(r=>r.access==='read_write').map(r=>r.name).sort(),['counts','eligible']);
assert.equal(obs.structs.find(v=>v.name==='PressureTile').size,20);
assert.deepEqual(stock.entry.compute.find(e=>e.name==='scatter_tiles').resources.map(r=>r.name).sort(),
  ['obs','tile_bounds','tile_caps','tile_counts','tile_cursors','tile_entries','tile_offsets']);
fs.writeFileSync(path.join(root,'observer.resolved.wgsl'),collector);
console.log('Resolved WGSL collector binds only private writable counters and records. Stock binding identities unchanged.');
