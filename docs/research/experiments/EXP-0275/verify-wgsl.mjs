import assert from 'node:assert/strict';
import fs from 'node:fs';
import { WgslReflect } from './web/node_modules/wgsl_reflect/wgsl_reflect.module.js';

const dir=new URL('./web/src/shaders/photometric/',import.meta.url);
const type=fs.readFileSync(new URL('splat-types.wgsl',dir),'utf8');
const shader=fs.readFileSync(new URL('inherited-overflow-replay.wgsl',dir),'utf8')
  .replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/m,type);
const spec=new WgslReflect(shader);
const resources=Object.fromEntries(spec.entry.compute.map(e=>[e.name,e.resources.map(r=>r.name).sort()]));
assert.deepEqual(resources.verify_bounds,['expected_bounds','gate','live_bounds','obs']);
assert.deepEqual(resources.verify_census,['caps','counts','cursors','expected_census','gate','obs','offsets']);
assert.deepEqual(resources.save_words,['caps','cursors','entries','gate','live_bounds','offsets','patch','saved_entries']);
assert.deepEqual(resources.write_words,['entries','gate','offsets','patch']);
assert.deepEqual(resources.restore_words,['entries','gate','offsets','patch','saved_entries']);
assert.equal(spec.structs.find(e=>e.name==='PatchWord').size,12);
assert.equal(spec.structs.find(e=>e.name==='GateState').size,8);
assert.equal((shader.match(/entries\s*\[\s*offsets\[e\.tile\]\+e\.index\]\s*=/g)||[]).length,2);
fs.writeFileSync('replay.resolved.wgsl',shader);
console.log(JSON.stringify(resources,null,2));
