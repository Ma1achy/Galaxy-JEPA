import assert from 'node:assert/strict';
import fs from 'node:fs';
import { WgslReflect } from './web/node_modules/wgsl_reflect/wgsl_reflect.module.js';
const dir=new URL('./web/src/shaders/photometric/',import.meta.url);
const types=fs.readFileSync(new URL('splat-types.wgsl',dir),'utf8');
const shader=fs.readFileSync(new URL('inherited-overflow-replay.wgsl',dir),'utf8')
  .replace(/^\/\/\s*#import\s+\.\/splat-types\.wgsl\s*$/m,types);
const spec=new WgslReflect(shader);
const bindings=Object.fromEntries(spec.entry.compute.map(e=>[e.name,e.resources.map(r=>r.name).sort()]));
assert.deepEqual(bindings.verify_inputs,['expected_inputs','gate','lod_words','lut_words','macro_words','observation_words','residual_words']);
assert.deepEqual(bindings.verify_bounds,['expected_bounds','gate','live_bounds','obs']);
assert.deepEqual(bindings.verify_census,['caps','counts','cursors','expected_census','gate','obs','offsets']);
assert.deepEqual(bindings.save_words,['caps','cursors','entries','gate','live_bounds','offsets','replacement_words','saved_entries']);
assert.deepEqual(bindings.write_words,['entries','gate','offsets','replacement_words']);
assert.deepEqual(bindings.restore_words,['entries','gate','offsets','replacement_words','saved_entries']);
console.log(JSON.stringify(bindings,null,2));
fs.writeFileSync('replay.resolved.wgsl',shader);
