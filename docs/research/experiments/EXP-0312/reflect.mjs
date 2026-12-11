import assert from 'node:assert/strict';
import read from 'node:fs';
import { pathToFileURL } from 'node:url';

const [shader, library] = process.argv.slice(2);
const {WgslReflect} = await import(pathToFileURL(library).href);
const reflect = new WgslReflect(read.readFileSync(shader,'utf8'));
const {attributes} = reflect.entry.compute[0];
assert.equal(reflect.entry.compute.length,1);
const group = reflect.getBindGroups();
assert.equal(group.length,1);
assert.deepEqual(group[0].filter(item => item.resourceType === 1).map(item=>item.binding),[1,2,3,4,5,6,7,11]);
assert.deepEqual(group[0].filter(item => item.access === 'read_write').map(item=>item.binding),[5,6]);
assert.equal(group[0][5].stride,16);
assert.equal(group[0][6].stride,64);
assert.equal(group[0][12].size,2176);
const structs = reflect.structs.filter(item => item.name.startsWith('Witness'))
  .map(item=>({name:item.name,bytes:item.size,alignment:item.align,offsets:item.members.map(m=>m.offset)}));
assert.deepEqual(structs,[{name:'WitnessPlan',bytes:2176,alignment:16,offsets:[0,16,32,448]},
                          {name:'WitnessEvent',bytes:64,alignment:16,offsets:[0,16,32,48]}]);
const workgroup = attributes.find(item=>item.name==='workgroup_size');
assert.deepEqual(workgroup.value.map(Number),[16,16,1]);
console.log(JSON.stringify({workgroup:[16,16,1],writableStorageBindings:[5,6],
                            storageBindings:[1,2,3,4,5,6,7,11],structs},null,2));
