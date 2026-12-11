import assert from "node:assert/strict";
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const { WgslReflect } = await import(pathToFileURL(resolve(process.argv[2],
  "node_modules/wgsl_reflect/wgsl_reflect.module.js")));
const candidate = readFileSync(new URL("./overflow-record.wgsl", import.meta.url), "utf8");
const probe = `
@group(0) @binding(0) var<storage, read_write> words: array<vec2<u32>>;
@compute @workgroup_size(1)
fn test_layout() {
  let encoded = pack_overflow_record(8190u, 0x7ffffu, 0xffffu, 1u, 0x7ffffu);
  if (valid_overflow_record(encoded)) {
    words[0] = vec2<u32>(overflow_slot(encoded), overflow_rank(encoded) | (overflow_pool(encoded) << 16u));
  }
}`;
const result = new WgslReflect(candidate + probe);
assert.equal(result.entry.compute[0].name, "test_layout");
assert.equal(result.storage[0].stride, 8);
process.stdout.write(JSON.stringify({ stride_bytes: result.storage[0].stride, wgsl_parse: "passed" }) + "\n");
