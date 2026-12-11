import assert from 'node:assert/strict';
import { f32ToF16Bits as control, packHalf2x16AsF32 } from './control.mjs';
import { f32ToF16Bits as proposed } from './proposed.mjs';

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);
const scalar = bits => {
  const exp = (bits >> 10) & 31;
  const mant = bits & 1023;
  return exp ? (1 + mant / 1024) * 2 ** (exp - 15) : mant * 2 ** -24;
};
const failures = { control: 0, proposed: 0 };
let cases = 0;
const check = (value, expected) => {
  cases++;
  if (control(value) !== expected) failures.control++;
  if (proposed(value) !== expected) failures.proposed++;
};
for (let bits = 0; bits < 0x7bff; bits++) {
  const midpoint = (scalar(bits) + scalar(bits + 1)) / 2;
  for (const next of [-1, 0, 1]) {
    f32[0] = midpoint;
    u32[0] += next;
    const expected = next < 0 ? bits : next > 0 ? bits + 1 : (bits + (bits & 1));
    check(f32[0], expected);
    check(-f32[0], expected | 0x8000);
  }
}
for (const [value, expected] of [[-0, 0x8000], [0, 0], [65519, 0x7bff], [65520, 0x7c00], [Infinity, 0x7c00], [-Infinity, 0xfc00], [NaN, 0x7e00]]) check(value, expected);
assert.equal(failures.proposed, 0);
assert.ok(failures.control > 0);
const examples = [0.124999, 0.249999, 1.9999, 1 + 2 ** -11, 2 ** -25].map(input => ({input, control: control(input), proposed: proposed(input)}));
f32[0] = packHalf2x16AsF32(.124999, 0);
assert.equal(u32[0], examples[0].control);
console.log(JSON.stringify({cases, failures, examples}, null, 2));
