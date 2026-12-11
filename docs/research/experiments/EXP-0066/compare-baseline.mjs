import assert from 'node:assert/strict';
import fs from 'node:fs';
import { resolve } from 'node:path';

const [reference, candidate, output] = process.argv.slice(2);
if (!output) throw new Error('Usage: node compare-baseline.mjs BASELINE_CAPTURE CANDIDATE_CAPTURE OUTPUT.json');
const read = root => JSON.parse(fs.readFileSync(resolve(root, 'summary.json'),'utf8'));
const old = read(reference);
const updated = read(candidate);
assert.deepEqual(old.setup.params, updated.setup.params);
const results = updated.reports.map(row => {
  const former = old.reports.find(value => value.name === row.name);
  const a = fs.readFileSync(resolve(reference,former.captures.defaultRaster.filename));
  const b = fs.readFileSync(resolve(candidate,row.captures.defaultRaster.filename));
  let total = 0, error = 0;
  for (let i = 0; i < a.length; i += 4) {
    const x = a.readFloatLE(i), y = b.readFloatLE(i);
    total += Math.abs(x);
    error += Math.abs(x - y);
  }
  return {
    view: row.name, restoredBaselineExact: a.equals(b), relativeL1: error / total,
    baselineSHA: former.captures.defaultRaster.sha256, candidateSHA: row.captures.defaultRaster.sha256,
  };
});
fs.writeFileSync(output, JSON.stringify(results, null, 2) + '\n');
assert(results.every(row => row.restoredBaselineExact));
