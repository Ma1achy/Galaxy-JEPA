import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { compileBandLut } from 'pinned-native-spectra';

const input = process.argv[2];
const fixture = JSON.parse(readFileSync(input, 'utf8'));
const obs = {
  ...fixture.pinned.obs,
  bandIds: fixture.bands,
  bandWavelengthsUm: [0.8057, 0.6567, 0.53237],
  presentMode: 2,
};
const { lut, kExt } = compileBandLut(obs);
const rawSha256 = createHash('sha256').update(Buffer.from(lut.buffer)).digest('hex');
const negativeZeros = lut.reduce((count, value) => count + Number(Object.is(value, -0)), 0);
const canonical = Float32Array.from(lut, value => value === 0 ? 0 : value);
const sha256 = createHash('sha256').update(Buffer.from(canonical.buffer)).digest('hex');
process.stdout.write(JSON.stringify({ sha256, rawSha256, negativeZeros, kExt: Array.from(new Float32Array(kExt)), lut: Array.from(canonical) }) + '\n');
