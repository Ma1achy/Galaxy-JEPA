/**
 * Upstream provenance: Ma1achy/Rosse main @ b06d21d6f0b946285b2f0af657aa45530b617ca8
 * Pure atlas-free counter-based pcg4d RNG (Jarzynski & Olano 2020).
 * Bit-identical to Python `galaxy_jepa.splats.structs.pcg4d` and `rosse-core/rng.wgsl`.
 */

export type U32x4 = [number, number, number, number];

export function pcg4d(a: number, b: number, c: number, d: number): U32x4 {
  let x = (Math.imul(a, 1664525) + 1013904223) >>> 0;
  let y = (Math.imul(b, 1664525) + 1013904223) >>> 0;
  let z = (Math.imul(c, 1664525) + 1013904223) >>> 0;
  let w = (Math.imul(d, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, w)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  w = (w + Math.imul(y, z)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  z = (z ^ (z >>> 16)) >>> 0;
  w = (w ^ (w >>> 16)) >>> 0;
  x = (x + Math.imul(y, w)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  w = (w + Math.imul(y, z)) >>> 0;
  return [x, y, z, w];
}

export function randU32(seed: number, stream: number, index: number, draw: number): number {
  return pcg4d(seed, stream, index, draw)[0];
}

const INV_2_24 = 1 / 16777216;

export function u32ToUnit(u: number): number {
  return (u >>> 8) * INV_2_24;
}

export function randF32(seed: number, stream: number, index: number, draw: number): number {
  return u32ToUnit(randU32(seed, stream, index, draw));
}
