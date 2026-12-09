import { pcg4d } from './rng';
import { STREAM_PHOTO_NOISE } from './streams';

const f = Math.fround;

export const NoiseSaltPhoto = {
  flocc: 1,
  patchy: 2,
  ring: 4,
  dust3d: 16,
} as const;

function u24Unit(u: number): number {
  return f((u >>> 8) * (1 / 16777216));
}

function corner2d(ix: number, iy: number, seed: number, salt: number): number {
  const d = (STREAM_PHOTO_NOISE | ((salt & 0xff) << 8)) >>> 0;
  return u24Unit(pcg4d(ix >>> 0, iy >>> 0, seed >>> 0, d)[0]);
}

export function vnoise2d(xIn: number, yIn: number, seed: number, salt: number): number {
  const x = f(xIn);
  const y = f(yIn);
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const xf = f(x - xi);
  const yf = f(y - yi);
  const u = f(f(xf * xf) * f(3 - f(2 * xf)));
  const v = f(f(yf * yf) * f(3 - f(2 * yf)));
  const ix = xi | 0;
  const iy = yi | 0;
  const a = corner2d(ix, iy, seed, salt);
  const b = corner2d(ix + 1, iy, seed, salt);
  const c = corner2d(ix, iy + 1, seed, salt);
  const d = corner2d(ix + 1, iy + 1, seed, salt);
  const ab = f(a + f((b - a) * u));
  const cd = f(c + f((d - c) * u));
  return f(ab + f((cd - ab) * v));
}

function corner3d(ix: number, iy: number, iz: number, seed: number, salt: number): number {
  const d = (((seed & 0xffff) << 16) | ((salt & 0xff) << 8) | STREAM_PHOTO_NOISE) >>> 0;
  return u24Unit(pcg4d(ix >>> 0, iy >>> 0, iz >>> 0, d)[0]);
}

export function vnoise3d(
  xIn: number,
  yIn: number,
  zIn: number,
  seed: number,
  salt: number,
): number {
  const x = f(xIn);
  const y = f(yIn);
  const z = f(zIn);
  const xi = Math.floor(x);
  const yi = Math.floor(y);
  const zi = Math.floor(z);
  const xf = f(x - xi);
  const yf = f(y - yi);
  const zf = f(z - zi);
  const u = f(f(xf * xf) * f(3 - f(2 * xf)));
  const v = f(f(yf * yf) * f(3 - f(2 * yf)));
  const w = f(f(zf * zf) * f(3 - f(2 * zf)));
  const ix = xi | 0;
  const iy = yi | 0;
  const iz = zi | 0;

  const c000 = corner3d(ix, iy, iz, seed, salt);
  const c100 = corner3d(ix + 1, iy, iz, seed, salt);
  const c010 = corner3d(ix, iy + 1, iz, seed, salt);
  const c110 = corner3d(ix + 1, iy + 1, iz, seed, salt);
  const c001 = corner3d(ix, iy, iz + 1, seed, salt);
  const c101 = corner3d(ix + 1, iy, iz + 1, seed, salt);
  const c011 = corner3d(ix, iy + 1, iz + 1, seed, salt);
  const c111 = corner3d(ix + 1, iy + 1, iz + 1, seed, salt);

  const x00 = f(c000 + f((c100 - c000) * u));
  const x10 = f(c010 + f((c110 - c010) * u));
  const x01 = f(c001 + f((c101 - c001) * u));
  const x11 = f(c011 + f((c111 - c011) * u));
  const y0 = f(x00 + f((x10 - x00) * v));
  const y1 = f(x01 + f((x11 - x01) * v));
  return f(y0 + f((y1 - y0) * w));
}

export function fbm3d(
  xIn: number,
  yIn: number,
  zIn: number,
  seed: number,
  salt: number = NoiseSaltPhoto.dust3d,
  octaves = 3,
): number {
  const x = f(xIn);
  const y = f(yIn);
  const z = f(zIn);
  let acc = f(0);
  let amp = f(0.5714286);
  let freq = f(1.0);
  let norm = f(0);
  for (let o = 0; o < octaves; o++) {
    acc = f(acc + f(amp * vnoise3d(f(x * freq), f(y * freq), f(z * freq), seed, salt + o)));
    norm = f(norm + amp);
    amp = f(amp * f(0.5));
    freq = f(freq * f(2.03));
  }
  return f(acc / Math.max(norm, 1e-6));
}
