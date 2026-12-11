import { describe, expect, it } from 'vitest';
import { f32ToF16Bits, packHalf2x16AsF32 } from '../../src/photometric/types';

describe('CPU binary16 packing', () => {
  it('carries a rounded mantissa into the exponent', () => {
    expect(f32ToF16Bits(0.124999)).toBe(0x3000);
    expect(f32ToF16Bits(1.9999)).toBe(0x4000);
    expect(f32ToF16Bits(-7.99934)).toBe(0xc800);
    const packed = new Float32Array([packHalf2x16AsF32(0.124999, -7.99934)]);
    expect(new Uint32Array(packed.buffer)[0]).toBe(0xc8003000);
  });

  it('rounds normal and subnormal ties to even', () => {
    expect(f32ToF16Bits(1 + 2 ** -11)).toBe(0x3c00);
    expect(f32ToF16Bits(1 + 3 * 2 ** -11)).toBe(0x3c02);
    expect(f32ToF16Bits(2 ** -25)).toBe(0);
    expect(f32ToF16Bits(3 * 2 ** -25)).toBe(2);
    expect(f32ToF16Bits(2 ** -14 - 2 ** -25)).toBe(0x0400);
    expect(f32ToF16Bits(-0)).toBe(0x8000);
  });

  it('distinguishes overflow, infinity, and NaN', () => {
    expect(f32ToF16Bits(65519)).toBe(0x7bff);
    expect(f32ToF16Bits(65520)).toBe(0x7c00);
    expect(f32ToF16Bits(-Infinity)).toBe(0xfc00);
    expect(f32ToF16Bits(NaN) & 0x7fff).toBe(0x7e00);
  });
});
