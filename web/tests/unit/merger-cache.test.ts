import { createHash } from 'node:crypto';
import { describe, expect, it, vi } from 'vitest';
import { findScenario } from '../../src/photometric/presets';
import type { ProceduralGalaxyParams } from '../../src/photometric/types';

async function evaluatePair(a: ProceduralGalaxyParams, b: ProceduralGalaxyParams) {
  vi.resetModules();
  const { evaluateDynamicalMerger } = await import('../../src/photometric/sim/merger-sim');
  return [a, b].map((params) => createHash('sha256')
    .update(JSON.stringify(evaluateDynamicalMerger(params))).digest('hex'));
}

describe('Merger simulation cache identity', () => {
  const preset = findScenario('antennae_merger').params;

  it.each([
    { dimension: 'nearby mass ratios', first: { mergerMassRatio: 0.7501 }, second: { mergerMassRatio: 0.7504 } },
    { dimension: 'distinct progenitor bulges', first: { bulge: 0.24 }, second: { bulge: 0.43 } },
  ])('keeps $dimension independent of cache warmup order', async ({ first, second }) => {
    const a = { ...preset, ...first };
    const b = { ...preset, ...second };
    const [aCold, bWarm] = await evaluatePair(a, b);
    const [bCold, aWarm] = await evaluatePair(b, a);

    expect(aCold).not.toBe(bCold);
    expect(aWarm).toBe(aCold);
    expect(bWarm).toBe(bCold);
  }, 30_000);
});
