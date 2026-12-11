import { describe, expect, it } from 'vitest';
import { generateProceduralSplats, PRESETS } from '../../src/photometric/procedural';
import { parseSceneConditioning } from '../../src/photometric/scene-conditioning';

describe('versioned scene conditioning', () => {
  it('preserves a seeded scene for a no-op and replays a mock model edit deterministically', () => {
    const base = { ...PRESETS.spiral, nStellar: 800, nDustEmit: 200 };
    const original = generateProceduralSplats(base).splats;
    const unchanged = parseSceneConditioning({ version: 1, intrinsic: {} });
    expect(generateProceduralSplats({ ...base, ...unchanged }).splats).toEqual(original);

    const patch = parseSceneConditioning(JSON.parse('{"version":1,"intrinsic":{"arms":4,"dust":0.6}}'));
    const params = { ...base, ...patch };
    expect(params.seed).toBe(base.seed);
    expect(params.arms).toBe(4);
    const modified = generateProceduralSplats(params).splats;
    expect(modified).not.toEqual(original);
    expect(generateProceduralSplats(params).splats).toEqual(modified);
  });

  it.each([
    null,
    { version: 2, intrinsic: {} },
    { version: 1, intrinsic: { seed: 10 } },
    { version: 1, intrinsic: { inclinationDeg: 80 } },
    { version: 1, intrinsic: { arms: 4.5 } },
    { version: 1, intrinsic: { arms: 12 } },
    { version: 1, intrinsic: { dust: NaN } },
    { version: 1, intrinsic: { thick: 0.8 } },
    { version: 1, intrinsic: { arms: '4' } },
    { version: 1, intrinsic: { intrinsicLum1e6LsunR: Number.MAX_VALUE } },
    Object.create({ version: 1, intrinsic: {} }),
    { version: 1, intrinsic: Object.create({ arms: 4 }) },
  ])('rejects invalid or nonintrinsic controls %j', (input) => {
    expect(() => parseSceneConditioning(input)).toThrow();
  });
});
