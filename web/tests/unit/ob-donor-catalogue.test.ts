import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { SCENARIO_BY_ID } from '../../src/photometric/presets';
import { generateProceduralSplats } from '../../src/photometric/procedural';
import { packHalf2x16AsU32 } from '../../src/photometric/types';
import {
  buildCanonicalObDonorCatalogue,
  type OfflineDonorRequest,
} from '../../tools/ob-donor-catalogue';

const digest = (values: ArrayBufferView) => createHash('sha256')
  .update(new Uint8Array(values.buffer, values.byteOffset, values.byteLength))
  .digest('hex');

describe('offline canonical OB donor catalogue', () => {
  it.each(['spiral', 'barred', 'flocculent'] as const)(
    'captures %s without changing packed generation',
    (presetId) => {
      const catalogue = buildCanonicalObDonorCatalogue({ presetId });
      const { canonicalParams, canonicalSceneKey, donors } = catalogue;
      const control = generateProceduralSplats(canonicalParams);
      const captured = generateProceduralSplats(canonicalParams, { obRootDonorSceneRevision: canonicalSceneKey });
      expect(control).not.toHaveProperty('obRootDonors');
      expect(digest(captured.splats)).toBe(digest(control.splats));
      expect(digest(captured.residuals)).toBe(digest(control.residuals));
      expect(captured.obRootDonors).toEqual(donors);
      expect(donors.length).toBeGreaterThan(0);
      const record = donors[0]!;
      const words = new Uint32Array(captured.splats.buffer);
      expect(words[record.macroIndex * 16 + 13]).toBe(packHalf2x16AsU32(record.logAgeYr, record.logZSolar));
      expect(words[record.macroIndex * 16 + 15]).toBe(80000 + record.id.candidateIndex);
      expect(record.id.sceneRevision).toBe(canonicalSceneKey);
    },
  );

  it('normalizes default values and changes identity when full physical allocation changes', () => {
    const standard = buildCanonicalObDonorCatalogue({ presetId: 'spiral' });
    const restated = buildCanonicalObDonorCatalogue({
      sourceBudget: 'desktop_96k', model: { enableCameraStars: true, seed: 628 }, presetId: 'spiral',
    });
    expect(restated).toEqual(standard);
    const smaller = buildCanonicalObDonorCatalogue({ presetId: 'spiral', sourceBudget: 'laptop_32k' });
    expect(smaller.canonicalSceneKey).not.toBe(standard.canonicalSceneKey);
    expect(smaller.canonicalParams.nStellar).toBe(4600);
    expect(smaller.donors.length).toBeLessThan(standard.donors.length);
    const differentLuminosity = buildCanonicalObDonorCatalogue({
      presetId: 'spiral', model: { intrinsicLum1e6LsunR: 22500 },
    });
    expect(differentLuminosity.canonicalSceneKey).not.toBe(standard.canonicalSceneKey);
    expect(differentLuminosity.donors[0]?.luminosity1e6LsunR).not.toBe(standard.donors[0]?.luminosity1e6LsunR);
  });

  it('excludes presentation directives from identity', () => {
    const preset = SCENARIO_BY_ID.get('spiral')!;
    const previous = { ...preset.params };
    const standard = buildCanonicalObDonorCatalogue({ presetId: 'spiral' });
    try {
      preset.params.photometricLit = !previous.photometricLit;
      const viewChange = buildCanonicalObDonorCatalogue({ presetId: 'spiral' });
      expect(viewChange.canonicalSceneKey).toBe(standard.canonicalSceneKey);
      expect(viewChange.donors).toEqual(standard.donors);
      preset.params.unrestricted = !previous.unrestricted;
      expect(buildCanonicalObDonorCatalogue({ presetId: 'spiral' }).canonicalSceneKey).not.toBe(standard.canonicalSceneKey);
    } finally {
      preset.params.photometricLit = previous.photometricLit;
      preset.params.unrestricted = previous.unrestricted;
    }
  });

  it.each([
    { presetId: 'antennae_merger', model: { mStage: 2.3501 } },
    { presetId: 'antennae_merger', model: { mStage: 2.3504 } },
    { presetId: 'spiral', model: { mTime: 11.65 } },
    { presetId: 'spiral', model: { nStellar: 3200, nDustEmit: 1600 } },
    { presetId: 'spiral', sourceBudget: 'scrub' },
    { presetId: 'spiral', sceneRevision: 'caller-chosen' },
    { presetId: 'spiral', camera: { zoom: 14 } },
  ])('rejects out-of-contract or transient input %j', (recipe) => {
    expect(() => buildCanonicalObDonorCatalogue(recipe as unknown as OfflineDonorRequest)).toThrow();
  });
});
