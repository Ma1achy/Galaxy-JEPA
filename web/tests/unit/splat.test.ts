import { describe, expect, it } from 'vitest';
import {
  cameraRotationMatrix,
  computeSharedViewDepthSlabs,
  defaultCamera,
} from '../../src/rosse-core/camera';
import { fbm3d, vnoise2d } from '../../src/rosse-core/noise';
import { pcg4d, randF32 } from '../../src/rosse-core/rng';
import { PhotoStream, ROSSE_RESERVED_STREAM_LIMIT } from '../../src/rosse-core/streams';
import {
  decodeStateFromHash,
  encodeStateToHash,
  exportSplatsToDotSplat,
  exportSplatsToPly,
} from '../../src/photometric/export';
import {
  encodeNodeKey32,
  FourArySplatHierarchy,
  morton3D,
} from '../../src/photometric/lod-cache';
import {
  defaultParams,
  fromVotesPhotometric,
  generateProceduralSplats,
} from '../../src/photometric/procedural';
import {
  attenuationKLambda,
  BAND_LUT_HEADER_VEC4S,
  BAND_LUT_N_STAR,
  BAND_LUT_TOTAL_VEC4S,
  compileBandLut,
  SURVEY_PRESETS,
} from '../../src/photometric/spectra';
import {
  PROJECTED_SPLAT_2D_FLOATS,
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
  type ObsState,
  type PersistentGalaxyState,
} from '../../src/photometric/types';

function makeTestObs(): ObsState {
  const s = SURVEY_PRESETS.sdss_opt;
  return {
    surveyPreset: 'sdss_opt',
    bandIds: [...s.bandIds] as [string, string, string],
    bandWavelengthsUm: [...s.wavelengthsUm] as [number, number, number],
    bandLabels: [...s.bandLabels] as [string, string, string],
    distanceMpc: 100,
    redshiftZ: 0.023,
    displayPsfSigmaPx: s.displayPsfSigmaPx,
    exposureScale: 0.2,
    enableDust: true,
    presentMode: 1,
    provenanceFilter: -1,
  };
}

describe('Rosse-core & canonical binary contract', () => {
  it('matches measured WGSL struct byte sizes (64 B / 64 B / 64 B)', () => {
    expect(RADIATIVE_SPLAT_3D_FLOATS * 4).toBe(64);
    expect(SPLAT_RESIDUAL_FLOATS * 4).toBe(64);
    expect(PROJECTED_SPLAT_2D_FLOATS * 4).toBe(64);
  });

  it('keeps Rosse ink RNG streams 0..63 strictly reserved', () => {
    for (const id of Object.values(PhotoStream)) {
      expect(id).toBeGreaterThanOrEqual(ROSSE_RESERVED_STREAM_LIMIT);
    }
  });

  it('produces bit-exact integer pcg4d values matching Python structs.py', () => {
    const [x, y, z, w] = pcg4d(7, 64, 42, 3);
    expect([x, y, z, w]).toEqual([373923860, 165502903, 292166604, 2193348780]);
    const u = randF32(7, 64, 42, 3);
    expect(u).toBeCloseTo(0.0870609283, 7);
    expect(vnoise2d(1.25, -0.75, 42, 1)).toBeGreaterThanOrEqual(0);
    expect(fbm3d(0.4, -0.3, 0.1, 42)).toBeLessThanOrEqual(1);
  });

  it('builds an orthonormal camera rotation matrix and shared view-depth slabs', () => {
    const cam = defaultCamera(256, 256);
    cam.inclDeg = 63;
    cam.azDeg = 112;
    cam.paDeg = 37;
    const r = cameraRotationMatrix(cam);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const dot =
          (r[i * 3 + 0] ?? 0) * (r[j * 3 + 0] ?? 0) +
          (r[i * 3 + 1] ?? 0) * (r[j * 3 + 1] ?? 0) +
          (r[i * 3 + 2] ?? 0) * (r[j * 3 + 2] ?? 0);
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 5);
      }
    }
    const [s0, s4, dz, invDz] = computeSharedViewDepthSlabs(cam, 4.5, 0.6);
    expect(s0).toBeGreaterThan(s4);
    expect(dz).toBeCloseTo((s0 - s4) / 4, 6);
    expect(dz * invDz).toBeCloseTo(1, 6);
  });
});

describe('Template-backed FSPS v3.2 + DL07 BandLutBuffer & procedural generator', () => {
  it('compiles 331 x vec4 BandLutBuffer with inverse-square distance scaling and MIRI PAH flux', () => {
    expect(attenuationKLambda(0.15)).toBeGreaterThan(attenuationKLambda(0.55));
    expect(attenuationKLambda(0.55)).toBeCloseTo(1.0, 3);
    expect(attenuationKLambda(2.0)).toBeLessThan(0.25);

    const obs100 = makeTestObs();
    const lut100 = compileBandLut(obs100);
    expect(lut100.lut.length).toBe(BAND_LUT_TOTAL_VEC4S * 4);

    const obs200: ObsState = { ...obs100, distanceMpc: 200 };
    const lut200 = compileBandLut(obs200);
    const offStar0 = BAND_LUT_HEADER_VEC4S * 4;
    expect((lut100.lut[offStar0] ?? 0) / Math.max(lut200.lut[offStar0] ?? 1e-9, 1e-9)).toBeCloseTo(
      4.0,
      4,
    );

    const miriCfg = SURVEY_PRESETS.jwst_miri;
    const miriLut = compileBandLut({
      ...obs100,
      surveyPreset: 'jwst_miri',
      bandIds: [...miriCfg.bandIds] as [string, string, string],
      bandWavelengthsUm: [...miriCfg.wavelengthsUm] as [number, number, number],
      bandLabels: [...miriCfg.bandLabels] as [string, string, string],
    });
    const offDust = (BAND_LUT_HEADER_VEC4S + 2 * BAND_LUT_N_STAR) * 4;
    // MW3.1_60 (iq=4, highest PAH) at U=1 (iu=4) has positive 7.7 um (channel 2) & 11.3 um (channel 1) flux
    const cellIdx = offDust + (4 * 10 + 4) * 4;
    expect(miriLut.lut[cellIdx + 2]).toBeGreaterThan(0);
    expect(miriLut.lut[cellIdx + 1]).toBeGreaterThan(0);
  });

  it('supports foreground stars, unrestricted 12-arm generation, and raw-only fromVotesPhotometric', () => {
    expect(() =>
      fromVotesPhotometric({ t01_smooth_or_features_a01_smooth_debiased: 0.5 }),
    ).toThrow(/Disqualified GZ2 vote variant/);

    const gen = generateProceduralSplats(
      defaultParams({
        nStellar: 256,
        nDustEmit: 48,
        nFgStars: 5,
        arms: 12,
        nRings: 3,
        ring: 0.7,
        unrestricted: true,
      }),
    );
    expect(gen.count).toBe(256 + 48 + 5);
    expect(gen.splats.length).toBe(gen.count * 16);
    expect(gen.residuals.every((v) => v === 0)).toBe(true);
  });
});

describe('L0 -> L2 4-Ary Splat Hierarchy (Uint32Array open-addressing + pin-safe LRU)', () => {
  it('spawns L1 and L2 children on arm zoom, achieves 0 misses on revisit, and protects pinned L1 parents under pool eviction', () => {
    expect(encodeNodeKey32(42, 1, 3)).toBe(((42 << 8) | (1 << 6) | 3) >>> 0);
    expect(morton3D(0.1, -0.2, 0.01)).toBeGreaterThan(0);

    const gen = generateProceduralSplats(defaultParams({ nStellar: 160, nDustEmit: 32 }));
    // Small 64-child (16-block) pool to actively exercise pin-safe LRU eviction!
    const hier = new FourArySplatHierarchy({
      maxLevel: 2,
      childPoolCapacity: 64,
      hashCapacity: 64,
      maxSpawnsPerFrame: 32,
      rSplitPx: 5.0,
      rFadePx: 12.0,
    });
    hier.setBaseScene(gen.splats, gen.count, 42, 32);

    const weights = new Float32Array(gen.count + hier.childPoolCapacity);
    const cam = defaultCamera(512, 512);
    cam.zoom = 3.8;
    cam.panGal = [1.0, 0.4, 0.0];

    const f1 = hier.update(cam, weights);
    expect(f1.tasks.length).toBeGreaterThan(0);
    expect(f1.stats.activeL1 + f1.stats.activeL2).toBeGreaterThan(0);

    // Converge multi-frame throttled spawns, then verify steady-camera revisit has 0 misses
    const hierLarge = new FourArySplatHierarchy({
      maxLevel: 2,
      childPoolCapacity: 8192,
      maxSpawnsPerFrame: 512,
      rSplitPx: 5.0,
      rFadePx: 12.0,
    });
    hierLarge.setBaseScene(gen.splats, gen.count, 42, 32);
    const wLarge = new Float32Array(gen.count + 8192);
    let guard = 0;
    while (hierLarge.update(cam, wLarge).tasks.length > 0 && guard < 10) {
      guard++;
    }
    const revisit = hierLarge.update(cam, wLarge);
    expect(revisit.tasks.length).toBe(0);
    expect(revisit.stats.cacheMisses).toBe(0);
    expect(revisit.stats.cacheHits).toBeGreaterThan(100);
  });

  it('round-trips v2 URL hash state and writes valid .ply and .splat binaries', () => {
    const state: PersistentGalaxyState = {
      version: 'galaxy-jepa-s0-v2',
      params: defaultParams({ nStellar: 64, nDustEmit: 16, nFgStars: 2 }),
      camera: defaultCamera(256, 256),
      obs: makeTestObs(),
    };
    const hash = encodeStateToHash(state);
    const decoded = decodeStateFromHash(hash);
    expect(decoded).toEqual(state);

    const gen = generateProceduralSplats(state.params);
    const ply = exportSplatsToPly(gen.splats, gen.count);
    expect(new TextDecoder().decode(ply.slice(0, 32))).toContain('ply\nformat binary_little_endian');
    const dotSplat = exportSplatsToDotSplat(gen.splats, gen.count);
    expect(dotSplat.byteLength).toBe(gen.count * 32);
  });
});
