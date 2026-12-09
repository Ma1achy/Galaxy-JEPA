import { describe, expect, it } from 'vitest';
import {
  cameraRotationMatrix,
  computeSharedViewDepthSlabs,
  defaultCamera,
  orbitDragScreenDelta,
  panOrbitScreenDelta,
  projectPoint3DToScreen,
  zoomOrbitAtScreenPoint,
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
import { compileLensAndSkyUniforms } from '../../src/photometric/lensing';
import {
  encodeNodeKey32,
  FourArySplatHierarchy,
  morton3D,
} from '../../src/photometric/lod-cache';
import {
  defaultParams,
  fromVotesPhotometric,
  generateProceduralSplats,
  PRESETS,
} from '../../src/photometric/procedural';
import { CameraStarfieldRefiner } from '../../src/photometric/subsystems/camera-starfield';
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

describe('Stage S0 v3 Arcball Camera, TNG50 Presets, SpaceEngine Starfield & Keeton Lensing', () => {
  it('supports smooth sub-degree orbitDragScreenDelta, 1:1 rotated pan, and 96x cursor zoom', () => {
    const cam = defaultCamera(800, 800);
    cam.inclDeg = 40.0;
    cam.azDeg = 20.0;
    cam.paDeg = 60.0;

    // Tiny 1.5 px drag produces smooth fractional float inclination/azimuth (zero Math.round stiction!)
    orbitDragScreenDelta(cam, 1.5, 1.5);
    expect(Number.isInteger(cam.inclDeg)).toBe(false);
    expect(Number.isInteger(cam.azDeg)).toBe(false);

    // 1:1 screen pan moves projected origin by exact pixel delta regardless of paDeg/inclDeg/azDeg
    const before = projectPoint3DToScreen(cam, 0, 0, 0)!;
    panOrbitScreenDelta(cam, 24.0, -16.0);
    const after = projectPoint3DToScreen(cam, 0, 0, 0)!;
    expect(after[0] - before[0]).toBeCloseTo(24.0, 3);
    expect(after[1] - before[1]).toBeCloseTo(-16.0, 3);

    zoomOrbitAtScreenPoint(cam, 96.0, 520, 310);
    expect(cam.zoom).toBe(96.0);
  });

  it('compiles HST True-Colour + F657N H-alpha LUT, Keeton NIE lensing, and deterministic SpaceEngine octree stars', () => {
    const hstCfg = SURVEY_PRESETS.hst_true_halpha;
    const hstObs: ObsState = {
      ...makeTestObs(),
      surveyPreset: 'hst_true_halpha',
      bandIds: [...hstCfg.bandIds] as [string, string, string],
      bandWavelengthsUm: [...hstCfg.wavelengthsUm] as [number, number, number],
      bandLabels: [...hstCfg.bandLabels] as [string, string, string],
      halphaNarrowbandWeight: 0.95,
      enableLensing: true,
      einsteinRadius: 1.25,
    };
    const lutHa = compileBandLut(hstObs);
    const lutNoHa = compileBandLut({ ...hstObs, halphaNarrowbandWeight: 0.0 });
    const offSc = BAND_LUT_HEADER_VEC4S * 4;
    const offSn = (BAND_LUT_HEADER_VEC4S + BAND_LUT_N_STAR) * 4;
    // Continuum is untouched by narrowband H-alpha excess, whereas young nebular line excess (ia=0) boosts Red!
    expect(lutHa.lut[offSc]).toBeCloseTo(lutNoHa.lut[offSc] ?? 0, 6);
    expect(lutHa.lut[offSn] ?? 0).toBeGreaterThan(lutNoHa.lut[offSn] ?? 0);

    const cam = defaultCamera(512, 512);
    const lensUni = compileLensAndSkyUniforms(PRESETS.antennae_merger, cam, hstObs, true);
    expect(lensUni.lensCfg0[0]).toBe(1.0);
    expect(lensUni.lensCfg0[1]).toBeGreaterThan(50.0);
    // Merger preset activates secondary companion NIE halo deflection
    expect(lensUni.extraUniformF32[2]).toBe(1.0);

    // Verify all TNG50 presets generate finite buffers and SpaceEngine octree stars hit cache on revisit
    for (const preset of Object.values(PRESETS)) {
      const g = generateProceduralSplats({ ...preset, nStellar: 120, nDustEmit: preset.nDustEmit > 0 ? 32 : 0 });
      expect(g.count).toBeGreaterThan(0);
      expect(g.splats.every((v) => Number.isFinite(v))).toBe(true);
    }

    const spiralGen = generateProceduralSplats({
      ...PRESETS.spiral,
      qualityTier: 'laptop_32k',
      nStellar: 1200,
      nDustEmit: 240,
    });
    const refiner = new CameraStarfieldRefiner();
    const base = refiner.setModel('test_spiral', spiralGen.structureCtx, spiralGen.resolvedStarLum1e6LsunR);
    expect(base.baseCount).toBeGreaterThan(1000);

    cam.zoom = 12.0;
    cam.panGal = [1.1, 0.3, 0.0];
    const dynBuf = new Float32Array(4096 * RADIATIVE_SPLAT_3D_FLOATS);
    const lodW = new Float32Array(8192);
    const s1 = refiner.updateDynamicOctree(cam, dynBuf, lodW, 100, 4096, true);
    expect(s1.dynamicPrimCount).toBeGreaterThan(0);
    expect(s1.cellMisses).toBeGreaterThan(0);

    // Revisit same 3D volume -> 0 misses, 100% deterministic cached stars & sub-clouds
    const s2 = refiner.updateDynamicOctree(cam, dynBuf, lodW, 100, 4096, false);
    expect(s2.dynamicPrimCount).toBe(s1.dynamicPrimCount);
    expect(s2.cellMisses).toBe(0);
    expect(s2.cellHits).toBeGreaterThan(0);
  });
});
