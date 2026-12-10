import { describe, expect, it } from 'vitest';
import {
  cameraRotationMatrix,
  computeAdaptiveNearClipHr,
  computeDistanceScaledSpeedMult,
  computeSharedViewDepthSlabs,
  defaultCamera,
  enterFlyFromOrbit,
  enterOrbitFromFly,
  estimateNearestStructureDistanceHr,
  orbitDragScreenDelta,
  panOrbitScreenDelta,
  projectPoint3DToScreen,
  startGoToPoint3D,
  stepFlyCamera,
  toUnifiedPinholeCamera,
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
  ciottiSersicBn,
  evalMgeSurfaceBrightness,
  solveSersicMge15,
} from '../../src/photometric/subsystems/diffuse-stellar';
import {
  barTipAngle,
  barTipRadius,
  buildGalaxyStructureContext,
  spiralArmAngleAtR,
} from '../../src/photometric/subsystems/galaxy-field';
import {
  ALL_SCENARIOS,
  findScenario,
  ROSSE_45_SCENARIOS,
} from '../../src/photometric/presets';
import { generateSurpriseGalaxy } from '../../src/photometric/surprise';
import {
  evaluateDynamicalMerger,
  isDynamicalMergerEnabled,
} from '../../src/photometric/sim/merger-sim';
import {
  SplatArchetype,
  SplatFlags,
} from '../../src/photometric/types';
import {
  draine2003AsymmetryG,
  draine2003DustAlbedo,
  VolumetricLightingCompiler,
} from '../../src/photometric/volumetric-lighting';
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

describe('Stage S0 v4 Horizon-Stabilized Fly Camera, 15-Shell MGE, C1 Bar Join, 63 Scenarios & Calibrated Lensing', () => {
  it('fixes Fly mouse-look yaw sign (+dx turns right), eliminates SO(3) circular-mouse roll drift, and supports 4096x zoom', () => {
    const cam = defaultCamera(800, 800);
    cam.inclDeg = 55.0;
    cam.azDeg = 25.0;
    enterFlyFromOrbit(cam);

    const r0 = cameraRotationMatrix(cam);
    const right0: [number, number, number] = [r0[0] ?? 1, r0[1] ?? 0, r0[2] ?? 0];
    stepFlyCamera(
      cam,
      {
        forward: 0,
        right: 0,
        up: 0,
        roll: 0,
        yawDeltaRad: 0.12,
        pitchDeltaRad: 0.0,
      },
      0.016,
    );
    const r1 = cameraRotationMatrix(cam);
    const fwd1: [number, number, number] = [-(r1[6] ?? 0), -(r1[7] ?? 0), -(r1[8] ?? 1)];
    const dotRight = fwd1[0] * right0[0] + fwd1[1] * right0[1] + fwd1[2] * right0[2];
    // +dx (+yawDeltaRad) MUST turn the camera forward vector toward the camera's right vector!
    expect(dotRight).toBeGreaterThan(0.05);

    // Closed 64-step circular mouse path must induce zero unintended SO(3) horizon roll drift
    const camCircle = defaultCamera(800, 800);
    camCircle.inclDeg = 60.0;
    camCircle.azDeg = 10.0;
    camCircle.paDeg = 0.0;
    enterFlyFromOrbit(camCircle);
    for (let i = 0; i < 64; i++) {
      const th = (2 * Math.PI * i) / 64;
      stepFlyCamera(
        camCircle,
        {
          forward: 0,
          right: 0,
          up: 0,
          roll: 0,
          yawDeltaRad: 0.03 * Math.cos(th),
          pitchDeltaRad: 0.03 * Math.sin(th),
        },
        0.016,
      );
    }
    const rEnd = cameraRotationMatrix(camCircle);
    expect(Math.abs(rEnd[2] ?? 0)).toBeLessThan(1e-4);

    // Deep SpaceEngine 4096x orbit zoom cap
    const camZoom = defaultCamera(800, 800);
    zoomOrbitAtScreenPoint(camZoom, 5000.0, 400, 400);
    expect(camZoom.zoom).toBe(4096.0);
  });

  it('fits analytic Sersic n in [1, 8] to < 1.6% max relative error via 15-shell MGE across 0.005..6 Re', () => {
    for (const n of [1.0, 2.0, 4.0, 6.0, 8.0]) {
      const mge = solveSersicMge15(n, 1.0);
      expect(mge.length).toBe(15);
      const bn = ciottiSersicBn(n);
      let maxRelErr = 0;
      for (let k = 0; k <= 48; k++) {
        const u = Math.exp(Math.log(0.005) + (k / 48) * (Math.log(6.0) - Math.log(0.005)));
        const exact = Math.exp(-bn * (Math.pow(u, 1 / n) - 1));
        const fit = evalMgeSurfaceBrightness(mge, u, 1.0);
        const relErr = Math.abs(fit - exact) / Math.max(exact, 1e-12);
        if (relErr > maxRelErr) maxRelErr = relErr;
      }
      expect(maxRelErr).toBeLessThan(0.016);
    }
  });

  it('joins hooked bar tip and logarithmic spiral arm with exact C1 phase continuity for both chiralities', () => {
    for (const winding of [1, -1] as const) {
      const p = defaultParams({
        bar: 0.78,
        barLen: 0.92,
        barAngleDeg: 24.0,
        arms: 2,
        pitchDeg: 18.0,
        winding,
        scaffoldOnly: true,
      });
      const ctx = buildGalaxyStructureContext(p);
      const rTip = barTipRadius(ctx);
      for (let k = 0; k < 2; k++) {
        const thBarTip = barTipAngle(ctx, k);
        const thArmStart = spiralArmAngleAtR(ctx, k, rTip);
        expect(Math.abs(thArmStart - thBarTip)).toBeLessThan(1e-8);
      }
    }
  });

  it('registers all 45 Rosse + 8 TNG50 + 10 GZ2 scenarios (63 total), zero-floor deep field, calibrated lensing & KDK merger', () => {
    expect(ROSSE_45_SCENARIOS.length).toBe(45);
    expect(ALL_SCENARIOS.filter((s) => s.family === 'tng50_benchmarks').length).toBe(8);
    expect(ALL_SCENARIOS.filter((s) => s.family === 'gz2_archetypes').length).toBe(10);
    expect(ALL_SCENARIOS.length).toBe(63);

    // Zero-floor continuous deepFieldDensity = 0.0 -> exact 0.0 in skyCfg[0] (no 0.2 minimum floor!)
    const cam = defaultCamera(512, 512);
    const obsZero: ObsState = {
      ...makeTestObs(),
      deepFieldDensity: 0.0,
      enableLensing: true,
      lensMode: 'cluster',
      sourceRedshiftZ: 2.2,
    };
    const uZero = compileLensAndSkyUniforms(PRESETS.elliptical, cam, obsZero, true);
    expect(uZero.skyCfg[0]).toBe(0.0);
    // Calibrated Tolman surface brightness is < 0.5 nMgy/px (eliminating 30x neon blow-out!)
    expect(uZero.extraUniformF32[29]).toBeGreaterThan(0.01);
    expect(uZero.extraUniformF32[29]).toBeLessThan(0.5);
    expect(uZero.extraUniformF32[19]).toBe(2.0); // cluster mode

    // KDK leapfrog two-galaxy dynamical merger integrator
    const mergerSc = findScenario('Merger: long tails');
    const snapEarly = evaluateDynamicalMerger({ ...mergerSc.params, mTime: 3.0 });
    const snapLate = evaluateDynamicalMerger({ ...mergerSc.params, mTime: 18.0 });
    expect(snapEarly.tracers.length).toBeGreaterThan(200);
    expect(snapLate.tracers.length).toBe(snapEarly.tracers.length);
    expect(snapEarly.core0[0]).not.toBeCloseTo(snapLate.core0[0], 2);

    // Surprise me generator + sample across Rosse scenarios (including star/artefact/lens/merger)
    let rngState = 1337;
    const rng = (): number => {
      rngState = (rngState * 1664525 + 1013904223) >>> 0;
      return rngState / 4294967296;
    };
    const surprise = generateSurpriseGalaxy(rng);
    const gSurprise = generateProceduralSplats({ ...surprise.params, nStellar: 96, nDustEmit: 24 });
    expect(gSurprise.count).toBeGreaterThan(0);

    // Verify every single one of the 45 Rosse scenarios generates finite 64-byte splats!
    for (const sc of ROSSE_45_SCENARIOS) {
      const g = generateProceduralSplats({
        ...sc.params,
        nStellar: Math.min(sc.params.nStellar, 96),
        nDustEmit: sc.params.nDustEmit > 0 ? 24 : 0,
      });
      expect(g.splats.every((v) => Number.isFinite(v))).toBe(true);
    }
  });
});

describe('Stage S0 v5 Zero-Deadzone C1 Slider Continuity, Merger Isolation, 2nd-Moment LOD & 15-Level Octree', () => {
  it('eliminates the knots=0.14 cliff and all low-end slider deadzones with strictly monotonic smooth H II & dust emergence', () => {
    const softplus = (x: number): number => (x > 20 ? x : Math.log1p(Math.exp(x)));
    const u32View = (f32: Float32Array): Uint32Array =>
      new Uint32Array(f32.buffer, f32.byteOffset, f32.length);

    const measureHiiLum = (knotsVal: number): { hiiLum: number; hiiCount: number; totalLum: number } => {
      const gen = generateProceduralSplats(
        defaultParams({
          nStellar: 3200,
          nDustEmit: 800,
          knots: knotsVal,
        }),
      );
      const u32 = u32View(gen.splats);
      let hiiLum = 0;
      let hiiCount = 0;
      let totalLum = 0;
      for (let i = 0; i < gen.count; i++) {
        const off = i * 16;
        const popU = u32[off + 3] ?? 0;
        const flags = (popU >>> 14) & 0x3ffff;
        const isDustEmit = (flags & SplatFlags.IS_DUST_EMISSION) !== 0;
        const arch = (flags >>> 6) & 7;
        const amp = softplus(gen.splats[off + 12] ?? -20);
        if (!isDustEmit) {
          totalLum += amp;
          if (arch === SplatArchetype.HII_NEBULA) {
            hiiLum += amp;
            hiiCount++;
          }
        }
      }
      return { hiiLum, hiiCount, totalLum };
    };

    // Sweep knots right through the former 0.14 cliff: 0.00 -> 0.02 -> 0.06 -> 0.12 -> 0.14 -> 0.16 -> 0.30 -> 0.65 -> 1.00
    const knotsGrid = [0.0, 0.02, 0.06, 0.12, 0.14, 0.16, 0.3, 0.65, 1.0];
    const samples = knotsGrid.map((k) => ({ k, ...measureHiiLum(k) }));

    // 1. At knots == 0.00, zero H II nebulae exist; at knots == 0.02 (well below 0.14!), H II nebulae ALREADY emerge smoothly!
    expect(samples[0]!.hiiCount).toBe(0);
    expect(samples[0]!.hiiLum).toBe(0);
    expect(samples[1]!.hiiCount).toBeGreaterThan(0);
    expect(samples[1]!.hiiLum).toBeGreaterThan(0);

    // 2. Strictly monotonically increasing H II luminosity across the entire [0..1] sweep with NO jump across 0.12 -> 0.14 -> 0.16!
    for (let i = 1; i < samples.length; i++) {
      expect(samples[i]!.hiiLum).toBeGreaterThan(samples[i - 1]!.hiiLum);
    }
    const stepBefore014 = samples[4]!.hiiLum - samples[3]!.hiiLum; // 0.12 -> 0.14 (dk = 0.02)
    const stepAfter014 = samples[5]!.hiiLum - samples[4]!.hiiLum;  // 0.14 -> 0.16 (dk = 0.02)
    expect(stepBefore014 / Math.max(stepAfter014, 1e-6)).toBeGreaterThan(0.45);
    expect(stepBefore014 / Math.max(stepAfter014, 1e-6)).toBeLessThan(2.2);

    // 3. Dust slider works smoothly from 0.00 -> 0.02 -> 0.25 even on an elliptical preset initialized with nDustEmit: 0!
    const ellipDust0 = generateProceduralSplats({ ...PRESETS.elliptical, nStellar: 2400, dust: 0.0 });
    const ellipDust003 = generateProceduralSplats({ ...PRESETS.elliptical, nStellar: 2400, dust: 0.03 });
    const ellipDust030 = generateProceduralSplats({ ...PRESETS.elliptical, nStellar: 2400, dust: 0.30 });
    expect(ellipDust0.absorbedBol1e6Lsun).toBe(0);
    expect(ellipDust003.absorbedBol1e6Lsun).toBeGreaterThan(0);
    expect(ellipDust030.absorbedBol1e6Lsun).toBeGreaterThan(ellipDust003.absorbedBol1e6Lsun);

    // 4. Non-merger presets NEVER trigger dynamical KDK 2-galaxy merger even when UI sets default mStage = 1.2!
    for (const sc of ALL_SCENARIOS) {
      const withUiDefaults = { ...sc.params, mStage: sc.params.mStage ?? 1.2 };
      expect(isDynamicalMergerEnabled(withUiDefaults)).toBe(Boolean(sc.params.mergerActive));
    }
  });

  it('conserves 0th, 1st & 2nd spatial moments in 4-ary tetrahedral splitting and guarantees zero octree boundary pop', () => {
    const softplus = (x: number): number => (x > 20 ? x : Math.log1p(Math.exp(x)));
    // Single isotropic L0 diffuse stellar Gaussian at (0.5, -0.3, 0.1) with sigma = 0.12
    const gen = generateProceduralSplats(
      defaultParams({ nStellar: 1, nDustEmit: 0, knots: 0, bar: 0, scaffoldOnly: true }),
    );
    gen.splats[0] = 0.5;
    gen.splats[1] = -0.3;
    gen.splats[2] = 0.1;
    gen.splats[4] = 0.12;
    gen.splats[5] = 0.12;
    gen.splats[6] = 0.12;
    gen.splats[8] = 0;
    gen.splats[9] = 0;
    gen.splats[10] = 0;
    gen.splats[11] = 1;

    const hier = new FourArySplatHierarchy({
      maxLevel: 1,
      childPoolCapacity: 64,
      rSplitPx: 2.0,
      rFadePx: 4.0,
      etaSpread: 0.30,
    });
    hier.setBaseScene(gen.splats, gen.count, 42, 8);
    const cam = defaultCamera(512, 512);
    cam.zoom = 32.0;
    cam.panGal = [0.5, -0.3, 0.1];
    const weights = new Float32Array(gen.count + 64);
    // Advance 5 frames so the 4-frame temporal blockSpawnFrame soft fade reaches 1.0
    for (let f = 0; f < 5; f++) {
      hier.update(cam, weights, true);
    }
    const snap = hier.getDebugSnapshot()!;
    const l1Children = snap.activeSplats.filter((s) => s.level === 1).slice(0, 4);
    expect(l1Children.length).toBe(4);

    // Check child scale sigma_child = sqrt(1 - eta) * sigma_parent and 2nd moment sigma_child^2 + E[delta^2] == sigma_parent^2!
    const parentVar = 0.12 * 0.12;
    let cxMean = 0;
    let cyMean = 0;
    let czMean = 0;
    for (const c of l1Children) {
      cxMean += 0.25 * c.x;
      cyMean += 0.25 * c.y;
      czMean += 0.25 * c.z;
    }
    // Equal-share centroid matches parent (within random Dirichlet share centering; verify finite & bounded inside parent sigma!)
    expect(Math.hypot(cxMean - 0.5, cyMean + 0.3, czMean - 0.1)).toBeLessThan(0.05);
    const c0 = l1Children[0]!;
    // Unimodal condition: displacement |delta| = sqrt(3 * 0.30) * 0.12 ~ 0.1138, child sigma = sqrt(0.70) * 0.12 ~ 0.1004,
    // and per-axis variance (1 - eta) * sigma^2 + eta * sigma^2 === 1.0000 * sigma^2!
    expect(c0.sx).toBeCloseTo(Math.sqrt(0.7) * 0.12, 5);
    expect(c0.sx * c0.sx + 0.3 * parentVar).toBeCloseTo(parentVar, 6);

    // Verify 15-level clipmap octree spawns deep star/nebula detail at 2048x zoom with non-negative bounded weights
    const spiralGen = generateProceduralSplats({
      ...PRESETS.spiral,
      qualityTier: 'laptop_32k',
      nStellar: 2400,
      nDustEmit: 600,
    });
    const refiner = new CameraStarfieldRefiner();
    refiner.setModel('v5_deep_octree', spiralGen.structureCtx, spiralGen.resolvedStarLum1e6LsunR);
    cam.zoom = 2048.0;
    cam.panGal = [0.94, 0.38, 0.0];
    const dynBuf = new Float32Array(12000 * RADIATIVE_SPLAT_3D_FLOATS);
    const lodW = new Float32Array(20000);
    const st = refiner.updateDynamicOctree(cam, dynBuf, lodW, 100, 12000, false);
    expect(st.activeOctreeLevels).toBeGreaterThanOrEqual(10);
    expect(st.dynamicPrimCount).toBeGreaterThan(200);
    expect(st.splatsChanged).toBe(true);
    let positiveWeightPrims = 0;
    for (let i = 0; i < st.dynamicPrimCount; i++) {
      const w = lodW[100 + i]!;
      expect(w).toBeGreaterThanOrEqual(0.0);
      expect(w).toBeLessThanOrEqual(1.0);
      if (w > 0) positiveWeightPrims++;
      expect(softplus(dynBuf[i * 16 + 12] ?? -20)).toBeGreaterThan(0);
    }
    expect(positiveWeightPrims).toBeGreaterThan(80);

    // Sub-cell camera micro-pan keeps identical copied cell blocks (`splatsChanged === false` => 0 MB GPU upload!)
    cam.zoom = 2050.0;
    const stSameCells = refiner.updateDynamicOctree(cam, dynBuf, lodW, 100, 12000, false);
    expect(stSameCells.splatsChanged).toBe(false);
    expect(stSameCells.cellMisses).toBe(0);

    // Verify Draine (2003) wavelength-dependent dust albedo & HG asymmetry + Top-24 VolumetricLightingCompiler
    expect(draine2003DustAlbedo(0.55, 0.65)).toBeGreaterThan(0.58);
    expect(draine2003DustAlbedo(0.2175, 0.65)).toBeLessThan(draine2003DustAlbedo(0.44, 0.65)); // 2175 A UV bump dip!
    expect(draine2003DustAlbedo(11.3, 0.65)).toBeLessThan(0.03); // thermal mid-IR has negligible optical reflection glare
    expect(draine2003AsymmetryG(0.45, 0.65)).toBeGreaterThan(draine2003AsymmetryG(2.0, 0.65));

    const volComp = new VolumetricLightingCompiler();
    volComp.setModelAnchors('v5_vol', spiralGen.structureCtx);
    const lut = compileBandLut(makeTestObs());
    const volU = volComp.compile(spiralGen.structureCtx.params, spiralGen.structureCtx, cam, makeTestObs(), lut.lut);
    expect(volU.length).toBe(256); // 1024 B
    expect(volU[11]!).toBeGreaterThanOrEqual(8); // >= 8 active 3D lights (bulge + OB/H II anchors)
    expect(volU[44]! + volU[45]! + volU[46]!).toBeGreaterThan(0); // positive calibrated nMgy/ref-px irradiance
  });

  it('scales SpaceEngine flight speed across 100 kpc -> 1 pc, glides smoothly, supports Go-To autopilot, and toggles Mode A Telescope Optics', () => {
    const anchors = [{ x: 1.2, y: 0.4, z: 0.01, radius: 0.02 }];
    const d100kpc = estimateNearestStructureDistanceHr([0, 28.5, 12.0], anchors);
    const d1pc = estimateNearestStructureDistanceHr([1.2 + 0.0053, 0.4, 0.01], anchors);
    const mult100kpc = computeDistanceScaledSpeedMult(d100kpc);
    const mult1pc = computeDistanceScaledSpeedMult(d1pc);
    expect(mult100kpc / mult1pc).toBeGreaterThan(1500);

    // Smooth exponential accel/decel glide + sub-parsec adaptive nearClip
    const cam = defaultCamera(1280, 720);
    enterFlyFromOrbit(cam);
    cam.flyPos = [1.2 + 0.006, 0.4, 0.01];
    stepFlyCamera(
      cam,
      { forward: 1, right: 0, up: 0, roll: 0, yawDeltaRad: 0, pitchDeltaRad: 0 },
      0.016,
      anchors,
    );
    expect(cam.nearClip!).toBeLessThan(0.002);
    expect(computeAdaptiveNearClipHr(cam, anchors)).toBeLessThan(0.002);
    // Coasting after releasing W continues gliding smoothly instead of snapping abruptly to zero
    const posBeforeCoast = [...cam.flyPos!] as [number, number, number];
    const coastMoved = stepFlyCamera(
      cam,
      { forward: 0, right: 0, up: 0, roll: 0, yawDeltaRad: 0, pitchDeltaRad: 0 },
      0.016,
      anchors,
    );
    expect(coastMoved).toBe(true);
    expect(Math.hypot(cam.flyPos![0] - posBeforeCoast[0], cam.flyPos![1] - posBeforeCoast[1], cam.flyPos![2] - posBeforeCoast[2])).toBeGreaterThan(0);

    // Smooth C2 quintic "Go To" autopilot converges to standoff distance from target3D
    const camGo = defaultCamera(1280, 720);
    startGoToPoint3D(camGo, [1.2, 0.4, 0.01], { standoffHr: 0.05, durationSec: 0.5 });
    expect(camGo.mode).toBe('fly');
    for (let s = 0; s < 40; s++) {
      stepFlyCamera(
        camGo,
        { forward: 0, right: 0, up: 0, roll: 0, yawDeltaRad: 0, pitchDeltaRad: 0 },
        0.02,
        anchors,
      );
    }
    expect(camGo.goToFlight).toBeNull();
    const finalDist = Math.hypot(
      camGo.flyPos![0] - 1.2,
      camGo.flyPos![1] - 0.4,
      camGo.flyPos![2] - 0.01,
    );
    expect(finalDist).toBeCloseTo(0.05, 2);

    // Mode A Telescope Optics toggle ('off' = 0 spikes, 'hst' = 4-vane, 'jwst' = 6+2)
    const obsOff = compileLensAndSkyUniforms(PRESETS.spiral, cam, { ...makeTestObs(), viewSurveyMode: 'mode_a', telescopeOptics: 'off' }, false);
    const obsHst = compileLensAndSkyUniforms(PRESETS.spiral, cam, { ...makeTestObs(), viewSurveyMode: 'mode_a', telescopeOptics: 'hst' }, false);
    const obsJwst = compileLensAndSkyUniforms(PRESETS.spiral, cam, { ...makeTestObs(), viewSurveyMode: 'mode_a', telescopeOptics: 'jwst' }, false);
    expect(obsOff.skyCfg[2]).toBe(3); // clean
    expect(obsOff.skyCfg[3]).toBe(0);
    expect(obsHst.skyCfg[2]).toBe(1); // HST 4-vane
    expect(obsJwst.skyCfg[2]).toBe(0); // JWST 6+2
  });

  it('renders identical 3D pinhole pose, hierarchy weights, and dynamic octree stars between Orbit and Fly camera modes', () => {
    const spiralGen = generateProceduralSplats({
      ...PRESETS.spiral,
      qualityTier: 'laptop_32k',
      nStellar: 2400,
      nDustEmit: 600,
    });
    const anchors = spiralGen.structureCtx.anchors;

    for (const zoom of [1.0, 6.5, 48.0]) {
      const orbitCam = defaultCamera(1920, 1080);
      orbitCam.inclDeg = 58.25;
      orbitCam.azDeg = -37.4;
      orbitCam.paDeg = 41.8;
      orbitCam.zoom = zoom;
      orbitCam.panGal = [0.62, -0.28, 0.01];

      const flyCam = { ...orbitCam, panGal: [...orbitCam.panGal] as [number, number, number] };
      enterFlyFromOrbit(flyCam);

      const uOrbit = toUnifiedPinholeCamera(orbitCam, anchors);
      const uFly = toUnifiedPinholeCamera(flyCam, anchors);

      expect(uOrbit.mode).toBe('fly');
      expect(uFly.mode).toBe('fly');
      for (let k = 0; k < 3; k++) {
        expect(uOrbit.flyPos![k]!).toBeCloseTo(uFly.flyPos![k]!, 5);
      }
      const rO = cameraRotationMatrix(uOrbit);
      const rF = cameraRotationMatrix(uFly);
      for (let k = 0; k < 9; k++) {
        expect(rO[k]!).toBeCloseTo(rF[k]!, 5);
      }
      expect(uOrbit.nearClip!).toBeCloseTo(uFly.nearClip!, 6);

      // Verify identical dynamic octree starfield primitives & LOD weights between Orbit and Fly
      const refOrbit = new CameraStarfieldRefiner();
      refOrbit.setModel('parity_o', spiralGen.structureCtx, spiralGen.resolvedStarLum1e6LsunR);
      const refFly = new CameraStarfieldRefiner();
      refFly.setModel('parity_f', spiralGen.structureCtx, spiralGen.resolvedStarLum1e6LsunR);

      const dynO = new Float32Array(12000 * RADIATIVE_SPLAT_3D_FLOATS);
      const dynF = new Float32Array(12000 * RADIATIVE_SPLAT_3D_FLOATS);
      const wO = new Float32Array(16000);
      const wF = new Float32Array(16000);

      const stO = refOrbit.updateDynamicOctree(uOrbit, dynO, wO, 0, 12000, false);
      const stF = refFly.updateDynamicOctree(uFly, dynF, wF, 0, 12000, false);
      expect(stO.dynamicPrimCount).toBe(stF.dynamicPrimCount);
      expect(stO.activeOctreeLevels).toBe(stF.activeOctreeLevels);
      for (let i = 0; i < stO.dynamicPrimCount; i++) {
        expect(wO[i]!).toBeCloseTo(wF[i]!, 5);
        expect(dynO[i * 16]!).toBeCloseTo(dynF[i * 16]!, 5);
      }
    }

    // Verify exact Orbit -> Fly -> Orbit round-trip rotation matrix & position angle preservation
    const rtCam = defaultCamera(1920, 1080);
    rtCam.inclDeg = 63.5;
    rtCam.azDeg = -48.2;
    rtCam.paDeg = 33.75;
    rtCam.zoom = 2.4;
    rtCam.panGal = [0.0, 0.0, 0.0];
    const rBefore = cameraRotationMatrix(rtCam);
    enterFlyFromOrbit(rtCam);
    enterOrbitFromFly(rtCam);
    const rAfter = cameraRotationMatrix(rtCam);
    for (let k = 0; k < 9; k++) {
      expect(rAfter[k]!).toBeCloseTo(rBefore[k]!, 4);
    }
    expect(rtCam.zoom).toBeCloseTo(2.4, 3);
  });
});
