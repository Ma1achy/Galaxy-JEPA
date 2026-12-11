import {
  fromVotesPhotometricFull,
  GZ2_PEAK_VOTE_ARCHETYPES,
} from './from-votes-photometric';
import { PRESETS as CORE_PRESETS, type CorePresetId } from './procedural';
import { MERGER_DEFAULT_MTIME } from './sim/merger-sim';
import { tierBudgets } from './subsystems/galaxy-field';
import type { ObsState, ProceduralGalaxyParams, QualityTierId } from './types';

export type ScenarioFamilyId =
  | 'rosse_galaxies'
  | 'rosse_mergers'
  | 'rosse_lenses'
  | 'rosse_layered'
  | 'rosse_stars_artefacts'
  | 'rosse_creative'
  | 'tng50_benchmarks'
  | 'gz2_archetypes';

export interface GalaxyScenarioSpec {
  id: string;
  /** Exact canonical Rosse preset name (for all 45 Ma1achy/Rosse scenarios) or TNG50/GZ2 title. */
  rosseName?: string;
  family: ScenarioFamilyId;
  label: string;
  params: ProceduralGalaxyParams;
  camera: {
    inclDeg: number;
    azDeg: number;
    paDeg: number;
    zoom: number;
  };
  obsPatch?: Partial<ObsState>;
}

const DEF_TIER: QualityTierId = 'desktop_96k';
const DEF_BUDGET = tierBudgets(DEF_TIER);

function baseGal(overrides: Partial<ProceduralGalaxyParams> = {}): ProceduralGalaxyParams {
  return {
    ...structuredClone(CORE_PRESETS.spiral),
    qualityTier: DEF_TIER,
    nStellar: DEF_BUDGET.nStellarMacro,
    nDustEmit:
      overrides.dust !== undefined && overrides.dust <= 0.01
        ? 0
        : (overrides.nDustEmit ?? DEF_BUDGET.nDustMacro),
    ...overrides,
  };
}

function baseEllip(overrides: Partial<ProceduralGalaxyParams> = {}): ProceduralGalaxyParams {
  return baseGal({
    ...structuredClone(CORE_PRESETS.elliptical),
    bulge: 0.94,
    bulgeSize: 0.62,
    bulgeFlat: 0.84,
    sersicN: 4.0,
    arms: 0,
    armStrength: 0,
    bar: 0,
    ring: 0,
    dust: 0,
    nDustEmit: 0,
    knots: 0,
    halo: 0.16,
    gcSwarm: 0.72,
    sbfStrength: 0.55,
    ...overrides,
  });
}

function baseMerger(overrides: Partial<ProceduralGalaxyParams> = {}): ProceduralGalaxyParams {
  return baseGal({
    mergerActive: true,
    mTime: MERGER_DEFAULT_MTIME,
    mergerMassRatio: 0.85,
    mPeri: 1.15,
    mStage: 2.0,
    mSpin1: 20,
    mSpin2: 45,
    mTilt: 22,
    mEcc: 1.0,
    mFriction: 0.35,
    mType1: 'spiral',
    mType2: 'spiral',
    mArms1: 2,
    mArms2: 2,
    mBar1: 0,
    mBar2: 0,
    dust: 0.84,
    knots: 0.9,
    intrinsicLum1e6LsunR: 30000,
    ...overrides,
  });
}

function cleanObsPatch(overrides: Partial<ObsState> = {}): Partial<ObsState> {
  return {
    enableLensing: false,
    lensMode: 'single',
    lensLock: true,
    artefactMode: 'none',
    starRings: 0.0,
    ccdBleed: 0.0,
    ...overrides,
  };
}

/**
 * All 45 `Ma1achy/Rosse` scenarios (preserving Rosse's exact 45 scenario titles across 6 families),
 * plus 7 IllustrisTNG astrophysical benchmarks and 10 Peak-Vote GZ2 Atlas archetypes (62 total!).
 */
const BUILTIN_SCENARIOS: readonly GalaxyScenarioSpec[] = [
  // =========================================================================
  // Family 1: Ma1achy/Rosse — Galaxies (11 presets)
  // =========================================================================
  {
    id: 'spiral',
    rosseName: 'Grand design',
    family: 'rosse_galaxies',
    label: 'Rosse · Grand design (M51 / NGC 628)',
    params: baseGal({ seed: 628, arms: 2, pitchDeg: 17.5, armStrength: 0.86, dust: 0.74, knots: 0.84 }),
    camera: { inclDeg: 26, azDeg: 18, paDeg: 0, zoom: 1.15 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'barred',
    rosseName: 'Barred spiral',
    family: 'rosse_galaxies',
    label: 'Rosse · Barred spiral (NGC 1300 C1 Shocks)',
    params: baseGal({
      ...structuredClone(CORE_PRESETS.barred),
      seed: 1300,
      bar: 0.92,
      barLen: 1.18,
      ring: 0.42,
      ringR: 1.24,
      bpPseudobulge: 0.65,
    }),
    camera: { inclDeg: 34, azDeg: 42, paDeg: 0, zoom: 1.14 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'flocculent',
    rosseName: 'Flocculent',
    family: 'rosse_galaxies',
    label: 'Rosse · Flocculent (NGC 4414)',
    params: baseGal({
      ...structuredClone(CORE_PRESETS.flocculent),
      seed: 4414,
      arms: 5,
      pitchDeg: 25,
      armWidth: 0.44,
      flocc: 0.88,
      armStrength: 0.58,
      bulge: 0.14,
    }),
    camera: { inclDeg: 32, azDeg: 28, paDeg: 0, zoom: 1.16 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_hand_drawn_arms',
    rosseName: 'Hand-drawn arms',
    family: 'rosse_galaxies',
    label: 'Rosse · Hand-drawn arms (3-Arm Crisp Filament Spiral)',
    params: baseGal({
      seed: 5457,
      arms: 3,
      pitchDeg: 14,
      armStrength: 0.9,
      armWidth: 0.22,
      flocc: 0.14,
      vary: 0.72,
      dust: 0.78,
      knots: 0.58,
    }),
    camera: { inclDeg: 28, azDeg: 24, paDeg: 15, zoom: 1.14 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_tightly_wound',
    rosseName: 'Tightly wound',
    family: 'rosse_galaxies',
    label: 'Rosse · Tightly wound (3-Arm Sa, 9° Pitch)',
    params: baseGal({
      seed: 488,
      arms: 3,
      pitchDeg: 9.0,
      armWidth: 0.24,
      armStrength: 0.78,
      bulge: 0.34,
      bulgeSize: 0.34,
      sersicN: 2.9,
      dust: 0.58,
      knots: 0.48,
    }),
    camera: { inclDeg: 30, azDeg: 16, paDeg: 0, zoom: 1.14 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_loose_open_arms',
    rosseName: 'Loose, open arms',
    family: 'rosse_galaxies',
    label: 'Rosse · Loose, open arms (Late Sc/Sd, 36° Pitch)',
    params: baseGal({
      seed: 300,
      arms: 2,
      pitchDeg: 36,
      armWidth: 0.3,
      armStrength: 0.84,
      bulge: 0.06,
      bulgeSize: 0.18,
      sersicN: 1.3,
      dust: 0.66,
      knots: 0.88,
    }),
    camera: { inclDeg: 26, azDeg: 12, paDeg: 22, zoom: 1.08 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_ringed',
    rosseName: 'Ringed',
    family: 'rosse_galaxies',
    label: 'Rosse · Ringed (Inner + Outer R1/R2 OLR Rings)',
    params: baseGal({
      seed: 1291,
      arms: 0,
      armStrength: 0.0,
      ring: 0.92,
      ringR: 1.28,
      bar: 0.68,
      barLen: 1.08,
      bulge: 0.32,
      bulgeSize: 0.3,
      sersicN: 2.7,
      dust: 0.38,
      knots: 0.52,
    }),
    camera: { inclDeg: 24, azDeg: 20, paDeg: 0, zoom: 1.04 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_disc_no_arms',
    rosseName: 'Disc, no arms',
    family: 'rosse_galaxies',
    label: 'Rosse · Disc, no arms (Smooth Lenticular S0)',
    params: baseGal({
      seed: 5866,
      arms: 0,
      armStrength: 0.0,
      bulge: 0.44,
      bulgeSize: 0.38,
      sersicN: 3.1,
      halo: 0.12,
      dust: 0.14,
      nDustEmit: Math.round(DEF_BUDGET.nDustMacro * 0.25),
      knots: 0.04,
      quenchRadius: 3.5,
    }),
    camera: { inclDeg: 48, azDeg: 20, paDeg: 12, zoom: 1.15 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'elliptical',
    rosseName: 'Smooth, round',
    family: 'rosse_galaxies',
    label: 'Rosse · Smooth, round (15-Shell MGE E0/E1 + GCs)',
    params: baseEllip({
      seed: 87,
      bulgeSize: 0.18,
      bulgeFlat: 0.94,
      prolate: false,
      sersicN: 4.0,
      halo: 0.0,
      gcSwarm: 0.85,
      sbfStrength: 0.6,
    }),
    camera: { inclDeg: 22, azDeg: 12, paDeg: 0, zoom: 0.76 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_cigar_shaped',
    rosseName: 'Cigar-shaped',
    family: 'rosse_galaxies',
    label: 'Rosse · Cigar-shaped (Prolate E6/E7 Spindle)',
    params: baseEllip({
      seed: 3115,
      bulgeFlat: 0.36,
      prolate: true,
      boxyA4: 0.035,
      isophoteTwistDeg: 8,
      sersicN: 3.8,
      halo: 0.1,
      gcSwarm: 0.5,
      sbfStrength: 0.55,
    }),
    camera: { inclDeg: 86, azDeg: 8, paDeg: 24, zoom: 1.12 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'edge_on',
    rosseName: 'Edge-on with dust',
    family: 'rosse_galaxies',
    label: 'Rosse · Edge-on with dust (NGC 891 / 4565)',
    params: baseGal({
      ...structuredClone(CORE_PRESETS.edge_on),
      seed: 891,
      thick: 0.085,
      dust: 1.08,
      bpPseudobulge: 0.72,
      warpStrength: 0.38,
    }),
    camera: { inclDeg: 87.5, azDeg: 22, paDeg: 0, zoom: 1.24 },
    obsPatch: cleanObsPatch(),
  },

  // =========================================================================
  // Family 2: Ma1achy/Rosse — Dynamical Self-Consistent N-Body + Lagrangian Mergers (9 presets)
  // =========================================================================
  {
    id: 'rosse_merger_mice',
    rosseName: 'Merger: the Mice',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: the Mice (NGC 4676 Straight Tails)',
    params: baseMerger({
      seed: 4676,
      mergerMassRatio: 0.92,
      mPeri: 1.05,
      mStage: 2.35,
      mSpin1: 14,
      mSpin2: 22,
      mNode1Deg: 12,
      mNode2Deg: 168,
      mTilt: 12,
      mEcc: 1.0,
      mFriction: 0.30,
    }),
    camera: { inclDeg: 74, azDeg: 16, paDeg: 108, zoom: 0.94 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'antennae_merger',
    rosseName: 'Merger: long tails',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: long tails (Antennae NGC 4038/39)',
    params: baseMerger({
      seed: 4038,
      mergerMassRatio: 0.96,
      mPeri: 1.05,
      mStage: 3.55,
      mSpin1: 38,
      mSpin2: 44,
      mNode1Deg: -32,
      mNode2Deg: 148,
      mTilt: 16,
      mEcc: 0.98,
      mFriction: 0.36,
    }),
    camera: { inclDeg: 26, azDeg: 14, paDeg: 28, zoom: 0.88 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_minor',
    rosseName: 'Merger: minor, a stream',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: minor, a stream (1:6 Bound Satellite Bridge & Stream)',
    params: baseMerger({
      seed: 5194,
      mergerMassRatio: 0.18,
      mPeri: 1.02,
      mStage: 2.15,
      mSpin1: 18,
      mSpin2: 32,
      mNode1Deg: -20,
      mNode2Deg: 140,
      mTilt: 22,
      mEcc: 0.64,
      mFriction: 0.42,
    }),
    camera: { inclDeg: 28, azDeg: 15, paDeg: 10, zoom: 0.96 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_spiral_elliptical',
    rosseName: 'Merger: spiral meets elliptical',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: spiral meets elliptical (Mixed Encounter)',
    params: baseMerger({
      seed: 7252,
      mergerMassRatio: 0.72,
      mPeri: 1.02,
      mStage: 2.25,
      mSpin1: 20,
      mSpin2: 40,
      mNode1Deg: -24,
      mNode2Deg: 145,
      mType1: 'spiral',
      mArms1: 2,
      mType2: 'elliptical',
      mTilt: 20,
      mEcc: 0.94,
      mFriction: 0.38,
    }),
    camera: { inclDeg: 34, azDeg: 22, paDeg: 18, zoom: 0.94 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_dry',
    rosseName: 'Merger: dry (two ellipticals)',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: dry (Two Red Ellipticals, Zero Gas)',
    params: baseMerger({
      seed: 6166,
      mergerMassRatio: 0.82,
      mPeri: 0.92,
      mStage: 2.45,
      mType1: 'elliptical',
      mType2: 'elliptical',
      mFriction: 0.48,
      mTilt: 30,
      mEcc: 0.92,
      dust: 0,
      nDustEmit: 0,
      knots: 0,
      bulge: 0.9,
      gcSwarm: 0.75,
    }),
    camera: { inclDeg: 38, azDeg: 18, paDeg: 25, zoom: 0.98 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_polar',
    rosseName: 'Merger: polar collision',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: polar collision (85° Orthogonal Plunge)',
    params: baseMerger({
      seed: 2685,
      mergerMassRatio: 0.55,
      mPeri: 0.96,
      mStage: 2.05,
      mSpin1: 12,
      mSpin2: 86,
      mNode1Deg: 0,
      mNode2Deg: 90,
      mArms1: 2,
      mTilt: 78,
      mEcc: 0.94,
      mFriction: 0.36,
    }),
    camera: { inclDeg: 40, azDeg: 28, paDeg: 15, zoom: 0.92 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_three_arm',
    rosseName: 'Merger: three-armed pair',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: three-armed pair (Barred + m=3 Pair)',
    params: baseMerger({
      seed: 5426,
      mergerMassRatio: 0.9,
      mPeri: 1.15,
      mStage: 2.0,
      mSpin1: 22,
      mSpin2: 36,
      mNode1Deg: -18,
      mNode2Deg: 162,
      mArms1: 3,
      mArms2: 3,
      mBar1: 1,
      mEcc: 0.96,
      mFriction: 0.34,
    }),
    camera: { inclDeg: 32, azDeg: 20, paDeg: 30, zoom: 0.94 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_merger_coalescing',
    rosseName: 'Merger: coalescing',
    family: 'rosse_mergers',
    label: 'Rosse · Merger: coalescing (NGC 7252 Remnant + Dual Tidal Loops)',
    params: baseMerger({
      seed: 3921,
      mergerMassRatio: 0.84,
      mPeri: 0.95,
      mStage: 5.65,
      mSpin1: 24,
      mSpin2: 34,
      mNode1Deg: -26,
      mNode2Deg: 154,
      mTilt: 18,
      mEcc: 0.94,
      mFriction: 0.68,
    }),
    camera: { inclDeg: 34, azDeg: 24, paDeg: 55, zoom: 0.92 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_sketches_torn_apart',
    rosseName: 'Sketches, torn apart',
    family: 'rosse_mergers',
    label: 'Rosse · Sketches, torn apart (Violent Tidal Shredding)',
    params: baseMerger({
      seed: 2207,
      mergerMassRatio: 0.92,
      mPeri: 0.92,
      mStage: 3.15,
      mSpin1: 18,
      mSpin2: 28,
      mNode1Deg: -22,
      mNode2Deg: 158,
      mTilt: 16,
      mEcc: 0.96,
      mFriction: 0.38,
      clumpVdi: 0.55,
    }),
    camera: { inclDeg: 30, azDeg: 14, paDeg: 88, zoom: 0.90 },
    obsPatch: cleanObsPatch(),
  },

  // =========================================================================
  // Family 3: Ma1achy/Rosse — Strong Gravitational Lenses (7 presets)
  // =========================================================================
  {
    id: 'einstein_lens',
    rosseName: 'Lens: Einstein ring',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: Einstein ring (Cosmic Horseshoe / SLACS)',
    params: baseEllip({ seed: 757, bulgeFlat: 0.85, sersicN: 4.0, bulgeSize: 0.58 }),
    camera: { inclDeg: 35, azDeg: 10, paDeg: 0, zoom: 1.12 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'single',
      einsteinRadius: 1.55,
      lensAxisRatioQ: 0.86,
      lensCoreRadius: 0.004,
      shearGamma: 0.02,
      enableLensedSource: true,
      sourceOffsetX: 0.008,
      sourceOffsetY: 0.005,
      sourceScale: 0.14,
      sourceRedshiftZ: 1.85,
    }),
  },
  {
    id: 'rosse_lens_einstein_cross',
    rosseName: 'Lens: Einstein cross (quasar)',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: Einstein cross (Q2237+0305 Quasar + Fermat Delay)',
    params: baseEllip({ seed: 2237, bulgeFlat: 0.72, sersicN: 4.0, bulgeSize: 0.54, mTime: 10.0 }),
    camera: { inclDeg: 42, azDeg: 15, paDeg: 18, zoom: 1.18 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'quasar_cross',
      einsteinRadius: 1.48,
      lensAxisRatioQ: 0.7,
      lensCoreRadius: 0.003,
      shearGamma: 0.032,
      enableLensedSource: true,
      sourceOffsetX: 0.022,
      sourceOffsetY: 0.018,
      sourceScale: 0.1,
      sourceRedshiftZ: 1.69,
    }),
  },
  {
    id: 'rosse_lens_cluster',
    rosseName: 'Lens: galaxy cluster',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: galaxy cluster (SMACS 0723 Multi-Halo Arcs)',
    params: baseEllip({
      seed: 723,
      bulgeFlat: 0.74,
      sersicN: 5.0,
      bulgeSize: 0.72,
      coreBreak: 0.35,
      halo: 0.3,
      gcSwarm: 0.95,
    }),
    camera: { inclDeg: 38, azDeg: 12, paDeg: 10, zoom: 0.94 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'cluster',
      einsteinRadius: 1.42,
      lensAxisRatioQ: 0.74,
      lensCoreRadius: 0.012,
      shearGamma: 0.035,
      enableLensedSource: true,
      sourceOffsetX: 0.04,
      sourceOffsetY: -0.02,
      sourceScale: 0.16,
      sourceRedshiftZ: 2.25,
      deepFieldDensity: 0.95,
    }),
  },
  {
    id: 'rosse_lens_double_ring',
    rosseName: 'Lens: double Einstein ring',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: double Einstein ring (SDSS J0946+1006)',
    params: baseEllip({ seed: 946, bulgeFlat: 0.9, sersicN: 4.0, bulgeSize: 0.56 }),
    camera: { inclDeg: 28, azDeg: 14, paDeg: 0, zoom: 1.12 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'double_ring',
      einsteinRadius: 1.52,
      lensAxisRatioQ: 0.9,
      lensCoreRadius: 0.004,
      shearGamma: 0.012,
      enableLensedSource: true,
      sourceOffsetX: 0.01,
      sourceOffsetY: 0.006,
      sourceScale: 0.12,
      sourceRedshiftZ: 2.04,
    }),
  },
  {
    id: 'rosse_lens_giant_arc',
    rosseName: 'Lens: giant arc',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: giant arc (Cusp Caustic Tangential Arc)',
    params: baseEllip({ seed: 370, bulgeFlat: 0.75, sersicN: 4.1, bulgeSize: 0.58 }),
    camera: { inclDeg: 38, azDeg: 16, paDeg: 8, zoom: 1.08 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'single',
      einsteinRadius: 1.72,
      lensAxisRatioQ: 0.74,
      lensCoreRadius: 0.005,
      shearGamma: 0.052,
      enableLensedSource: true,
      sourceOffsetX: 0.11,
      sourceOffsetY: 0.18,
      sourceScale: 0.15,
      sourceRedshiftZ: 1.95,
    }),
  },
  {
    id: 'rosse_lens_quad',
    rosseName: 'Lens: a quad',
    family: 'rosse_lenses',
    label: 'Rosse · Lens: a quad (4-Image Fold/Cusp Configuration)',
    params: baseEllip({ seed: 1115, bulgeFlat: 0.68, sersicN: 4.0, bulgeSize: 0.52 }),
    camera: { inclDeg: 44, azDeg: 18, paDeg: 12, zoom: 1.16 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'single',
      einsteinRadius: 1.56,
      lensAxisRatioQ: 0.65,
      lensCoreRadius: 0.003,
      shearGamma: 0.052,
      shearPhiDeg: 10,
      enableLensedSource: true,
      sourceOffsetX: 0.038,
      sourceOffsetY: 0.026,
      sourceScale: 0.072,
      sourceRedshiftZ: 1.78,
    }),
  },
  {
    id: 'rosse_sketch_lensed',
    rosseName: 'A sketch, lensed',
    family: 'rosse_lenses',
    label: 'Rosse · A sketch, lensed (Wide Grand-Design Spiral Lensed)',
    params: baseEllip({ seed: 1520, bulgeFlat: 0.8, sersicN: 4.0, bulgeSize: 0.54 }),
    camera: { inclDeg: 36, azDeg: 14, paDeg: 0, zoom: 1.08 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'single',
      einsteinRadius: 1.45,
      lensAxisRatioQ: 0.8,
      lensCoreRadius: 0.004,
      shearGamma: 0.05,
      enableLensedSource: true,
      sourceOffsetX: 0.18,
      sourceOffsetY: 0.22,
      sourceScale: 0.34,
      sourceRedshiftZ: 1.42,
    }),
  },

  // =========================================================================
  // Family 4: Ma1achy/Rosse — Layered Multi-Plane Scenes (5 presets)
  // =========================================================================
  {
    id: 'rosse_layered_star_beside',
    rosseName: 'Layered: spiral beside a bright star',
    family: 'rosse_layered',
    label: 'Rosse · Layered: spiral beside a bright star (NGC 1097 + MW Star)',
    params: baseGal({
      seed: 1097,
      arms: 2,
      pitchDeg: 16,
      armStrength: 0.82,
      bar: 0,
      ovStar: 0.88,
      ovStarDist: 1.75,
      ovStarAngleDeg: 35,
    }),
    camera: { inclDeg: 35, azDeg: 18, paDeg: 0, zoom: 1.04 },
    obsPatch: cleanObsPatch({ spikeStrength: 1.05 }),
  },
  {
    id: 'rosse_layered_barred_trail',
    rosseName: 'Layered: barred spiral, satellite trail',
    family: 'rosse_layered',
    label: 'Rosse · Layered: barred spiral, satellite trail',
    params: baseGal({
      seed: 1365,
      arms: 2,
      pitchDeg: 20,
      bar: 0.84,
      barLen: 1.12,
      bpPseudobulge: 0.55,
    }),
    camera: { inclDeg: 30, azDeg: 24, paDeg: 10, zoom: 1.12 },
    obsPatch: cleanObsPatch({ artefactMode: 'trail' }),
  },
  {
    id: 'rosse_layered_edge_star',
    rosseName: 'Layered: edge-on, star on top',
    family: 'rosse_layered',
    label: 'Rosse · Layered: edge-on, star on top',
    params: baseGal({
      seed: 4565,
      arms: 2,
      bulge: 0.28,
      thick: 0.09,
      dust: 0.96,
      ovStar: 0.72,
      ovStarDist: 0.38,
      ovStarAngleDeg: 120,
    }),
    camera: { inclDeg: 86, azDeg: 18, paDeg: 0, zoom: 1.2 },
    obsPatch: cleanObsPatch({ spikeStrength: 1.05, starRings: 0.3 }),
  },
  {
    id: 'rosse_layered_lensed_merger',
    rosseName: 'Layered: lensed merger',
    family: 'rosse_layered',
    label: 'Rosse · Layered: lensed merger (Bimodal Two-Halo Lens)',
    params: baseMerger({
      seed: 2936,
      mType1: 'spiral',
      mType2: 'elliptical',
      mergerMassRatio: 0.75,
      mStage: 1.5,
      mPeri: 1.05,
    }),
    camera: { inclDeg: 36, azDeg: 16, paDeg: 20, zoom: 0.92 },
    obsPatch: cleanObsPatch({
      enableLensing: true,
      lensMode: 'single',
      einsteinRadius: 1.22,
      lensAxisRatioQ: 0.8,
      enableLensedSource: true,
      sourceOffsetX: 0.04,
      sourceOffsetY: 0.03,
      sourceScale: 0.14,
    }),
  },
  {
    id: 'rosse_layered_ring_ghost',
    rosseName: 'Layered: ringed galaxy, ghost reflection',
    family: 'rosse_layered',
    label: 'Rosse · Layered: ringed galaxy, ghost reflection',
    params: baseGal({
      seed: 4736,
      arms: 2,
      ring: 0.76,
      ringR: 1.38,
      bar: 0.42,
      barLen: 0.95,
    }),
    camera: { inclDeg: 25, azDeg: 15, paDeg: 0, zoom: 1.08 },
    obsPatch: cleanObsPatch({ artefactMode: 'ghost', spikeStrength: 0.95 }),
  },

  // =========================================================================
  // Family 5: Ma1achy/Rosse — Stars & Detector Artefacts (5 presets)
  // =========================================================================
  {
    id: 'rosse_star_bright',
    rosseName: 'Star: bright, with spikes',
    family: 'rosse_stars_artefacts',
    label: 'Rosse · Star: bright, with spikes (PSF + Pupil Rings + Bleed)',
    params: baseGal({
      seed: 101,
      subjectMode: 'star',
      starSubjectBright: 1.05,
      nDustEmit: 0,
    }),
    camera: { inclDeg: 25, azDeg: 0, paDeg: 0, zoom: 1.0 },
    obsPatch: cleanObsPatch({
      spikeStrength: 1.35,
      starRings: 0.75,
      ccdBleed: 0.72,
      deepFieldDensity: 0.45,
    }),
  },
  {
    id: 'rosse_star_faint',
    rosseName: 'Star: faint',
    family: 'rosse_stars_artefacts',
    label: 'Rosse · Star: faint (Unsaturated Field PSF Reference)',
    params: baseGal({
      seed: 102,
      subjectMode: 'star',
      starSubjectBright: 0.24,
      nDustEmit: 0,
    }),
    camera: { inclDeg: 25, azDeg: 0, paDeg: 0, zoom: 1.0 },
    obsPatch: cleanObsPatch({
      spikeStrength: 0.45,
      starRings: 0.1,
      ccdBleed: 0.0,
      deepFieldDensity: 0.55,
    }),
  },
  {
    id: 'rosse_artefact_trail',
    rosseName: 'Artefact: satellite trail',
    family: 'rosse_stars_artefacts',
    label: 'Rosse · Artefact: satellite trail (LEO Glinting Streak)',
    params: baseGal({ seed: 201, subjectMode: 'artefact', nDustEmit: 0 }),
    camera: { inclDeg: 25, azDeg: 0, paDeg: 0, zoom: 1.0 },
    obsPatch: cleanObsPatch({ artefactMode: 'trail', deepFieldDensity: 0.55 }),
  },
  {
    id: 'rosse_artefact_ghost',
    rosseName: 'Artefact: ghost reflection',
    family: 'rosse_stars_artefacts',
    label: 'Rosse · Artefact: ghost reflection (Dichroic Pupil Annulus)',
    params: baseGal({ seed: 202, subjectMode: 'artefact', nDustEmit: 0 }),
    camera: { inclDeg: 25, azDeg: 0, paDeg: 0, zoom: 1.0 },
    obsPatch: cleanObsPatch({ artefactMode: 'ghost', deepFieldDensity: 0.45 }),
  },
  {
    id: 'rosse_artefact_cosmic',
    rosseName: 'Artefact: cosmic rays',
    family: 'rosse_stars_artefacts',
    label: 'Rosse · Artefact: cosmic rays (CCD Muon & Ion Tracks)',
    params: baseGal({ seed: 203, subjectMode: 'artefact', nDustEmit: 0 }),
    camera: { inclDeg: 25, azDeg: 0, paDeg: 0, zoom: 1.0 },
    obsPatch: cleanObsPatch({ artefactMode: 'cosmic', deepFieldDensity: 0.5 }),
  },

  // =========================================================================
  // Family 6: Ma1achy/Rosse — Creative & Peculiar Astrophysics (8 presets)
  // =========================================================================
  {
    id: 'rosse_deep_field',
    rosseName: 'Deep field',
    family: 'rosse_creative',
    label: 'Rosse · Deep field (cD Cluster Anchor + Rich 3D HUDF/JWST Field)',
    params: baseEllip({ seed: 10000, bulgeFlat: 0.82, sersicN: 4.2, bulgeSize: 0.48, halo: 0.24 }),
    camera: { inclDeg: 35, azDeg: 18, paDeg: 0, zoom: 0.86 },
    obsPatch: cleanObsPatch({ deepFieldDensity: 1.55 }),
  },
  {
    id: 'rosse_radio_jet',
    rosseName: 'Radio jet',
    family: 'rosse_creative',
    label: 'Rosse · Radio jet (M87 Relativistic Synchrotron Jet + Knots)',
    params: baseEllip({
      seed: 4486,
      bulgeFlat: 0.9,
      sersicN: 4.3,
      bulgeSize: 0.62,
      coreBreak: 0.25,
      jetStrength: 1.0,
      jetTiltDeg: 24,
      agnStrength: 0.42,
      gcSwarm: 0.92,
    }),
    camera: { inclDeg: 64, azDeg: 22, paDeg: 18, zoom: 0.98 },
    obsPatch: cleanObsPatch({ deepFieldDensity: 0.35 }),
  },
  {
    id: 'rosse_stellar_streams',
    rosseName: 'Stellar streams',
    family: 'rosse_creative',
    label: 'Rosse · Stellar streams (Dual 3D Küpper Tidal Halo Ribbons)',
    params: baseEllip({
      seed: 5907,
      bulgeFlat: 0.84,
      sersicN: 3.6,
      bulgeSize: 0.52,
      streamStrength: 1.0,
      streamCount: 2,
      gcSwarm: 0.6,
    }),
    camera: { inclDeg: 56, azDeg: 26, paDeg: 0, zoom: 0.86 },
    obsPatch: cleanObsPatch({ deepFieldDensity: 0.3 }),
  },
  {
    id: 'rosse_dusty_spiral',
    rosseName: 'Dusty spiral',
    family: 'rosse_creative',
    label: 'Rosse · Dusty spiral (NGC 253 / M64 Heavy Molecular Web)',
    params: baseGal({
      seed: 4826,
      arms: 2,
      pitchDeg: 20,
      armStrength: 0.85,
      dust: 1.32,
      knots: 0.88,
      bulge: 0.24,
    }),
    camera: { inclDeg: 44, azDeg: 22, paDeg: 0, zoom: 1.16 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_hand_wobble',
    rosseName: 'Hand wobble',
    family: 'rosse_creative',
    label: 'Rosse · Hand wobble (Asymmetric m=1 Lopsided + Warped 3-Arm)',
    params: baseGal({
      seed: 1058,
      arms: 3,
      pitchDeg: 22,
      vary: 1.15,
      lopsidedM1: 0.48,
      warpStrength: 0.55,
      flocc: 0.42,
      knots: 0.82,
    }),
    camera: { inclDeg: 34, azDeg: 20, paDeg: 16, zoom: 1.08 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'tidal_shells',
    rosseName: 'Shell galaxy',
    family: 'rosse_creative',
    label: 'Rosse · Shell galaxy (NGC 474 Phase-Wrapped Caustic Ladder)',
    params: baseEllip({
      seed: 474,
      bulgeFlat: 0.85,
      sersicN: 3.6,
      bulgeSize: 0.44,
      tidalShells: 1.0,
      shellTime: 68,
      shellAxisDeg: 28,
      streamStrength: 0.24,
      streamCount: 1,
      gcSwarm: 0.55,
    }),
    camera: { inclDeg: 42, azDeg: 18, paDeg: 0, zoom: 0.84 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_plates_slipped',
    rosseName: 'Plates slipped',
    family: 'rosse_creative',
    label: 'Rosse · Plates slipped (Tidal Tail + Companion Perturbation)',
    params: baseGal({
      seed: 3190,
      arms: 2,
      pitchDeg: 20,
      outerTail: 0.85,
      companions: 0.65,
      lopsidedM1: 0.3,
      warpStrength: 0.35,
    }),
    camera: { inclDeg: 32, azDeg: 18, paDeg: 0, zoom: 0.92 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'rosse_stellar_populations',
    rosseName: 'Stellar populations',
    family: 'rosse_creative',
    label: 'Rosse · Stellar populations (Golden Bulge + Sapphire OB + Ruby H II)',
    params: baseGal({
      seed: 5457,
      arms: 2,
      pitchDeg: 22,
      bulge: 0.28,
      bulgeSize: 0.3,
      armStrength: 0.9,
      knots: 0.95,
      dust: 0.72,
    }),
    camera: { inclDeg: 24, azDeg: 15, paDeg: 0, zoom: 1.15 },
    obsPatch: cleanObsPatch(),
  },

  // =========================================================================
  // Family 7: IllustrisTNG & Peculiar Astrophysical Benchmarks (7 presets)
  // =========================================================================
  {
    id: 'clumpy_vdi',
    family: 'tng50_benchmarks',
    label: 'TNG50 · High-z Clumpy VDI Disc (z ~ 2 Giant Starburst Clumps)',
    params: baseGal({ ...structuredClone(CORE_PRESETS.clumpy_vdi) }),
    camera: { inclDeg: 36, azDeg: 15, paDeg: 0, zoom: 1.15 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'quenched_s0',
    family: 'tng50_benchmarks',
    label: 'TNG50 · Kinetic-AGN Quenched Lenticular S0 + Ionization Bicone',
    params: baseGal({ ...structuredClone(CORE_PRESETS.quenched_s0) }),
    camera: { inclDeg: 58, azDeg: 24, paDeg: 0, zoom: 1.12 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'tng_centaurus_a',
    family: 'tng50_benchmarks',
    label: 'Benchmark · Centaurus A (NGC 5128 S-Warped Dust + Radio Jet + Shells)',
    params: baseEllip({
      seed: 5128,
      bulgeFlat: 0.82,
      sersicN: 4.1,
      bulgeSize: 0.62,
      dust: 1.18,
      knots: 0.32,
      nDustEmit: DEF_BUDGET.nDustMacro,
      warpStrength: 0.55,
      jetStrength: 0.85,
      jetTiltDeg: 32,
      tidalShells: 0.65,
      shellTime: 78,
      gcSwarm: 0.8,
    }),
    camera: { inclDeg: 76, azDeg: 18, paDeg: 28, zoom: 1.02 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'cartwheel_ring',
    family: 'tng50_benchmarks',
    label: 'TNG50 · Collisional Ring + Wagon-Wheel Spokes (Cartwheel)',
    params: baseGal({ ...structuredClone(CORE_PRESETS.cartwheel_ring) }),
    camera: { inclDeg: 38, azDeg: 25, paDeg: 0, zoom: 0.96 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'polar_ring',
    family: 'tng50_benchmarks',
    label: 'TNG50 · Orthogonal Polar-Ring S0 (NGC 4650A)',
    params: baseGal({ ...structuredClone(CORE_PRESETS.polar_ring) }),
    camera: { inclDeg: 74, azDeg: 28, paDeg: 0, zoom: 1.04 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'jellyfish_rps',
    family: 'tng50_benchmarks',
    label: 'TNG50 · Ram-Pressure Jellyfish Wake (JW100 Stripped Tentacles)',
    params: baseGal({ ...structuredClone(CORE_PRESETS.jellyfish_rps) }),
    camera: { inclDeg: 46, azDeg: -18, paDeg: 0, zoom: 0.88 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'dwarf_irr',
    family: 'tng50_benchmarks',
    label: 'TNG50 · Lopsided Low-Metallicity Dwarf Irregular (dIrr)',
    params: baseGal({ ...structuredClone(CORE_PRESETS.dwarf_irr), irregularMode: 0.45 }),
    camera: { inclDeg: 34, azDeg: 20, paDeg: 0, zoom: 1.24 },
    obsPatch: cleanObsPatch(),
  },
  {
    id: 'ring12',
    family: 'tng50_benchmarks',
    label: 'Sandbox · 12-Arm Multi-Ring Unrestricted Counterfactual',
    params: baseGal({ ...structuredClone(CORE_PRESETS.ring12) }),
    camera: { inclDeg: 32, azDeg: 20, paDeg: 0, zoom: 1.05 },
    obsPatch: cleanObsPatch(),
  },
];

// Build the 10 Peak-Vote GZ2 Atlas Archetypes directly via the 30-column raw vote mapper
const GZ2_SCENARIOS: readonly GalaxyScenarioSpec[] = GZ2_PEAK_VOTE_ARCHETYPES.map((rec) => {
  const mapped = fromVotesPhotometricFull(rec.votesRaw, rec.seed, 24000, rec.extras, DEF_TIER);
  return {
    id: rec.id,
    family: 'gz2_archetypes',
    label: rec.label,
    params: mapped.params,
    camera: mapped.cameraPatch,
    obsPatch: cleanObsPatch(mapped.obsPatch),
  };
});

export const ALL_SCENARIOS: readonly GalaxyScenarioSpec[] = [
  ...BUILTIN_SCENARIOS,
  ...GZ2_SCENARIOS,
];

export const SCENARIO_BY_ID: ReadonlyMap<string, GalaxyScenarioSpec> = new Map(
  ALL_SCENARIOS.map((s) => [s.id, s]),
);

export const ROSSE_45_SCENARIOS: readonly GalaxyScenarioSpec[] = ALL_SCENARIOS.filter(
  (s) => s.rosseName !== undefined,
);

const SCENARIO_ALIASES: Readonly<Record<string, string>> = {
  centaurus_a: 'tng_centaurus_a',
  'centaurus a': 'tng_centaurus_a',
  'lens: einstein cross': 'rosse_lens_einstein_cross',
  'lens: double ring': 'rosse_lens_double_ring',
  'lens: double einstein ring': 'rosse_lens_double_ring',
  'star: bright (spikes)': 'rosse_star_bright',
  'star: bright': 'rosse_star_bright',
};

export function findScenario(idOrRosseName: string | CorePresetId): GalaxyScenarioSpec {
  const byId = SCENARIO_BY_ID.get(idOrRosseName);
  if (byId) return byId;
  const byRosse = ALL_SCENARIOS.find((s) => s.rosseName === idOrRosseName);
  if (byRosse) return byRosse;
  const norm = idOrRosseName.trim().toLowerCase();
  const aliasId = SCENARIO_ALIASES[norm];
  if (aliasId) {
    const byAlias = SCENARIO_BY_ID.get(aliasId);
    if (byAlias) return byAlias;
  }
  const byCaseInsensitive = ALL_SCENARIOS.find(
    (s) =>
      s.id.toLowerCase() === norm ||
      s.rosseName?.toLowerCase() === norm ||
      s.rosseName?.toLowerCase().startsWith(norm),
  );
  if (byCaseInsensitive) return byCaseInsensitive;
  return ALL_SCENARIOS[0]!;
}
