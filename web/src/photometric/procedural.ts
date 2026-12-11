import { randF32 } from '../rosse-core/rng';
import { STREAM_PHOTO_FGSTARS } from '../rosse-core/streams';
import { fromVotesPhotometricFull, type Gz2CatalogExtras } from './from-votes-photometric';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled, MERGER_DEFAULT_MTIME } from './sim/merger-sim';
import { bolometricUvNirPerLr } from './spectra';
import { emitDiffuseStellarSubsystem } from './subsystems/diffuse-stellar';
import { emitFractalDustSubsystem } from './subsystems/fractal-dust';
import {
  buildGalaxyStructureContext,
  smoothstep01,
  tierBudgets,
  type GalaxyStructureContext,
} from './subsystems/galaxy-field';
import { emitHiiNebulaeSubsystem } from './subsystems/hii-nebulae';
import {
  emitStarClustersSubsystem,
  type ObRootDonor,
  type ObRootDonorCapture,
} from './subsystems/star-clusters';
import { SplatBufferWriter } from './subsystems/writer';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
  SplatArchetype,
  SplatComponent,
  type ProceduralGalaxyParams,
  type QualityTierId,
} from './types';

export type CorePresetId =
  | 'spiral'
  | 'barred'
  | 'flocculent'
  | 'clumpy_vdi'
  | 'edge_on'
  | 'quenched_s0'
  | 'elliptical'
  | 'tidal_shells'
  | 'antennae_merger'
  | 'cartwheel_ring'
  | 'polar_ring'
  | 'jellyfish_rps'
  | 'dwarf_irr'
  | 'einstein_lens'
  | 'ring12';

const DEFAULT_TIER: QualityTierId = 'desktop_96k';
const DEFAULT_BUDGET = tierBudgets(DEFAULT_TIER);

export const PRESETS: Record<CorePresetId, ProceduralGalaxyParams> = {
  spiral: {
    seed: 628,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.2,
    bulgeSize: 0.28,
    bulgeFlat: 0.78,
    sersicN: 2.1,
    thick: 0.1,
    halo: 0.05,
    arms: 2,
    pitchDeg: 17.5,
    armStrength: 0.86,
    armWidth: 0.28,
    flocc: 0.24,
    bar: 0.12,
    barLen: 0.55,
    barAngleDeg: 22,
    ring: 0.0,
    ringR: 1.05,
    nRings: 1,
    dust: 0.72,
    knots: 0.84,
    intrinsicLum1e6LsunR: 24000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
  },
  barred: {
    seed: 1300,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.24,
    bulgeSize: 0.25,
    bulgeFlat: 0.72,
    sersicN: 2.3,
    thick: 0.1,
    halo: 0.05,
    arms: 2,
    pitchDeg: 16.0,
    armStrength: 0.84,
    armWidth: 0.26,
    flocc: 0.16,
    bar: 0.92,
    barLen: 1.18,
    barAngleDeg: 24,
    ring: 0.58,
    ringR: 1.22,
    nRings: 1,
    dust: 0.76,
    knots: 0.74,
    intrinsicLum1e6LsunR: 24000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    bpPseudobulge: 0.65,
  },
  flocculent: {
    seed: 4414,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.16,
    bulgeSize: 0.24,
    bulgeFlat: 0.8,
    sersicN: 1.8,
    thick: 0.12,
    halo: 0.06,
    arms: 5,
    pitchDeg: 24,
    armStrength: 0.76,
    armWidth: 0.36,
    flocc: 0.78,
    bar: 0.0,
    barLen: 0.8,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.82,
    knots: 0.88,
    intrinsicLum1e6LsunR: 23500,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
  },
  clumpy_vdi: {
    seed: 2020,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.12,
    bulgeSize: 0.22,
    bulgeFlat: 0.85,
    sersicN: 1.4,
    thick: 0.22,
    halo: 0.08,
    arms: 3,
    pitchDeg: 28,
    armStrength: 0.58,
    armWidth: 0.44,
    flocc: 0.88,
    bar: 0.0,
    barLen: 0.6,
    barAngleDeg: 0,
    ring: 0.25,
    ringR: 1.15,
    nRings: 1,
    dust: 0.78,
    knots: 0.96,
    intrinsicLum1e6LsunR: 28000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    clumpVdi: 0.92,
    lopsidedM1: 0.25,
  },
  edge_on: {
    seed: 891,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.3,
    bulgeSize: 0.32,
    bulgeFlat: 0.72,
    sersicN: 2.6,
    thick: 0.1,
    halo: 0.08,
    arms: 2,
    pitchDeg: 17,
    armStrength: 0.78,
    armWidth: 0.3,
    flocc: 0.24,
    bar: 0.45,
    barLen: 0.88,
    barAngleDeg: 18,
    ring: 0.15,
    ringR: 1.1,
    nRings: 1,
    dust: 1.05,
    knots: 0.65,
    intrinsicLum1e6LsunR: 26000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    bpPseudobulge: 0.72,
    warpStrength: 0.48,
    warpAngleDeg: 18,
  },
  quenched_s0: {
    seed: 3115,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: Math.round(DEFAULT_BUDGET.nDustMacro * 0.45),
    nFgStars: 0,
    bulge: 0.48,
    bulgeSize: 0.38,
    bulgeFlat: 0.74,
    sersicN: 3.2,
    thick: 0.13,
    halo: 0.09,
    arms: 2,
    pitchDeg: 12,
    armStrength: 0.32,
    armWidth: 0.28,
    flocc: 0.1,
    bar: 0.42,
    barLen: 0.92,
    barAngleDeg: 30,
    ring: 0.72,
    ringR: 1.65,
    nRings: 1,
    dust: 0.28,
    knots: 0.32,
    intrinsicLum1e6LsunR: 25000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    quenchRadius: 1.48,
    agnStrength: 0.78,
    agnConeDeg: 30,
  },
  elliptical: {
    seed: 87,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: 0,
    nFgStars: 0,
    bulge: 0.86,
    bulgeSize: 0.58,
    bulgeFlat: 0.78,
    sersicN: 4.0,
    thick: 0.2,
    halo: 0.14,
    arms: 0,
    pitchDeg: 18,
    armStrength: 0.0,
    armWidth: 0.35,
    flocc: 0.0,
    bar: 0.0,
    barLen: 0.8,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.0,
    knots: 0.0,
    intrinsicLum1e6LsunR: 28000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    gcSwarm: 0.88,
  },
  tidal_shells: {
    seed: 474,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: Math.round(DEFAULT_BUDGET.nDustMacro * 0.3),
    nFgStars: 0,
    bulge: 0.68,
    bulgeSize: 0.44,
    bulgeFlat: 0.82,
    sersicN: 3.5,
    thick: 0.15,
    halo: 0.12,
    arms: 0,
    pitchDeg: 16,
    armStrength: 0.0,
    armWidth: 0.3,
    flocc: 0.0,
    bar: 0.0,
    barLen: 0.7,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.22,
    knots: 0.08,
    intrinsicLum1e6LsunR: 27000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    tidalShells: 0.96,
    shellTime: 68.0,
    shellAxisDeg: 28,
    streamStrength: 0.24,
    streamCount: 1,
    gcSwarm: 0.55,
  },
  antennae_merger: {
    seed: 4038,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.24,
    bulgeSize: 0.26,
    bulgeFlat: 0.78,
    sersicN: 2.3,
    thick: 0.10,
    halo: 0.08,
    arms: 2,
    pitchDeg: 20,
    armStrength: 0.84,
    armWidth: 0.30,
    flocc: 0.34,
    bar: 0.18,
    barLen: 0.68,
    barAngleDeg: 15,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.92,
    knots: 0.95,
    intrinsicLum1e6LsunR: 31000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    mergerActive: true,
    mTime: MERGER_DEFAULT_MTIME,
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
    mType1: 'spiral',
    mType2: 'spiral',
    mArms1: 2,
    mArms2: 2,
  },
  cartwheel_ring: {
    seed: 350,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.26,
    bulgeSize: 0.24,
    bulgeFlat: 0.8,
    sersicN: 2.4,
    thick: 0.09,
    halo: 0.05,
    arms: 0,
    pitchDeg: 18,
    armStrength: 0.0,
    armWidth: 0.3,
    flocc: 0.2,
    bar: 0.0,
    barLen: 0.6,
    barAngleDeg: 0,
    ring: 0.65,
    ringR: 0.58,
    nRings: 1,
    dust: 0.58,
    knots: 0.88,
    intrinsicLum1e6LsunR: 27000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    collisionalRing: 0.96,
  },
  polar_ring: {
    seed: 4650,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.56,
    bulgeSize: 0.34,
    bulgeFlat: 0.62,
    sersicN: 2.9,
    thick: 0.1,
    halo: 0.06,
    arms: 0,
    pitchDeg: 16,
    armStrength: 0.0,
    armWidth: 0.3,
    flocc: 0.15,
    bar: 0.25,
    barLen: 0.75,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.68,
    knots: 0.62,
    intrinsicLum1e6LsunR: 24000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    polarRing: 0.95,
    polarTiltDeg: 84,
    quenchRadius: 1.2,
  },
  jellyfish_rps: {
    seed: 100,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.22,
    bulgeSize: 0.26,
    bulgeFlat: 0.78,
    sersicN: 2.1,
    thick: 0.11,
    halo: 0.05,
    arms: 2,
    pitchDeg: 19,
    armStrength: 0.76,
    armWidth: 0.32,
    flocc: 0.34,
    bar: 0.15,
    barLen: 0.65,
    barAngleDeg: 10,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.72,
    knots: 0.92,
    intrinsicLum1e6LsunR: 25500,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    ramPressure: 0.94,
    ramAngleDeg: 32,
  },
  dwarf_irr: {
    seed: 1613,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: Math.round(DEFAULT_BUDGET.nDustMacro * 0.6),
    nFgStars: 0,
    bulge: 0.02,
    bulgeSize: 0.2,
    bulgeFlat: 0.85,
    sersicN: 1.1,
    thick: 0.18,
    halo: 0.04,
    arms: 1,
    pitchDeg: 32,
    armStrength: 0.42,
    armWidth: 0.48,
    flocc: 0.92,
    bar: 0.35,
    barLen: 0.72,
    barAngleDeg: 35,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.34,
    knots: 0.9,
    intrinsicLum1e6LsunR: 15000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    lopsidedM1: 0.58,
    clumpVdi: 0.42,
  },
  einstein_lens: {
    seed: 757,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: 0,
    nFgStars: 0,
    bulge: 0.84,
    bulgeSize: 0.46,
    bulgeFlat: 0.76,
    sersicN: 4.0,
    thick: 0.18,
    halo: 0.16,
    arms: 0,
    pitchDeg: 18,
    armStrength: 0.0,
    armWidth: 0.35,
    flocc: 0.0,
    bar: 0.0,
    barLen: 0.8,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.0,
    knots: 0.0,
    intrinsicLum1e6LsunR: 25000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier: DEFAULT_TIER,
    gcSwarm: 0.75,
  },
  ring12: {
    seed: 777,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.22,
    bulgeSize: 0.25,
    bulgeFlat: 0.82,
    sersicN: 2.2,
    thick: 0.09,
    halo: 0.05,
    arms: 12,
    pitchDeg: 14,
    armStrength: 0.88,
    armWidth: 0.22,
    flocc: 0.18,
    bar: 0.75,
    barLen: 1.15,
    barAngleDeg: 20,
    ring: 0.88,
    ringR: 1.35,
    nRings: 3,
    dust: 0.65,
    knots: 0.78,
    intrinsicLum1e6LsunR: 26000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: true,
    qualityTier: DEFAULT_TIER,
  },
};

export function defaultParams(
  overrides: Partial<ProceduralGalaxyParams> = {},
): ProceduralGalaxyParams {
  return { ...structuredClone(PRESETS.spiral), ...overrides };
}

export function fromVotesPhotometric(
  row: Record<string, number>,
  seed = 7,
  intrinsicLum1e6LsunR = 18000,
  extras: Gz2CatalogExtras = {},
): ProceduralGalaxyParams {
  return fromVotesPhotometricFull(row, seed, intrinsicLum1e6LsunR, extras).params;
}

export interface ProceduralGenerationOptions {
  /** Opt-in for canonical, camera-independent source catalogue generation. */
  readonly obRootDonorSceneRevision?: string;
}

export interface GeneratedSplatBuffers {
  readonly obRootDonors?: readonly ObRootDonor[];
  splats: Float32Array<ArrayBuffer>;
  residuals: Float32Array<ArrayBuffer>;
  count: number;
  structureCtx: GalaxyStructureContext;
  resolvedStarLum1e6LsunR: number;
  absorbedBol1e6Lsun: number;
  emittedIr1e6Lsun: number;
  hRDust: number;
  hZDust: number;
  ringREff: number;
}

function f16BitsToF32(h: number): number {
  const s = (h & 0x8000) !== 0 ? -1 : 1;
  const e = (h >>> 10) & 0x1f;
  const m = h & 0x03ff;
  if (e === 0) {
    return m === 0 ? 0 : s * Math.pow(2, -14) * (m / 1024);
  }
  if (e === 31) return m === 0 ? s * Infinity : NaN;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

function unpackHalf2x16Bits(bits: number): [number, number] {
  return [f16BitsToF32(bits & 0xffff), f16BitsToF32((bits >>> 16) & 0xffff)];
}

/**
 * Generate compositional macro 3D radiative primitives (`diffuse stellar` + `H II Stromgren shells`
 * + `OB & globular clusters` + `AGN outflow` + `3DGRT fractal dust` + optional `foreground stars`).
 */
export function generateProceduralSplats(
  params: ProceduralGalaxyParams,
  options?: ProceduralGenerationOptions,
): GeneratedSplatBuffers {
  const sceneRevision = options?.obRootDonorSceneRevision;
  if (sceneRevision !== undefined && sceneRevision.trim() === '') {
    throw new Error('OB root donor capture requires a nonempty canonical scene revision');
  }
  const donorCapture: ObRootDonorCapture | undefined = sceneRevision === undefined
    ? undefined
    : { sceneRevision, records: [] };
  const ctx = buildGalaxyStructureContext(params);
  const subj = params.subjectMode ?? 'galaxy';
  const seed = params.seed >>> 0;

  // Special non-galaxy Rosse calibration / star subjects ('Lone bright star' & 'Artefacts only')
  if (subj === 'star' || subj === 'artefact') {
    const nStars = subj === 'star' ? 9 : 4;
    const writer = new SplatBufferWriter(nStars);
    const bright = Math.min(Math.max(params.starSubjectBright ?? 0.9, 0.1), 1.5);
    const lumScale = (params.intrinsicLum1e6LsunR / 18000) * 1850 * bright;
    if (subj === 'star') {
      // Primary brilliant Milky Way foreground star at viewport centre (blooms telescope spikes + pupil rings!)
      writer.emit({
        x: 0,
        y: 0,
        z: 1.25,
        sx: 0.001,
        sy: 0.001,
        sz: 0.001,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: lumScale,
        u0: 9.58,
        u1: 0.0,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 4,
        component: SplatComponent.FOREGROUND_STAR,
        archetype: SplatArchetype.POINT_STAR,
        isForegroundStar: true,
        seedId: 310000,
      });
    }
    const nCompStars = subj === 'star' ? 8 : 4;
    for (let k = 0; k < nCompStars; k++) {
      const x = (randF32(seed, STREAM_PHOTO_FGSTARS, 50 + k, 0) - 0.5) * 4.8;
      const y = (randF32(seed, STREAM_PHOTO_FGSTARS, 50 + k, 1) - 0.5) * 4.8;
      const z = (randF32(seed, STREAM_PHOTO_FGSTARS, 50 + k, 2) - 0.5) * 4.8;
      const uL = randF32(seed, STREAM_PHOTO_FGSTARS, 50 + k, 3);
      const uA = randF32(seed, STREAM_PHOTO_FGSTARS, 50 + k, 4);
      writer.emit({
        x,
        y,
        z,
        sx: 0.001,
        sy: 0.001,
        sz: 0.001,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: (params.intrinsicLum1e6LsunR / 18000) * (12 + 65 * Math.pow(uL, 2.6)),
        u0: uA > 0.92 ? 8.85 + 0.35 * uA : 9.42 + 0.68 * uA,
        u1: -0.08,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 4,
        component: SplatComponent.FOREGROUND_STAR,
        archetype: SplatArchetype.POINT_STAR,
        isForegroundStar: true,
        seedId: 310100 + k,
      });
    }
    const cnt = writer.count;
    return {
      ...(donorCapture ? { obRootDonors: donorCapture.records } : {}),
      splats: writer.buf.subarray(0, cnt * RADIATIVE_SPLAT_3D_FLOATS) as Float32Array<ArrayBuffer>,
      residuals: new Float32Array(new ArrayBuffer(cnt * SPLAT_RESIDUAL_FLOATS * 4)),
      count: cnt,
      structureCtx: ctx,
      resolvedStarLum1e6LsunR: 0,
      absorbedBol1e6Lsun: 0,
      emittedIr1e6Lsun: 0,
      hRDust: 1.25,
      hZDust: 0.04,
      ringREff: 1.0,
    };
  }

  const dynMergerOn = isDynamicalMergerEnabled(params);
  const isDryEllipMerger =
    dynMergerOn && params.mType1 === 'elliptical' && params.mType2 === 'elliptical';
  const dynMergerState = dynMergerOn ? evaluateDynamicalMerger(params) : null;
  const shockMult = dynMergerState ? dynMergerState.shockSfrMultiplier : 1.0;
  const nStarTotal = Math.max(0, Math.round(params.nStellar));
  const exactBudgetMode = nStarTotal <= 1800;

  // Allow `dust` slider to work smoothly from 0.00 -> 1.60 even on presets initialized with nDustEmit: 0!
  const tierRef = tierBudgets(params.qualityTier, !exactBudgetMode && nStarTotal <= 3500);
  const nDustMaxPool =
    params.enableFractalDust === false || params.dust <= 1e-4 || isDryEllipMerger
      ? 0
      : exactBudgetMode
        ? Math.max(0, Math.round(params.nDustEmit))
        : Math.max(Math.round(params.nDustEmit), tierRef.nDustMacro);

  const nFgActual = Math.max(0, Math.round(params.nFgStars));
  const ovVal = Math.max(params.ovStar ?? 0, 0.0);
  const nOvStars = exactBudgetMode ? (ovVal > 0.02 ? 4 : 0) : ovVal > 1e-4 ? 4 : 0;

  // Causal shock-triggered merger star formation: quiescent (`~0.20 * knots`) during pre-pericentre infall,
  // surging smoothly (`up to 1.0` + boosted H II/OB luminosity share) during active gas-disc collisions!
  const shockSurge01 = Math.min(Math.max((shockMult - 1.03) / 1.85, 0.0), 1.0);
  const mergerGasSf =
    dynMergerOn && !isDryEllipMerger
      ? params.mType1 === 'lenticular' && params.mType2 === 'lenticular'
        ? 0.06 + 0.14 * shockSurge01
        : Math.min(1.0, Math.max(params.knots, 0.35) * (0.20 + 0.85 * shockSurge01))
      : smoothstep01(0.0, 0.45, params.mergerSep ?? 0) * Math.max(params.knots, 0.65);

  const sfActivity =
    params.scaffoldOnly || isDryEllipMerger
      ? 0.0
      : dynMergerOn
        ? mergerGasSf
        : Math.min(
            1.0,
            Math.max(
              Math.max(params.knots, 0.0),
              (params.collisionalRing ?? 0) * 0.85,
              (params.ramPressure ?? 0) * 0.80,
              mergerGasSf,
            ),
          );
  const gcStrength = params.scaffoldOnly ? 0.0 : Math.max(params.gcSwarm ?? 0, 0.0);
  const agnStrength = params.scaffoldOnly ? 0.0 : Math.max(params.agnStrength ?? 0, 0.0);

  let nDiffPool = 0;
  let nHiiMax = 0;
  let nAgnMax = 0;
  let nGcMax = 0;
  let nObMax = 0;

  if (exactBudgetMode) {
    const rawNHii =
      params.enableHiiNebulae === false || sfActivity <= 1e-4
        ? 0
        : Math.round(nStarTotal * Math.min(0.02 + 0.07 * sfActivity, 0.1));
    const rawNAgn =
      params.enableStarClusters === false || agnStrength <= 1e-4
        ? 0
        : Math.max(4, Math.round(nStarTotal * 0.015 * agnStrength));
    const rawNGc =
      params.enableStarClusters === false || gcStrength <= 1e-4
        ? 0
        : Math.round(nStarTotal * Math.min(0.04 * gcStrength, 0.08));
    const rawNOb =
      params.enableStarClusters === false || sfActivity <= 1e-4
        ? 0
        : Math.round(nStarTotal * Math.min(0.03 + 0.11 * sfActivity, 0.14));
    nHiiMax = rawNHii;
    nAgnMax = rawNAgn;
    nGcMax = rawNGc;
    nObMax = rawNOb;
    nDiffPool =
      params.enableDiffuseStellar === false
        ? 0
        : Math.max(0, nStarTotal - nHiiMax - nAgnMax - nGcMax - nObMax);
  } else {
    // Fixed decoupled pools: changing `knots`, `gcSwarm`, or `agnStrength` NEVER alters nDiffPool or reshuffles disc splats!
    nDiffPool = params.enableDiffuseStellar === false ? 0 : nStarTotal;
    nHiiMax = params.enableHiiNebulae === false ? 0 : Math.round(nStarTotal * 0.095);
    nAgnMax = params.enableStarClusters === false ? 0 : Math.max(24, Math.round(nStarTotal * 0.008));
    nGcMax = params.enableStarClusters === false ? 0 : Math.round(nStarTotal * 0.065);
    nObMax = params.enableStarClusters === false ? 0 : Math.round(nStarTotal * 0.135);
  }

  // Smooth C1 age-consistent resolved-star luminosity share (zero bulge > 0.78 or 0.35*(1-bulge) deadzone!):
  // Old quenched ellipticals top out at L_TRGB = 1.8e3 L_sun (~0.65%), star-forming spirals reach ~20.5%!
  const useResolvedStars =
    params.enableCameraStars !== false && !params.scaffoldOnly && nStarTotal >= 1000;
  const discResolved = Math.min(0.21, 0.032 + 0.155 * Math.pow(sfActivity, 0.85) + 0.022 * (1.0 - params.bulge));
  const resolvedFrac = !useResolvedStars
    ? 0.0
    : ctx.wEllip * (0.0065 + 0.035 * sfActivity) + (1.0 - ctx.wEllip) * discResolved;
  const resolvedStarLum = params.intrinsicLum1e6LsunR * resolvedFrac;
  const macroStellarLum = params.intrinsicLum1e6LsunR * (1.0 - resolvedFrac);

  // Smooth C1 luminosity shares from 0.000 at slider = 0.00 (with causal starburst boost during wet-merger shock epochs!)
  const mergerBurstGain = dynMergerOn && !isDryEllipMerger ? 1.0 + 0.95 * shockSurge01 : 1.0;
  const hiiLumShare = nHiiMax > 0 ? 0.046 * Math.pow(sfActivity, 1.08) * mergerBurstGain : 0.0;
  const gcLumShare = nGcMax > 0 ? 0.0068 * Math.min(gcStrength, 1.2) : 0.0;
  const obLumShare = nObMax > 0 ? 0.145 * Math.pow(sfActivity, 1.08) * mergerBurstGain : 0.0;
  const agnLumShare = nAgnMax > 0 ? 0.052 * Math.pow(Math.min(agnStrength, 1.0), 1.05) : 0.0;
  const clustTotShare = gcLumShare + obLumShare + agnLumShare;
  const diffLumShare = nDiffPool > 0 ? Math.max(1.0 - hiiLumShare - clustTotShare, 0.22) : 0.0;
  const lumShareNorm = Math.max(diffLumShare + hiiLumShare + clustTotShare, 1e-6);

  // Safe writer upper bound (interactive diffuse-stellar can emit up to ~1.45 * nDiffPool across all optional pools)
  const diffCapBound = exactBudgetMode ? nDiffPool : Math.ceil(nDiffPool * 1.65) + 256;
  const totalCap = Math.max(
    1,
    diffCapBound + nHiiMax + nAgnMax + nGcMax + nObMax + nDustMaxPool + nFgActual + nOvStars,
  );
  const writer = new SplatBufferWriter(totalCap);

  if (nDiffPool > 0) {
    emitDiffuseStellarSubsystem(
      writer,
      ctx,
      nDiffPool,
      macroStellarLum * (diffLumShare / lumShareNorm),
      exactBudgetMode,
    );
  }
  if (nHiiMax > 0 && sfActivity > 1e-4) {
    emitHiiNebulaeSubsystem(
      writer,
      ctx,
      nHiiMax,
      macroStellarLum * (hiiLumShare / lumShareNorm),
      sfActivity,
      exactBudgetMode,
    );
  }
  if (nAgnMax + nGcMax + nObMax > 0) {
    emitStarClustersSubsystem(writer, ctx, {
      nAgnMax,
      agnLum1e6LsunR: macroStellarLum * (agnLumShare / lumShareNorm),
      agnStrength,
      nGcMax,
      gcLum1e6LsunR: macroStellarLum * (gcLumShare / lumShareNorm),
      gcStrength,
      nObMax,
      obLum1e6LsunR: macroStellarLum * (obLumShare / lumShareNorm),
      sfActivity,
      exactBudgetMode,
    }, donorCapture);
  }

  // Compute global absorbed UV-NIR bolometric luminosity -> DL07 IR thermal dust re-emission
  let totalBolStellar = 0;
  for (let i = 0; i < writer.count; i++) {
    const o = i * RADIATIVE_SPLAT_3D_FLOATS;
    const logAmp = writer.buf[o + 12] ?? -20;
    if (logAmp < -16) continue;
    const lr = logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
    const [u0Age, u1LogZ] = unpackHalf2x16Bits(writer.words[o + 13] ?? 0);
    totalBolStellar += lr * bolometricUvNirPerLr(u0Age, u1LogZ, writer.buf[o + 7] ?? 0);
  }
  const effResAge = 9.9 * ctx.wEllip + (1.0 - ctx.wEllip) * (9.2 - 1.65 * sfActivity);
  totalBolStellar += resolvedStarLum * bolometricUvNirPerLr(effResAge, 0.0, 0.0);

  const meanAbsFrac =
    nDustMaxPool > 0 ? 1.0 - Math.exp(-0.82 * Math.min(Math.max(params.dust, 0), 1.6)) : 0.0;
  const absorbedBol = totalBolStellar * meanAbsFrac;

  if (nDustMaxPool > 0) {
    emitFractalDustSubsystem(writer, ctx, nDustMaxPool, absorbedBol, exactBudgetMode);
  }

  // Optional placed 3D Milky Way foreground star overlay (`ovStar` [0..1]: smooth C1 ramp from 0.00!)
  if (nOvStars > 0) {
    const ovBright = Math.min(ovVal, 1.5);
    const rOv = params.ovStarDist ?? 0.9;
    const angOv = ((params.ovStarAngleDeg ?? 35) * Math.PI) / 180;
    const primaryLum = (params.intrinsicLum1e6LsunR / 18000) * 1250 * Math.pow(ovBright, 1.25);
    writer.emit({
      x: rOv * Math.cos(angOv),
      y: rOv * Math.sin(angOv),
      z: 1.45,
      sx: 0.001,
      sy: 0.001,
      sz: 0.001,
      qx: 0,
      qy: 0,
      qz: 0,
      qw: 1,
      lum1e6Lsun: Math.max(primaryLum, 1e-8),
      u0: 9.62,
      u1: 0.0,
      tauV0: 0,
      microDetail: 0,
      dustOrNeb: 0,
      clsId: 4,
      component: SplatComponent.FOREGROUND_STAR,
      archetype: SplatArchetype.POINT_STAR,
      isForegroundStar: true,
      seedId: 305000,
    });
    for (let k = 0; k < 3; k++) {
      const secGate = exactBudgetMode ? 1.0 : smoothstep01(0.03 + 0.06 * k, 0.18 + 0.10 * k, ovBright);
      const fx = (randF32(seed, STREAM_PHOTO_FGSTARS, 80 + k, 0) - 0.5) * 4.4;
      const fy = (randF32(seed, STREAM_PHOTO_FGSTARS, 80 + k, 1) - 0.5) * 4.4;
      const fz = 0.85 + randF32(seed, STREAM_PHOTO_FGSTARS, 80 + k, 2) * 1.1;
      writer.emit({
        x: fx,
        y: fy,
        z: fz,
        sx: 0.001,
        sy: 0.001,
        sz: 0.001,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: Math.max(
          (params.intrinsicLum1e6LsunR / 18000) * (18 + 36 * k) * ovBright * secGate,
          1e-8,
        ),
        u0: 9.45 + 0.25 * k,
        u1: -0.1,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 4,
        component: SplatComponent.FOREGROUND_STAR,
        archetype: SplatArchetype.POINT_STAR,
        isForegroundStar: true,
        seedId: 305010 + k,
      });
    }
  }

  // Optional explicit foreground Milky Way test stars (`nFgStars`, used by unit & PSF masking tests)
  if (nFgActual > 0) {
    const fgLumBase = (params.intrinsicLum1e6LsunR / 18000) * 165;
    for (let k = 0; k < nFgActual; k++) {
      const x = (randF32(seed, STREAM_PHOTO_FGSTARS, k, 0) - 0.5) * 5.2;
      const y = (randF32(seed, STREAM_PHOTO_FGSTARS, k, 1) - 0.5) * 5.2;
      const z = (randF32(seed, STREAM_PHOTO_FGSTARS, k, 2) - 0.5) * 1.2;
      const uLum = randF32(seed, STREAM_PHOTO_FGSTARS, k, 3);
      const uAge = randF32(seed, STREAM_PHOTO_FGSTARS, k, 4);
      writer.emit({
        x,
        y,
        z,
        sx: 0.002,
        sy: 0.002,
        sz: 0.002,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: fgLumBase * (0.35 + 2.4 * Math.pow(uLum, 2.2)),
        u0: uAge > 0.92 ? 8.75 + 0.45 * uAge : 9.38 + 0.72 * uAge,
        u1: 0.0,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 4,
        component: SplatComponent.FOREGROUND_STAR,
        archetype: SplatArchetype.POINT_STAR,
        isForegroundStar: true,
        seedId: 300000 + k,
      });
    }
  }

  const finalCount = writer.count;
  const splats = writer.buf.subarray(
    0,
    finalCount * RADIATIVE_SPLAT_3D_FLOATS,
  ) as Float32Array<ArrayBuffer>;
  const residuals = new Float32Array(new ArrayBuffer(finalCount * SPLAT_RESIDUAL_FLOATS * 4));

  return {
    ...(donorCapture ? { obRootDonors: donorCapture.records } : {}),
    splats,
    residuals,
    count: finalCount,
    structureCtx: ctx,
    resolvedStarLum1e6LsunR: resolvedStarLum,
    absorbedBol1e6Lsun: absorbedBol,
    emittedIr1e6Lsun: nDustMaxPool > 0 ? absorbedBol : 0,
    hRDust: 1.25,
    hZDust: Math.max(params.thick * 0.34, 0.022),
    ringREff: Math.max(params.ringR, 0.45),
  };
}
