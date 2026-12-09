import { randF32 } from '../rosse-core/rng';
import { STREAM_PHOTO_FGSTARS } from '../rosse-core/streams';
import { bolometricUvNirPerLr } from './spectra';
import { emitDiffuseStellarSubsystem } from './subsystems/diffuse-stellar';
import { emitFractalDustSubsystem } from './subsystems/fractal-dust';
import {
  buildGalaxyStructureContext,
  tierBudgets,
  type GalaxyStructureContext,
} from './subsystems/galaxy-field';
import { emitHiiNebulaeSubsystem } from './subsystems/hii-nebulae';
import { emitStarClustersSubsystem } from './subsystems/star-clusters';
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
    tidalShells: 0.95,
    streamStrength: 0.85,
    gcSwarm: 0.55,
  },
  antennae_merger: {
    seed: 4038,
    nStellar: DEFAULT_BUDGET.nStellarMacro,
    nDustEmit: DEFAULT_BUDGET.nDustMacro,
    nFgStars: 0,
    bulge: 0.24,
    bulgeSize: 0.28,
    bulgeFlat: 0.78,
    sersicN: 2.3,
    thick: 0.13,
    halo: 0.08,
    arms: 2,
    pitchDeg: 22,
    armStrength: 0.82,
    armWidth: 0.34,
    flocc: 0.42,
    bar: 0.2,
    barLen: 0.7,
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
    mergerSep: 1.72,
    mergerAngleDeg: 36,
    mergerMassRatio: 0.78,
    lopsidedM1: 0.32,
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
): ProceduralGalaxyParams {
  for (const k of Object.keys(row)) {
    if (k.includes('_debiased') || k.includes('_flag')) {
      throw new Error(`Disqualified GZ2 vote variant ${k}: raw '_fraction' columns only.`);
    }
  }
  const frac = (q: string, a: string, def = 0): number => {
    const v = row[`${q}_${a}_fraction`];
    return v !== undefined && Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : def;
  };
  const fSmooth = frac('t01_smooth_or_features', 'a01_smooth', 0.3);
  if (fSmooth > 0.75) {
    return defaultParams({
      ...PRESETS.elliptical,
      seed,
      intrinsicLum1e6LsunR,
    });
  }
  const fBar = frac('t03_bar', 'a06_bar', 0);
  const fSpiral = frac('t04_spiral', 'a08_spiral', 0.5);
  const fRing = frac('t08_odd_feature', 'a19_ring', 0);
  const fMerger = frac('t08_odd_feature', 'a24_merger', 0);
  return defaultParams({
    seed,
    bar: fBar,
    barLen: fBar > 0.2 ? 0.65 + 0.75 * fBar : 0.0,
    bpPseudobulge: fBar > 0.5 ? 0.55 * fBar : 0.0,
    armStrength: Math.min(0.88, 0.82 * fSpiral),
    ring: Math.min(0.85, fRing),
    mergerSep: fMerger > 0.45 ? 1.8 : 0.0,
    intrinsicLum1e6LsunR,
  });
}

export interface GeneratedSplatBuffers {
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

/**
 * Generate compositional macro 3D radiative primitives (`diffuse stellar` + `H II Stromgren shells`
 * + `OB & globular clusters` + `AGN outflow` + `3DGRT fractal dust` + optional `foreground stars`).
 */
export function generateProceduralSplats(params: ProceduralGalaxyParams): GeneratedSplatBuffers {
  const ctx = buildGalaxyStructureContext(params);
  const nDustActual = params.enableFractalDust === false || params.dust <= 1e-3 ? 0 : Math.max(0, Math.round(params.nDustEmit));
  const nFgActual = Math.max(0, Math.round(params.nFgStars));
  const nStarTotal = Math.max(0, Math.round(params.nStellar));

  // Partition stellar macro budget across Diffuse Stellar, H II Nebulae, and Star Clusters / AGN
  const hasSf =
    !params.scaffoldOnly &&
    (params.knots > 0.14 ||
      (params.collisionalRing ?? 0) > 0.1 ||
      (params.ramPressure ?? 0) > 0.1 ||
      (params.mergerSep ?? 0) > 0.1);
  const hasClustersOrAgn =
    !params.scaffoldOnly &&
    (hasSf || (params.gcSwarm ?? 0) > 0.05 || (params.agnStrength ?? 0) > 0.02 || params.bulge > 0.65);

  const sfActivity = Math.max(
    params.knots,
    (params.collisionalRing ?? 0) * 0.85,
    (params.ramPressure ?? 0) * 0.8,
    (params.mergerSep ?? 0) > 0.15 ? 0.85 : 0,
  );
  const rawNHii =
    params.enableHiiNebulae === false || !hasSf
      ? 0
      : Math.round(nStarTotal * Math.min(0.025 + 0.065 * sfActivity, 0.1));
  const rawNClust =
    params.enableStarClusters === false || !hasClustersOrAgn
      ? 0
      : Math.round(
          nStarTotal *
            Math.min(
              0.055 + 0.135 * Math.max(sfActivity, params.gcSwarm ?? 0.2, params.agnStrength ?? 0),
              0.2,
            ),
        );
  const rawNDiff =
    params.enableDiffuseStellar === false
      ? 0
      : Math.max(0, nStarTotal - rawNHii - rawNClust);

  // Reserve 20% of intrinsic stellar r-band luminosity for SpaceEngine resolved stars when enabled
  const useResolvedStars =
    params.enableCameraStars !== false && !params.scaffoldOnly && nStarTotal >= 1000;
  const resolvedFrac = useResolvedStars ? 0.21 : 0.0;
  const resolvedStarLum = params.intrinsicLum1e6LsunR * resolvedFrac;
  const macroStellarLum = params.intrinsicLum1e6LsunR * (1.0 - resolvedFrac);

  // Because young H II emission lines are ~8-10x brighter per L_r than continuum, ~3.5% continuum L_r
  // produces crisp, vivid ruby-pink Stromgren rosettes without drowning the sapphire-blue stellar arms!
  const hiiLumShare = rawNHii > 0 ? Math.min(0.012 + 0.032 * sfActivity, 0.048) : 0.0;
  const clustLumShare =
    rawNClust > 0
      ? Math.min(0.05 + 0.13 * Math.max(sfActivity, (params.gcSwarm ?? 0) * 0.4, params.agnStrength ?? 0), 0.19)
      : 0.0;
  const diffLumShare = rawNDiff > 0 ? Math.max(1.0 - hiiLumShare - clustLumShare, 0.2) : 0.0;
  const lumShareNorm = Math.max(diffLumShare + hiiLumShare + clustLumShare, 1e-6);

  const totalCap = Math.max(1, rawNDiff + rawNHii + rawNClust + nDustActual + nFgActual);
  const writer = new SplatBufferWriter(totalCap);

  if (rawNDiff > 0) {
    emitDiffuseStellarSubsystem(
      writer,
      ctx,
      rawNDiff,
      macroStellarLum * (diffLumShare / lumShareNorm),
    );
  }
  if (rawNHii > 0) {
    emitHiiNebulaeSubsystem(
      writer,
      ctx,
      rawNHii,
      macroStellarLum * (hiiLumShare / lumShareNorm),
    );
  }
  if (rawNClust > 0) {
    emitStarClustersSubsystem(
      writer,
      ctx,
      rawNClust,
      macroStellarLum * (clustLumShare / lumShareNorm),
    );
  }

  // Compute global absorbed UV-NIR bolometric luminosity -> DL07 IR thermal dust re-emission
  let totalBolStellar = 0;
  for (let i = 0; i < writer.count; i++) {
    const o = i * RADIATIVE_SPLAT_3D_FLOATS;
    const logAmp = writer.buf[o + 12] ?? -20;
    if (logAmp < -16) continue;
    const lr = logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp));
    totalBolStellar += lr * bolometricUvNirPerLr(9.1, 0.0, writer.buf[o + 7] ?? 0);
  }
  totalBolStellar += resolvedStarLum * bolometricUvNirPerLr(8.2, 0.0, 0.0);

  const meanAbsFrac =
    nDustActual > 0 ? 1.0 - Math.exp(-0.52 * Math.min(params.dust, 1.5)) : 0.0;
  const absorbedBol = totalBolStellar * meanAbsFrac;

  if (nDustActual > 0) {
    emitFractalDustSubsystem(writer, ctx, nDustActual, absorbedBol);
  }

  // Optional explicit foreground Milky Way test stars (`nFgStars`, used by unit & PSF masking tests)
  if (nFgActual > 0) {
    const seed = params.seed >>> 0;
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
        u0: 7.2 + 2.8 * uAge,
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
  const splats = writer.buf.subarray(0, finalCount * RADIATIVE_SPLAT_3D_FLOATS) as Float32Array<ArrayBuffer>;
  const residuals = new Float32Array(new ArrayBuffer(finalCount * SPLAT_RESIDUAL_FLOATS * 4));

  return {
    splats,
    residuals,
    count: finalCount,
    structureCtx: ctx,
    resolvedStarLum1e6LsunR: resolvedStarLum,
    absorbedBol1e6Lsun: absorbedBol,
    emittedIr1e6Lsun: nDustActual > 0 ? absorbedBol : 0,
    hRDust: 1.25,
    hZDust: Math.max(params.thick * 0.34, 0.022),
    ringREff: Math.max(params.ringR, 0.45),
  };
}
