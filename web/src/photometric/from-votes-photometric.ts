import { tierBudgets } from './subsystems/galaxy-field';
import type {
  ArtefactOverlayMode,
  ObsState,
  ProceduralGalaxyParams,
  QualityTierId,
} from './types';

export interface Gz2CatalogExtras {
  q?: number;
  pa?: number;
  wind?: number;
  conc?: number;
  r90?: number;
  gr?: number;
  z?: number;
  fdev?: number;
}

export type Gz2OddFeature =
  | 'ring'
  | 'lens'
  | 'disturbed'
  | 'irregular'
  | 'other'
  | 'merger'
  | 'dust';

export interface MappedGz2Scenario {
  params: ProceduralGalaxyParams;
  cameraPatch: {
    inclDeg: number;
    azDeg: number;
    paDeg: number;
    zoom: number;
  };
  obsPatch: Partial<ObsState>;
  odd: Gz2OddFeature | null;
}

/** Deterministic Mulberry32 PRNG matching Ma1achy/Rosse src/extras/from-votes.ts. */
export function mulberry32(seed: number): () => number {
  let a = seed | 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(Math.max(x, lo), hi);
}

/**
 * Map a full 30-column raw Galaxy Zoo 2 `_fraction` row (+ optional SDSS photo measurements)
 * into complete 3DGRT photometric galaxy parameters, camera geometry, and observation overlays.
 * Strictly rejects `_debiased` and `_flag` columns per project scientific hygiene rules.
 */
export function fromVotesPhotometricFull(
  row: Record<string, number>,
  seed = 7,
  intrinsicLum1e6LsunR = 24000,
  extras: Gz2CatalogExtras = {},
  qualityTier: QualityTierId = 'desktop_96k',
): MappedGz2Scenario {
  for (const k of Object.keys(row)) {
    if (k.includes('_debiased') || k.includes('_flag')) {
      throw new Error(`Disqualified GZ2 vote variant ${k}: raw '_fraction' columns only.`);
    }
  }

  const frac = (q: string, a: string, def = 0): number => {
    const v = row[`${q}_${a}_fraction`];
    return v !== undefined && Number.isFinite(v) ? clamp(v, 0, 1) : def;
  };

  // Full 30-answer raw GZ2 vote vector (Willett et al. 2013 Table 2)
  const v = {
    smooth: frac('t01_smooth_or_features', 'a01_smooth', 0.25),
    feat: frac('t01_smooth_or_features', 'a02_features_or_disk', 0.7),
    star: frac('t01_smooth_or_features', 'a03_star_or_artifact', 0.0),
    edge: frac('t02_edgeon', 'a04_yes', 0.0),
    bar: frac('t03_bar', 'a06_bar', 0.0),
    spiral: frac('t04_spiral', 'a08_spiral', 0.5),
    b0: frac('t05_bulge_prominence', 'a10_no_bulge', 0.1),
    b1: frac('t05_bulge_prominence', 'a11_just_noticeable', 0.4),
    b2: frac('t05_bulge_prominence', 'a12_obvious', 0.35),
    b3: frac('t05_bulge_prominence', 'a13_dominant', 0.15),
    odd: frac('t06_odd', 'a14_yes', 0.0),
    round: frac('t07_rounded', 'a16_completely_round', 0.4),
    between: frac('t07_rounded', 'a17_in_between', 0.4),
    cigar: frac('t07_rounded', 'a18_cigar_shaped', 0.2),
    ring: frac('t08_odd_feature', 'a19_ring', 0.0),
    lens: frac('t08_odd_feature', 'a20_lens_or_arc', 0.0),
    disturbed: frac('t08_odd_feature', 'a21_disturbed', 0.0),
    irregular: frac('t08_odd_feature', 'a22_irregular', 0.0),
    other: frac('t08_odd_feature', 'a23_other', 0.0),
    merger: frac('t08_odd_feature', 'a24_merger', 0.0),
    dust: frac('t08_odd_feature', 'a38_dust_lane', 0.0),
    bround: frac('t09_bulge_shape', 'a25_rounded', 0.5),
    bboxy: frac('t09_bulge_shape', 'a26_boxy', 0.2),
    bnone: frac('t09_bulge_shape', 'a27_no_bulge', 0.3),
    tight: frac('t10_arms_winding', 'a28_tight', 0.3),
    medium: frac('t10_arms_winding', 'a29_medium', 0.45),
    loose: frac('t10_arms_winding', 'a30_loose', 0.25),
    a1: frac('t11_arms_number', 'a31_1', 0.0),
    a2: frac('t11_arms_number', 'a32_2', 0.65),
    a3: frac('t11_arms_number', 'a33_3', 0.15),
    a4: frac('t11_arms_number', 'a34_4', 0.1),
    amore: frac('t11_arms_number', 'a36_more_than_4', 0.05),
    acant: frac('t11_arms_number', 'a37_cant_tell', 0.05),
  };

  const budgets = tierBudgets(qualityTier);
  const rr = mulberry32(seed * 101 + 9);
  const qIn = clamp(extras.q ?? 0.76, 0.12, 1.0);
  const paIn = Math.round(extras.pa ?? 18);
  const winding: 1 | -1 =
    extras.wind !== undefined && Math.abs(extras.wind) > 0.06
      ? extras.wind > 0
        ? 1
        : -1
      : seed % 2 === 1
        ? 1
        : -1;

  const cB = extras.conc !== undefined ? clamp((extras.conc - 2.15) / 1.2, 0, 1) : 0.4;
  const red = extras.gr !== undefined ? clamp((extras.gr - 0.55) / 0.4, 0, 1) : 0.42;
  const fdev = extras.fdev ?? 0.4;

  const params: ProceduralGalaxyParams = {
    seed,
    nStellar: budgets.nStellarMacro,
    nDustEmit: budgets.nDustMacro,
    nFgStars: 0,
    bulge: 0.22,
    bulgeSize: 0.28,
    bulgeFlat: 0.78,
    sersicN: 2.2,
    thick: 0.1,
    halo: 0.06,
    arms: 2,
    pitchDeg: 18,
    armStrength: 0.8,
    armWidth: 0.28,
    flocc: 0.22,
    bar: 0.0,
    barLen: 0.85,
    barAngleDeg: 20,
    ring: 0.0,
    ringR: 1.15,
    nRings: 1,
    dust: 0.65 * (1.0 - 0.55 * red),
    knots: 0.12 + 0.72 * (1.0 - red),
    intrinsicLum1e6LsunR,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    qualityTier,
    winding,
    vary: Number((0.42 + 0.4 * rr()).toFixed(2)),
  };

  let inclDeg = 32;
  const azDeg = 18;
  let zoom = 1.12;
  const obsPatch: Partial<ObsState> = {
    enableLensing: false,
    artefactMode: 'none',
    starRings: 0,
    ccdBleed: 0,
  };

  const oddKeys: Gz2OddFeature[] = [
    'ring',
    'lens',
    'disturbed',
    'irregular',
    'other',
    'merger',
    'dust',
  ];
  const odd: Gz2OddFeature | null =
    v.odd > 0.48
      ? oddKeys.reduce((best, k) => (v[k] > v[best] ? k : best), 'ring' as Gz2OddFeature)
      : null;

  // Task 01 Branch A: Star or artefact
  if (v.star > v.smooth && v.star > v.feat) {
    const isStar = rr() < 0.7;
    const arts: ArtefactOverlayMode[] = ['trail', 'ghost', 'cosmic'];
    params.subjectMode = isStar ? 'star' : 'artefact';
    params.starSubjectBright = Number((0.48 + 0.48 * rr()).toFixed(2));
    params.nDustEmit = 0;
    obsPatch.artefactMode = isStar ? 'none' : arts[Math.floor(rr() * 3)]!;
    obsPatch.spikeStrength = Number((0.6 + 0.6 * rr()).toFixed(2));
    obsPatch.starRings = Number((0.45 * rr()).toFixed(2));
    obsPatch.ccdBleed = rr() < 0.5 ? Number((0.3 + 0.45 * rr()).toFixed(2)) : 0;
    return {
      params,
      cameraPatch: { inclDeg: 20, azDeg: 0, paDeg: paIn, zoom: 1.0 },
      obsPatch,
      odd: null,
    };
  }

  // Task 01 Branch B: Smooth Early-Type Elliptical (Task 07: round / in-between / cigar!)
  if (v.smooth >= v.feat && v.smooth >= v.star && v.edge < 0.45 && v.spiral < 0.45) {
    const cc = extras.conc ?? 2.95;
    const rSum = Math.max(v.round + v.between + v.cigar, 1e-5);
    const isCigar = v.cigar / rSum > 0.45;
    const qEll = isCigar
      ? clamp(0.32 + 0.14 * (1 - v.cigar / rSum), 0.3, 0.48)
      : clamp(0.94 * (v.round / rSum) + 0.72 * (v.between / rSum) + 0.38 * (v.cigar / rSum), 0.45, 0.96);
    const smoothDust = v.odd > 0.45 && v.dust > 0.35 ? 0.75 : 0.0;
    params.arms = 0;
    params.armStrength = 0.0;
    params.bulge = 0.92;
    params.bulgeSize = clamp(0.75 / Math.max(cc / 2.8, 0.7), 0.46, 0.85);
    params.bulgeFlat = qEll;
    params.prolate = isCigar;
    params.sersicN = clamp(2.4 + (cc - 2.2) * 2.1, 2.2, 5.2);
    params.halo = 0.14;
    params.knots = 0.0;
    params.dust = smoothDust;
    params.nDustEmit = smoothDust > 0.02 ? Math.round(budgets.nDustMacro * 0.45) : 0;
    params.gcSwarm = 0.68;
    params.sbfStrength = 0.55;
    inclDeg = isCigar ? 86 : 68;
  } else if (v.edge > 0.5) {
    // Task 02: Edge-on disc + Task 09 bulge shape (rounded / boxy / none)
    const bs = Math.max(v.bround + v.bboxy + v.bnone, 1e-5);
    const qe = Math.sqrt(Math.max(0, (qIn * qIn - 0.12 * 0.12) / (1 - 0.12 * 0.12)));
    inclDeg = Math.max(84.5, Math.round((Math.acos(clamp(qe, 0, 1)) * 180) / Math.PI));
    params.thick = clamp(0.16 * qIn, 0.055, 0.13);
    params.bulge = clamp((0.6 * (0.42 * v.bround + 0.34 * v.bboxy + 0.03 * v.bnone)) / bs + 0.15 * cB, 0.04, 0.55);
    params.bulgeSize = 0.24 + 0.18 * cB;
    params.bpPseudobulge = clamp((v.bboxy / bs) * 0.95, 0, 0.95);
    if (params.bpPseudobulge > 0.3) {
      params.bar = Math.max(params.bar, 0.65);
      params.barLen = 0.95;
    }
    params.dust = v.dust > 0.25 ? 1.05 : 0.75 + 0.3 * (1 - red);
    params.arms = 2;
    params.warpStrength = 0.28;
    zoom = 1.22;
  } else {
    // Face-on / inclined featured disc: Task 03 Bar, Task 04 Spiral, Task 05 Bulge, Task 10 Pitch, Task 11 Arms
    const q0 = 0.15;
    const cInc = Math.sqrt(Math.max(0, (qIn * qIn - q0 * q0) / (1 - q0 * q0)));
    inclDeg = extras.q !== undefined ? Math.round((Math.acos(clamp(cInc, 0, 1)) * 180) / Math.PI) : 30;
    const bsum = Math.max(v.b0 + v.b1 + v.b2 + v.b3, 1e-5);
    const vb = (0.04 * v.b0 + 0.16 * v.b1 + 0.34 * v.b2 + 0.58 * v.b3) / bsum;
    params.bulge = clamp(0.62 * vb + 0.18 * cB + 0.08 * fdev, 0.03, 0.68);
    params.bulgeSize = 0.22 + 0.24 * cB;
    params.sersicN = 1.6 + 1.8 * params.bulge;
    params.bar = v.bar > 0.32 ? clamp(0.35 + 0.65 * v.bar, 0, 0.96) : v.bar * 0.4;
    params.barLen = params.bar > 0.25 ? 0.72 + 0.52 * params.bar : 0.55;
    params.bpPseudobulge = params.bar > 0.55 ? 0.55 * params.bar : 0;

    if (v.spiral > 0.35) {
      params.armStrength = clamp(0.56 + 0.36 * v.spiral, 0.35, 0.92);
      const armCandidates: [number | 'cant', number][] = [
        [1, v.a1],
        [2, v.a2],
        [3, v.a3],
        [4, v.a4],
        [6, v.amore],
        ['cant', v.acant],
      ];
      armCandidates.sort((a, b) => b[1] - a[1]);
      const topArm = armCandidates[0]?.[0] ?? 2;
      if (topArm === 'cant') {
        params.arms = 4;
        params.flocc = 0.78;
        params.armWidth = 0.38;
      } else {
        params.arms = topArm;
        params.flocc = topArm >= 5 ? 0.52 : 0.2 + 0.25 * v.acant;
      }
      const ws = Math.max(v.tight + v.medium + v.loose, 1e-5);
      params.pitchDeg = Math.round((10.5 * v.tight + 19.5 * v.medium + 33.5 * v.loose) / ws);
    } else {
      params.arms = 0;
      params.armStrength = 0.0;
      params.knots *= 0.3;
      params.dust *= 0.45;
    }
  }

  // Task 08 Odd features
  if (odd === 'ring' || v.ring > 0.42) {
    params.ring = Math.max(params.ring, clamp(0.55 + 0.42 * v.ring, 0.55, 0.95));
    params.ringR = params.bar > 0.3 ? Math.max(params.barLen * 1.06, 1.25) : 1.38;
    params.armStrength = Math.min(params.armStrength, 0.55);
  }
  if (odd === 'merger' && v.merger > 0.45) {
    params.mergerActive = true;
    params.mergerMassRatio = red > 0.6 ? 0.78 : 0.65 + 0.3 * rr();
    params.mPeri = 1.05 + 0.5 * rr();
    params.mStage = 1.15 + 1.45 * rr();
    params.mSpin1 = Math.round(15 + 45 * rr());
    params.mSpin2 = Math.round(35 + 115 * rr());
    params.mTilt = Math.round(18 + 38 * rr());
    params.mType1 = red > 0.65 ? 'elliptical' : 'spiral';
    params.mType2 = red > 0.65 ? 'elliptical' : rr() < 0.75 ? 'spiral' : 'elliptical';
    params.mArms1 = Math.max(2, params.arms || 2);
    params.mArms2 = 2;
    params.mFriction = 0.45;
    zoom = 0.92;
  }
  if (odd === 'disturbed' || v.disturbed > 0.45) {
    if (params.bulge > 0.78 && params.arms === 0) {
      params.tidalShells = 0.85;
      params.shellTime = 68;
      params.streamStrength = 0.65;
    } else {
      params.outerTail = 0.75;
      params.lopsidedM1 = 0.35;
    }
  }
  if (odd === 'irregular' || v.irregular > 0.48) {
    params.irregularMode = 0.88;
    params.arms = 0;
    params.bulge = Math.min(params.bulge, 0.04);
    params.knots = 0.92;
    params.lopsidedM1 = 0.52;
    params.clumpVdi = 0.45;
  }
  if (odd === 'lens' && v.lens > 0.45) {
    obsPatch.enableLensing = true;
    obsPatch.einsteinRadius = 1.35;
    obsPatch.enableLensedSource = true;
    obsPatch.lensMode = 'single';
  }
  if (odd === 'dust' || v.dust > 0.45) {
    params.dust = Math.max(params.dust, 0.92);
  }
  if (v.star >= 0.14) {
    params.ovStar = clamp(0.35 + 0.8 * v.star, 0.35, 0.92);
    params.ovStarDist = 1.45;
    params.ovStarAngleDeg = Math.round(rr() * 360);
  }

  return {
    params,
    cameraPatch: { inclDeg, azDeg, paDeg: paIn, zoom },
    obsPatch,
    odd,
  };
}

/**
 * 10 Canonical Peak-Vote Galaxy Zoo 2 Atlas Archetypes from Ma1achy/Rosse `docs/img/manifest.json`
 * (real SDSS DR7 `objid`, `(ra, dec)`, `seed`, and consensus raw `_fraction` vote vectors).
 */
export interface Gz2ArchetypeRecord {
  id: string;
  label: string;
  objid: string;
  ra: number;
  dec: number;
  seed: number;
  extras: Gz2CatalogExtras;
  votesRaw: Record<string, number>;
}

export const GZ2_PEAK_VOTE_ARCHETYPES: readonly Gz2ArchetypeRecord[] = [
  {
    id: 'gz2_smooth',
    label: 'GZ2 · Smooth Round Elliptical (DR7 587739608639209641)',
    objid: '587739608639209641',
    ra: 215.8772,
    dec: 28.3457,
    seed: 658,
    extras: { q: 0.91, pa: 24, conc: 3.18, gr: 0.94, fdev: 0.96 },
    votesRaw: {
      t01_smooth_or_features_a01_smooth_fraction: 0.98,
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.02,
      t07_rounded_a16_completely_round_fraction: 0.92,
      t07_rounded_a17_in_between_fraction: 0.08,
    },
  },
  {
    id: 'gz2_spiral',
    label: 'GZ2 · Grand-Design 2-Arm Spiral (DR7 587722981742084144)',
    objid: '587722981742084144',
    ra: 184.5356,
    dec: -1.0641,
    seed: 4678,
    extras: { q: 0.84, pa: 32, wind: 1, conc: 2.45, gr: 0.56 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.98,
      t02_edgeon_a05_no_fraction: 0.99,
      t03_bar_a07_no_bar_fraction: 0.92,
      t04_spiral_a08_spiral_fraction: 0.99,
      t05_bulge_prominence_a11_just_noticeable_fraction: 0.65,
      t05_bulge_prominence_a12_obvious_fraction: 0.35,
      t10_arms_winding_a29_medium_fraction: 0.78,
      t10_arms_winding_a28_tight_fraction: 0.22,
      t11_arms_number_a32_2_fraction: 0.96,
    },
  },
  {
    id: 'gz2_barred',
    label: 'GZ2 · Strong Barred Spiral SBb (DR7 587722981750014126)',
    objid: '587722981750014126',
    ra: 202.7358,
    dec: -1.1525,
    seed: 6125,
    extras: { q: 0.79, pa: 18, wind: -1, conc: 2.62, gr: 0.66 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.99,
      t03_bar_a06_bar_fraction: 0.98,
      t04_spiral_a08_spiral_fraction: 0.97,
      t05_bulge_prominence_a12_obvious_fraction: 0.74,
      t10_arms_winding_a29_medium_fraction: 0.72,
      t11_arms_number_a32_2_fraction: 0.95,
    },
  },
  {
    id: 'gz2_edge_on',
    label: 'GZ2 · Edge-On Boxy-Bulge Disc (DR7 587732771579953183)',
    objid: '587732771579953183',
    ra: 153.6757,
    dec: 8.6011,
    seed: 7090,
    extras: { q: 0.19, pa: 42, conc: 2.74, gr: 0.68 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.99,
      t02_edgeon_a04_yes_fraction: 0.99,
      t06_odd_a14_yes_fraction: 0.62,
      t08_odd_feature_a38_dust_lane_fraction: 0.78,
      t09_bulge_shape_a26_boxy_fraction: 0.68,
      t09_bulge_shape_a25_rounded_fraction: 0.32,
    },
  },
  {
    id: 'gz2_merger',
    label: 'GZ2 · Tidal Interacting Merger (DR7 587731514215432360)',
    objid: '587731514215432360',
    ra: 16.5832,
    dec: 1.1393,
    seed: 1074,
    extras: { q: 0.68, pa: 28, conc: 2.52, gr: 0.52 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.94,
      t04_spiral_a08_spiral_fraction: 0.72,
      t06_odd_a14_yes_fraction: 0.99,
      t08_odd_feature_a24_merger_fraction: 0.96,
    },
  },
  {
    id: 'gz2_ring',
    label: 'GZ2 · Resonance Ringed Galaxy (DR7 587722982285312179)',
    objid: '587722982285312179',
    ra: 199.114,
    dec: -0.6791,
    seed: 3403,
    extras: { q: 0.85, pa: 12, conc: 2.78, gr: 0.72 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.96,
      t03_bar_a06_bar_fraction: 0.68,
      t04_spiral_a08_spiral_fraction: 0.45,
      t05_bulge_prominence_a12_obvious_fraction: 0.72,
      t06_odd_a14_yes_fraction: 0.97,
      t08_odd_feature_a19_ring_fraction: 0.95,
    },
  },
  {
    id: 'gz2_irregular',
    label: 'GZ2 · Clumpy Blue Irregular (DR7 587732048403497138)',
    objid: '587732048403497138',
    ra: 130.0765,
    dec: 40.7965,
    seed: 8381,
    extras: { q: 0.64, pa: 35, conc: 2.12, gr: 0.36 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.95,
      t04_spiral_a09_no_spiral_fraction: 0.72,
      t05_bulge_prominence_a10_no_bulge_fraction: 0.88,
      t06_odd_a14_yes_fraction: 0.94,
      t08_odd_feature_a22_irregular_fraction: 0.93,
    },
  },
  {
    id: 'gz2_many_arms',
    label: 'GZ2 · Multi-Arm (>4 Arms) Spiral (DR7 587729653428191602)',
    objid: '587729653428191602',
    ra: 258.2823,
    dec: 29.5018,
    seed: 2897,
    extras: { q: 0.86, pa: 15, wind: 1, conc: 2.38, gr: 0.51 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.98,
      t04_spiral_a08_spiral_fraction: 0.98,
      t05_bulge_prominence_a11_just_noticeable_fraction: 0.76,
      t10_arms_winding_a29_medium_fraction: 0.64,
      t10_arms_winding_a30_loose_fraction: 0.36,
      t11_arms_number_a36_more_than_4_fraction: 0.94,
    },
  },
  {
    id: 'gz2_tight_arms',
    label: 'GZ2 · Tightly-Wound Sa Spiral (DR7 587725575886274642)',
    objid: '587725575886274642',
    ra: 256.7609,
    dec: 64.326,
    seed: 6994,
    extras: { q: 0.82, pa: 22, wind: -1, conc: 2.86, gr: 0.71 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.98,
      t04_spiral_a08_spiral_fraction: 0.98,
      t05_bulge_prominence_a12_obvious_fraction: 0.62,
      t05_bulge_prominence_a13_dominant_fraction: 0.38,
      t10_arms_winding_a28_tight_fraction: 0.97,
      t11_arms_number_a32_2_fraction: 0.82,
    },
  },
  {
    id: 'gz2_loose_arms',
    label: 'GZ2 · Open Loosely-Wound Sc Spiral (DR7 587724648183234759)',
    objid: '587724648183234759',
    ra: 179.9344,
    dec: -3.399,
    seed: 7637,
    extras: { q: 0.78, pa: 40, wind: 1, conc: 2.22, gr: 0.44 },
    votesRaw: {
      t01_smooth_or_features_a02_features_or_disk_fraction: 0.98,
      t04_spiral_a08_spiral_fraction: 0.98,
      t05_bulge_prominence_a10_no_bulge_fraction: 0.58,
      t05_bulge_prominence_a11_just_noticeable_fraction: 0.42,
      t10_arms_winding_a30_loose_fraction: 0.96,
      t11_arms_number_a32_2_fraction: 0.88,
    },
  },
];
