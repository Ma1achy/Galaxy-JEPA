import defaultsRaw from './procedural_defaults.json';
import { NoiseSaltPhoto, fbm3d, vnoise2d } from '../rosse-core/noise';
import { randF32 } from '../rosse-core/rng';
import {
  STREAM_PHOTO_DUST,
  STREAM_PHOTO_FGSTARS,
  STREAM_PHOTO_KNOTS,
  STREAM_PHOTO_STELLAR,
  STREAM_PHOTO_VARIATION,
} from '../rosse-core/streams';
import { attenuationKLambda, bolometricUvNirPerLr } from './spectra';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SPLAT_RESIDUAL_FLOATS,
  SplatComponent,
  SplatFlags,
  SplatProvenance,
  packHalf2x16AsF32,
  packPopulationWord,
  u32BitsAsF32,
  type ProceduralGalaxyParams,
} from './types';

const CFG = defaultsRaw;

export type CorePresetId =
  | 'spiral'
  | 'barred'
  | 'edge_on'
  | 'elliptical'
  | 'flocculent'
  | 'ring12';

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
  return defaultParams({
    seed,
    bar: fBar,
    barLen: fBar > 0.2 ? 0.65 + 0.75 * fBar : 0.0,
    armStrength: Math.min(0.88, 0.82 * fSpiral),
    ring: Math.min(0.85, fRing),
    intrinsicLum1e6LsunR,
  });
}

export const PRESETS: Record<CorePresetId, ProceduralGalaxyParams> = {
  spiral: {
    seed: 42,
    nStellar: 5200,
    nDustEmit: 900,
    nFgStars: 0,
    bulge: 0.24,
    bulgeSize: 0.28,
    bulgeFlat: 0.78,
    sersicN: 2.2,
    thick: 0.11,
    halo: 0.06,
    arms: 2,
    pitchDeg: 18,
    armStrength: 0.84,
    armWidth: 0.32,
    flocc: 0.22,
    bar: 0.0,
    barLen: 0.85,
    barAngleDeg: 25,
    ring: 0.0,
    ringR: 1.05,
    nRings: 1,
    dust: 0.58,
    knots: 0.72,
    intrinsicLum1e6LsunR: 22000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
  },
  barred: {
    seed: 104,
    nStellar: 5200,
    nDustEmit: 900,
    nFgStars: 0,
    bulge: 0.28,
    bulgeSize: 0.26,
    bulgeFlat: 0.72,
    sersicN: 2.5,
    thick: 0.11,
    halo: 0.06,
    arms: 2,
    pitchDeg: 17,
    armStrength: 0.8,
    armWidth: 0.3,
    flocc: 0.16,
    bar: 0.88,
    barLen: 1.05,
    barAngleDeg: 28,
    ring: 0.76,
    ringR: 1.15,
    nRings: 1,
    dust: 0.54,
    knots: 0.62,
    intrinsicLum1e6LsunR: 22000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
  },
  edge_on: {
    seed: 891,
    nStellar: 5400,
    nDustEmit: 1000,
    nFgStars: 0,
    bulge: 0.34,
    bulgeSize: 0.32,
    bulgeFlat: 0.76,
    sersicN: 2.8,
    thick: 0.1,
    halo: 0.08,
    arms: 2,
    pitchDeg: 17,
    armStrength: 0.76,
    armWidth: 0.32,
    flocc: 0.2,
    bar: 0.2,
    barLen: 0.8,
    barAngleDeg: 15,
    ring: 0.15,
    ringR: 1.1,
    nRings: 1,
    dust: 0.92,
    knots: 0.55,
    intrinsicLum1e6LsunR: 25000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
  },
  elliptical: {
    seed: 101,
    nStellar: 4800,
    nDustEmit: 0,
    nFgStars: 0,
    bulge: 0.96,
    bulgeSize: 0.58,
    bulgeFlat: 0.78,
    sersicN: 4.0,
    thick: 0.2,
    halo: 0.04,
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
    intrinsicLum1e6LsunR: 26000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
  },
  flocculent: {
    seed: 2841,
    nStellar: 5600,
    nDustEmit: 1000,
    nFgStars: 6,
    bulge: 0.16,
    bulgeSize: 0.24,
    bulgeFlat: 0.8,
    sersicN: 1.8,
    thick: 0.12,
    halo: 0.06,
    arms: 5,
    pitchDeg: 24,
    armStrength: 0.72,
    armWidth: 0.38,
    flocc: 0.72,
    bar: 0.0,
    barLen: 0.8,
    barAngleDeg: 0,
    ring: 0.0,
    ringR: 1.0,
    nRings: 1,
    dust: 0.65,
    knots: 0.82,
    intrinsicLum1e6LsunR: 23000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
  },
  ring12: {
    seed: 777,
    nStellar: 6200,
    nDustEmit: 1100,
    nFgStars: 8,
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
    dust: 0.55,
    knots: 0.78,
    intrinsicLum1e6LsunR: 26000,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: true,
  },
};

function invSoftplus(y: number): number {
  const ys = Math.max(y, 1e-6);
  return ys > 20 ? ys : Math.log(Math.expm1(ys));
}

function boxMuller(u1: number, u2: number): number {
  const r = Math.sqrt(-2 * Math.log(Math.max(u1, 1e-7)));
  return r * Math.cos(2 * Math.PI * u2);
}

function wrapPi(a: number): number {
  const twoPi = 2 * Math.PI;
  return ((((a + Math.PI) % twoPi) + twoPi) % twoPi) - Math.PI;
}

interface ArmVar {
  pitchMult: number;
  amp: number;
  phase: number;
  rmax: number;
  wig: number;
  wf: number;
  wp: number;
}

interface SpurVar {
  armK: number;
  r0: number;
  length: number;
  pitchMult: number;
}

interface PhotoVariation {
  arms: ArmVar[];
  spurs: SpurVar[];
}

function makePhotoVariation(seed: number, arms: number, vary: number): PhotoVariation {
  const nArms = Math.max(1, arms);
  const armList: ArmVar[] = [];
  let basePm = 1.0;
  for (let k = 0; k < nArms; k++) {
    const idx = 100 + k;
    const g0 = boxMuller(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 0),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 1),
    );
    const pm =
      k === 0
        ? (basePm = 1 + 0.14 * vary * g0)
        : basePm * (1 + CFG.disc.arm_pitch_spread * vary * g0);
    const amp = 1 - 0.35 * vary * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2);
    const gPh = boxMuller(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 3),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
    );
    const rmax =
      CFG.disc.arm_rmax_min_hr +
      CFG.disc.arm_rmax_span_hr * randF32(seed, STREAM_PHOTO_VARIATION, idx, 5);
    const wig = 0.22 * vary * randF32(seed, STREAM_PHOTO_VARIATION, idx, 6);
    const wf = 1.5 + 2.5 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 7);
    const wp = 2 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 8);
    armList.push({ pitchMult: pm, amp, phase: 0.16 * vary * gPh, rmax, wig, wf, wp });
  }

  const spurs: SpurVar[] = [];
  if (arms > 0 && vary > 0) {
    const nSp = Math.min(
      CFG.disc.max_spurs,
      Math.max(2, Math.round(vary * (2 + 3.5 * randF32(seed, STREAM_PHOTO_VARIATION, 1, 0)))),
    );
    const pMin = CFG.disc.spur_pitch_mult_min;
    const pSpan = CFG.disc.spur_pitch_mult_max - pMin;
    for (let i = 0; i < nSp; i++) {
      const b = 1 + i * 4;
      spurs.push({
        armK: Math.floor(randF32(seed, STREAM_PHOTO_VARIATION, 1, b) * arms) % arms,
        r0: 0.75 + 1.65 * randF32(seed, STREAM_PHOTO_VARIATION, 1, b + 1),
        length: 0.45 + 0.85 * randF32(seed, STREAM_PHOTO_VARIATION, 1, b + 2),
        pitchMult: pMin + pSpan * randF32(seed, STREAM_PHOTO_VARIATION, 1, b + 3),
      });
    }
  }
  return { arms: armList, spurs };
}

function barWinding(pitchRad: number, uLn: number, barTipPhase: number): number {
  const p0 = 0.5 * pitchRad;
  const uLim = 0.5;
  const b = (pitchRad * 0.5) / uLim;
  const uc = Math.min(uLn, uLim);
  const val = (Math.log(Math.sin(p0 + b * uc)) - Math.log(Math.max(Math.sin(p0), 1e-4))) / Math.max(b, 1e-5);
  return val + (uLn - uc) / Math.tan(pitchRad) + barTipPhase;
}

function armPhase(
  r: number,
  k: number,
  basePitchDeg: number,
  armR0: number,
  barActive: boolean,
  barAngleRad: number,
  barTipPhase: number,
  v: PhotoVariation,
): number {
  const av = v.arms[k % v.arms.length]!;
  const pRad = (Math.min(Math.max(basePitchDeg * av.pitchMult, 4), 62) * Math.PI) / 180;
  const uLn = Math.log(Math.max(r, armR0) / Math.max(armR0, 1e-3));
  let ph = 0;
  let ramp = 1;
  if (barActive) {
    ph = barWinding(pRad, uLn, barTipPhase) + barAngleRad;
    const t = Math.min(Math.max((r - armR0) / 0.6, 0), 1);
    ramp = t * t * (3 - 2 * t);
  } else {
    ph = uLn / Math.tan(pRad) + barAngleRad;
  }
  return ph + (av.phase + av.wig * Math.sin(r * av.wf + av.wp)) * ramp;
}

function armProfileAndMean(
  r: number,
  th: number,
  arms: number,
  basePitchDeg: number,
  armWidth: number,
  flocc: number,
  armR0: number,
  armInner: number,
  armTaper: number,
  barActive: boolean,
  barAngleRad: number,
  barTipPhase: number,
  seed: number,
  scaffoldOnly: boolean,
  v: PhotoVariation,
): [number, number] {
  if (arms < 1) return [0, 0];
  const per = (2 * Math.PI) / arms;
  const half = 0.5 * per;
  const w2 = Math.max(armWidth * armWidth, 1e-4);
  let fv = 0;
  let meanSum = 0;

  for (let k = 0; k < arms; k++) {
    const av = v.arms[k % v.arms.length]!;
    const fade = r > av.rmax ? Math.max(0, 1 - (r - av.rmax) / Math.max(armTaper, 1e-3)) : 1;
    meanSum += av.amp * fade * ((armWidth * 1.7724539) / (2 * arms));
    if (r <= av.rmax + armTaper) {
      const ph = armPhase(r, k, basePitchDeg, armR0, barActive, barAngleRad, barTipPhase, v);
      const x = wrapPi(th - ph - per * k) / half;
      const gk = Math.exp(-(x * x) / w2) * av.amp * fade;
      if (gk > fv) fv = gk;
    }
  }

  if (!scaffoldOnly) {
    for (const sp of v.spurs) {
      if (r < sp.r0 || r > sp.r0 + sp.length) continue;
      const basePh =
        armPhase(sp.r0, sp.armK, basePitchDeg, armR0, barActive, barAngleRad, barTipPhase, v) +
        per * sp.armK;
      const spP = (Math.min(Math.max(basePitchDeg * sp.pitchMult, 8), 68) * Math.PI) / 180;
      const adv = barActive
        ? barWinding(spP, Math.log(Math.max(r, armR0) / armR0), barTipPhase) -
          barWinding(spP, Math.log(Math.max(sp.r0, armR0) / armR0), barTipPhase)
        : Math.log(Math.max(r, 1e-3) / sp.r0) / Math.tan(spP);
      const ds = wrapPi(th - (basePh + adv)) / half;
      const gs =
        0.78 * Math.exp(-(ds * ds) / (0.45 * w2)) * (1 - (r - sp.r0) / Math.max(sp.length, 1e-3));
      if (gs > fv) fv = gs;
    }
    if (flocc > 0) {
      const ph0 = armPhase(r, 0, basePitchDeg, armR0, barActive, barAngleRad, barTipPhase, v);
      const nz = vnoise2d(r * 2.2 + 11, (th - ph0) * 1.6, seed, NoiseSaltPhoto.flocc);
      fv *= 1 - flocc + flocc * Math.max(0, (nz - 0.35) * 2.2);
    }
  }

  if (armInner > 0 && r < armInner) fv *= r / armInner;
  return [fv, Math.min(meanSum, 0.92)];
}

function buildPrugnielSimienCdf(
  sersicN: number,
  reProj: number,
): { rGrid: Float64Array; cdf: Float64Array; rhoNorm: Float64Array } {
  const nEff = Math.max(sersicN, 0.55);
  const pN = 1 - 0.6097 / nEff + 0.05463 / (nEff * nEff);
  const bN = 2 * nEff - 1 / 3 + 0.009876 / nEff;
  const re3d = CFG.bulge.r3d_to_re_ratio * Math.max(reProj, 0.08);
  const rCut = CFG.bulge.sersic_cut_re * Math.max(reProj, 0.08);
  const nPts = 1024;
  const rGrid = new Float64Array(nPts);
  const rhoUn = new Float64Array(nPts);
  const cum = new Float64Array(nPts);
  const rMin = 1e-3 * Math.max(reProj, 0.08);
  const logRatio = Math.log(rCut / rMin);
  for (let i = 0; i < nPts; i++) {
    const r = rMin * Math.exp((i / (nPts - 1)) * logRatio);
    rGrid[i] = r;
    const x = r / re3d;
    rhoUn[i] = Math.pow(x, -pN) * Math.exp(-bN * Math.pow(x, 1 / nEff));
    if (i > 0) {
      const rPrev = rGrid[i - 1] ?? r;
      const f0 = 4 * Math.PI * rPrev * rPrev * (rhoUn[i - 1] ?? 0);
      const f1 = 4 * Math.PI * r * r * (rhoUn[i] ?? 0);
      cum[i] = (cum[i - 1] ?? 0) + 0.5 * (f0 + f1) * (r - rPrev);
    }
  }
  const tot = Math.max(cum[nPts - 1] ?? 1, 1e-30);
  const cdf = new Float64Array(nPts);
  const rhoNorm = new Float64Array(nPts);
  for (let i = 0; i < nPts; i++) {
    cdf[i] = (cum[i] ?? 0) / tot;
    rhoNorm[i] = (rhoUn[i] ?? 0) / tot;
  }
  return { rGrid, cdf, rhoNorm };
}

function interpMonotone(x: number, xs: Float64Array, ys: Float64Array): number {
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if ((xs[mid] ?? 0) <= x) lo = mid;
    else hi = mid;
  }
  const x0 = xs[lo] ?? 0;
  const x1 = xs[hi] ?? 1;
  const t = Math.min(Math.max((x - x0) / Math.max(x1 - x0, 1e-18), 0), 1);
  return (ys[lo] ?? 0) * (1 - t) + (ys[hi] ?? 0) * t;
}

export interface GeneratedSplatBuffers {
  splats: Float32Array<ArrayBuffer>;
  residuals: Float32Array<ArrayBuffer>;
  count: number;
  ringREff: number;
  hRDust: number;
  hZDust: number;
}

export function generateProceduralSplats(p: ProceduralGalaxyParams): GeneratedSplatBuffers {
  const arms = Math.max(0, p.unrestricted ? p.arms : Math.min(p.arms, 6));
  const sersicN = Math.max(0.55, p.unrestricted ? p.sersicN : Math.min(p.sersicN, 6.0));
  const nRingsUser = Math.max(1, p.unrestricted ? p.nRings : 1);
  const lumTot = Math.max(p.intrinsicLum1e6LsunR, 1.0);

  let wBulge = Math.max(0, p.bulge);
  let wHalo = Math.max(0, p.halo);
  let wBar = p.bar > 0.05 ? Math.max(0, 0.2 * p.bar) : 0;
  let wRing = p.ring > 0.05 ? Math.max(0, 0.15 * p.ring) : 0;
  let wDisc = p.bulge < 0.9 ? Math.max(0, 1 - Math.min(0.96, wBulge + wHalo)) : 0;
  let wSf =
    p.scaffoldOnly || arms === 0 || p.knots <= 0.01 || p.bulge >= 0.9
      ? 0
      : Math.max(0, 0.11 * Math.min(p.knots, 1.0));
  const wSum = Math.max(wBulge + wHalo + wBar + wRing + wDisc + wSf, 1e-6);
  wBulge /= wSum;
  wHalo /= wSum;
  wBar /= wSum;
  wRing /= wSum;
  wDisc /= wSum;
  wSf /= wSum;

  const nTot = Math.max(64, Math.round(p.nStellar));
  const nSub = CFG.star_formation.subsplats_per_complex;
  let nComplex = 0;
  let nKnots = 0;
  if (wSf > 0) {
    nComplex = Math.max(
      arms * 2,
      Math.round(Math.min(arms, 6) * CFG.star_formation.complexes_per_arm * Math.max(0.25, Math.min(p.knots, 1.2))),
    );
    nKnots = Math.min(Math.round(nTot * 0.24), nComplex * nSub);
    nComplex = Math.max(1, Math.floor(nKnots / nSub));
    nKnots = nComplex * nSub;
  }

  const nMain = Math.max(32, nTot - nKnots);
  const wMainSum = Math.max(wBulge + wHalo + wBar + wRing + wDisc, 1e-6);
  let nBulge = Math.round(nMain * (wBulge / wMainSum));
  const nHalo = Math.round(nMain * (wHalo / wMainSum));
  const nBar = Math.round(nMain * (wBar / wMainSum));
  const nRing = Math.round(nMain * (wRing / wMainSum));
  let nDisc = Math.max(0, nMain - nBulge - nHalo - nBar - nRing);
  if (p.bulge >= 0.92 && nDisc < 8) {
    nBulge += nDisc;
    nDisc = 0;
  }

  const nDe = p.dust > 0.01 && p.nDustEmit > 0 ? Math.round(p.nDustEmit) : 0;
  const nFg = Math.max(0, Math.round(p.nFgStars));
  const totalCount = nBulge + nHalo + nBar + nRing + nDisc + nKnots + nDe + nFg;

  const splats = new Float32Array(new ArrayBuffer(totalCount * RADIATIVE_SPLAT_3D_FLOATS * 4));
  const residuals = new Float32Array(new ArrayBuffer(totalCount * SPLAT_RESIDUAL_FLOATS * 4));

  const barAngle = (p.barAngleDeg * Math.PI) / 180;
  const barActive = p.bar > 0.2 && p.barLen > 0.25;
  const hookU = CFG.bar_and_rings.bar_hook_u;
  const tipY = CFG.bar_and_rings.bar_tip_y;
  const barTipR = Math.hypot(1, tipY);
  const barTipPhase = Math.atan(tipY);
  const armR0 = barActive ? barTipR * p.barLen : Math.max(0.22, 0.55 * p.bulgeSize);
  const ringREff =
    barActive && p.ring > 0.1 ? CFG.bar_and_rings.inner_ring_to_bar_ratio * p.barLen : p.ringR;
  const varyAmt = p.scaffoldOnly ? 0 : 0.55;
  const variation = makePhotoVariation(p.seed, arms, varyAmt);

  let cursor = 0;
  let bolStellarSum = 0;

  const writeSplat = (
    x: number,
    y: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    thetaZ: number,
    lum: number,
    u0: number,
    u1: number,
    dustOrNeb: number,
    clsId: number,
    comp: number,
    flags: number,
  ): void => {
    const o = cursor * 16;
    const half = 0.5 * thetaZ;
    splats[o + 0] = x;
    splats[o + 1] = y;
    splats[o + 2] = z;
    splats[o + 3] = packPopulationWord(clsId, comp, SplatProvenance.PROCEDURAL_SCAFFOLD, flags);
    splats[o + 4] = sx;
    splats[o + 5] = sy;
    splats[o + 6] = sz;
    splats[o + 7] = dustOrNeb;
    splats[o + 8] = 0;
    splats[o + 9] = 0;
    splats[o + 10] = Math.sin(half);
    splats[o + 11] = Math.cos(half);
    splats[o + 12] = invSoftplus(lum);
    splats[o + 13] = packHalf2x16AsF32(u0, u1);
    splats[o + 14] = packHalf2x16AsF32(0, 0);
    splats[o + 15] = u32BitsAsF32(cursor);
    if (flags === 0) {
      bolStellarSum += lum * bolometricUvNirPerLr(u0, u1, dustOrNeb);
    }
    cursor++;
  };

  // 1. Equal-mass 3D Prugniel-Simien bulge
  if (nBulge > 0) {
    const ps = buildPrugnielSimienCdf(sersicN, Math.max(p.bulgeSize, 0.1));
    const flat = Math.min(Math.max(p.bulgeFlat, 0.32), 1.0);
    const lumEach = (lumTot * wBulge) / nBulge;
    const cb = Math.cos(barAngle);
    const sb = Math.sin(barAngle);
    for (let i = 0; i < nBulge; i++) {
      const ur = Math.min(Math.max(randF32(p.seed, STREAM_PHOTO_STELLAR, i, 0), 1e-6), 0.999999);
      const u1 = randF32(p.seed, STREAM_PHOTO_STELLAR, i, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_STELLAR, i, 2);
      const r = interpMonotone(ur, ps.cdf, ps.rGrid);
      const rhoLoc = interpMonotone(r, ps.rGrid, ps.rhoNorm);
      const sig = Math.min(
        Math.max(
          CFG.bulge.density_scale_kappa * Math.pow(Math.max(nBulge * rhoLoc, 1e-12), -1 / 3),
          CFG.bulge.min_sigma_scale,
        ),
        CFG.bulge.max_sigma_scale,
      );
      const cosT = 2 * u1 - 1;
      const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
      const phi = 2 * Math.PI * u2;
      const x = r * sinT * Math.cos(phi);
      const y = r * sinT * Math.sin(phi);
      let z = r * cosT * flat;
      if (barActive && p.bar > 0.3) {
        const xb = x * cb + y * sb;
        const tp = Math.min(Math.abs(xb) / Math.max(1.1 * p.barLen, 0.2), 1.0);
        z *= 1 + CFG.bulge.peanut_vertical_amp * p.bar * tp * (1 - tp);
      }
      const lgR = Math.min(Math.max(Math.log10(Math.max(r / Math.max(p.bulgeSize, 0.08), 0.08)), -1.2), 1.0);
      const logZ = Math.min(
        Math.max(CFG.bulge.mean_log10_z_solar + CFG.bulge.radial_log_z_grad_dex * lgR, -1.45),
        0.25,
      );
      writeSplat(
        x,
        y,
        z,
        sig,
        sig,
        sig * Math.max(flat, 0.45),
        phi,
        lumEach,
        CFG.bulge.mean_log10_age_yr,
        logZ,
        0,
        0,
        SplatComponent.BULGE,
        0,
      );
    }
  }

  // 2. Halo
  if (nHalo > 0) {
    const lumEach = (lumTot * wHalo) / nHalo;
    for (let i = 0; i < nHalo; i++) {
      const idx = 100_000 + i;
      const u0 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 2);
      const r = -1.35 * Math.log(Math.max(1 - 0.94 * u0, 0.04));
      const cosT = 2 * u1 - 1;
      const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
      const phi = 2 * Math.PI * u2;
      const sc = 0.28 + 0.22 * r;
      writeSplat(
        r * sinT * Math.cos(phi),
        r * sinT * Math.sin(phi),
        0.72 * r * cosT,
        sc,
        sc,
        0.8 * sc,
        phi,
        lumEach,
        10.02,
        -0.95,
        0,
        0,
        SplatComponent.HALO,
        0,
      );
    }
  }

  // 3. Quartic hooked bar + ansae
  if (nBar > 0) {
    const cb = Math.cos(barAngle);
    const sb = Math.sin(barAngle);
    const lumEach = (lumTot * wBar) / nBar;
    for (let i = 0; i < nBar; i++) {
      const idx = 200_000 + i;
      const u0 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 2);
      const u3 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 3);
      const u4 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 4);
      const gy = boxMuller(u1, u2);
      const gz = boxMuller(u3, u4);

      const rawX = 2 * u0 - 1;
      let xb = Math.sign(rawX) * Math.pow(Math.abs(rawX), 0.82) * p.barLen;
      let yb = gy * (0.1 * p.barLen);
      const zb = gz * Math.max(0.035, 0.45 * p.thick);

      const isAnsa = u4 < CFG.bar_and_rings.ansae_fraction;
      if (isAnsa) {
        const sgn = xb >= 0 ? 1 : -1;
        xb = sgn * (0.94 * p.barLen) + gy * (0.05 * p.barLen);
        yb = gz * (0.055 * p.barLen);
      }
      const uh = Math.max(Math.abs(xb) / Math.max(p.barLen, 1e-3) - hookU, 0) / Math.max(1 - hookU, 1e-3);
      yb += Math.sign(xb) * (tipY * Math.pow(uh, 4) * p.barLen);
      const dyDx = uh > 0 ? ((4 * tipY) / Math.max(1 - hookU, 1e-3)) * Math.pow(uh, 3) : 0;
      const localAng = barAngle + Math.atan(dyDx);

      writeSplat(
        xb * cb - yb * sb,
        xb * sb + yb * cb,
        zb,
        isAnsa ? 0.08 * p.barLen : 0.14 * Math.max(p.barLen, 0.4),
        isAnsa ? 0.07 * p.barLen : 0.065 * Math.max(p.barLen, 0.4),
        Math.max(0.035, 0.45 * p.thick),
        localAng,
        lumEach,
        9.82,
        0.04,
        0,
        0,
        SplatComponent.BAR,
        0,
      );
    }
  }

  // 4. Inner + outer resonance rings
  if (nRing > 0) {
    const cb = Math.cos(barAngle);
    const sb = Math.sin(barAngle);
    const lumEach = (lumTot * wRing) / nRing;
    const hasOuter = !p.unrestricted && p.ring >= 0.55 && barActive;
    const rOut = Math.min(
      ringREff * CFG.bar_and_rings.outer_ring_to_inner_ratio,
      CFG.bar_and_rings.outer_ring_max_hr,
    );
    const across = (p.seed & 1) === 0;

    for (let i = 0; i < nRing; i++) {
      const idx = 300_000 + i;
      const u0 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 2);
      const u3 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 3);
      const gr = boxMuller(u1, u2);
      let phi = 2 * Math.PI * u0;
      if (!p.scaffoldOnly) {
        phi += 0.1 * (vnoise2d(Math.cos(phi) * 2.2, Math.sin(phi) * 2.2, p.seed, NoiseSaltPhoto.ring) - 0.5);
      }

      let r0 = ringREff;
      let ex = 1;
      let ey = 1;
      let wr = 0.04;
      if (p.unrestricted && nRingsUser > 1) {
        r0 = ringREff * (1 + 0.62 * (i % nRingsUser));
        wr = 0.045;
      } else if (hasOuter && u3 < 0.38) {
        r0 = rOut;
        wr = 0.048;
        if (across) ex = CFG.bar_and_rings.outer_ring_axis_ratio_q;
        else ey = CFG.bar_and_rings.outer_ring_axis_ratio_q;
      }
      const rr = r0 * (1 + gr * wr);
      const xrb = rr * Math.cos(phi) * ex;
      const yrb = rr * Math.sin(phi) * ey;
      const young = u2 < 0.45;
      writeSplat(
        xrb * cb - yrb * sb,
        xrb * sb + yrb * cb,
        (u3 - 0.5) * 0.7 * p.thick,
        0.12 + 0.05 * rr,
        0.05 + 0.02 * rr,
        Math.max(0.025, 0.38 * p.thick),
        phi + 0.5 * Math.PI + barAngle,
        lumEach,
        young ? 7.65 : 9.1,
        -0.05,
        u2 < 0.25 ? 0.18 : 0,
        young ? 1 : 0,
        SplatComponent.RING,
        0,
      );
    }
  }

  // 5. Spatial density-wave spiral disc (arm_mean normalised)
  if (nDisc > 0) {
    const lumEach = (lumTot * wDisc) / nDisc;
    const asEff = arms > 0 ? Math.min(Math.max(p.armStrength, 0), 0.94) : 0;
    const tStart = CFG.disc.taper_start_hr;
    const tEnd = CFG.disc.taper_end_hr;
    const armTaper = CFG.disc.arm_taper_hr;
    const armInner = 0.85 * armR0;
    const pitchRad = arms > 0 ? (Math.min(Math.max(p.pitchDeg, 4), 62) * Math.PI) / 180 : 0;
    const mWidthScale = arms > 0 ? Math.min(1, CFG.disc.arm_transverse_ref_m / arms) : 1;

    for (let i = 0; i < nDisc; i++) {
      const idx = 400_000 + i;
      let rAcc = 1;
      let thAcc = 0;
      let armVal = 0;
      for (let att = 0; att < 24; att++) {
        const dOff = att * 4;
        const u1 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, dOff);
        const u2 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, dOff + 1);
        const u3 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, dOff + 2);
        const u4 = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, dOff + 3);
        const rc = -Math.log(Math.max(u1 * u2, 1e-6));
        const thc = 2 * Math.PI * u3;
        if (att === 23) {
          rAcc = Math.min(Math.max(rc, 0.05), tEnd);
          thAcc = thc;
          break;
        }
        if (rc > tEnd) continue;
        const tt = Math.min(Math.max((rc - tStart) / Math.max(tEnd - tStart, 1e-3), 0), 1);
        const keepOuter = rc > tStart ? 1 - tt * tt * (3 - 2 * tt) : 1;
        let prob = keepOuter;
        let av = 0;
        if (arms > 0 && asEff > 0) {
          const [fv, fm] = armProfileAndMean(
            rc,
            thc,
            arms,
            p.pitchDeg,
            p.armWidth,
            p.flocc,
            armR0,
            armInner,
            armTaper,
            barActive,
            barAngle,
            barTipPhase,
            p.seed,
            p.scaffoldOnly,
            variation,
          );
          av = fv;
          const denom = 1 - asEff + asEff * fm;
          const peakEnv = 1 - asEff + asEff * 1.05;
          const pArm = (((1 - asEff) + asEff * fv) / Math.max(denom, 0.08)) * ((1 - asEff + 0.25 * asEff) / peakEnv);
          prob = keepOuter * Math.min(Math.max(pArm, 0), 1);
        }
        if (u4 < prob) {
          rAcc = rc;
          thAcc = thc;
          armVal = av;
          break;
        }
      }

      const uz = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 97);
      const ut = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 98);
      const uy = randF32(p.seed, STREAM_PHOTO_STELLAR, idx, 99);
      const isThick = ut > CFG.disc.thin_layer_fraction;
      const hzBase = isThick ? CFG.disc.thick_layer_scale_mult * p.thick : 0.65 * p.thick;
      const hzLoc = hzBase * (1 + CFG.disc.flare_slope * rAcc);
      const zSgn = uz >= 0.5 ? 1 : -1;
      const zU = Math.min(Math.max(2 * Math.abs(uz - 0.5), 1e-4), 0.995);
      const zD = Math.min(Math.max(zSgn * -Math.log(1 - zU) * 0.55 * hzLoc, -0.55), 0.55);

      const onArm = armVal > 0.35;
      const sAlong = onArm ? 0.14 + 0.11 * rAcc : 0.16 + 0.13 * rAcc;
      const sAcross = onArm ? (0.065 + 0.055 * rAcc) * mWidthScale : 0.13 + 0.1 * rAcc;
      const sZ = Math.min(Math.max(0.6 * hzLoc, 0.022), 0.18);

      const tRad = Math.min(Math.max(rAcc / 3.2, 0), 1);
      const ageDisc = (1 - tRad) * CFG.disc.inner_log10_age_yr + tRad * CFG.disc.outer_log10_age_yr;
      const isYoung = !isThick && armVal > 0.48 && uy < 0.3 + 0.55 * armVal;
      const ageFinal = isYoung
        ? CFG.disc.young_arm_log10_age_yr + 0.45 * (1 - armVal)
        : isThick
          ? 9.95
          : ageDisc;
      const zMet = isThick
        ? -0.45
        : (1 - tRad) * CFG.disc.inner_log10_z_solar + tRad * CFG.disc.outer_log10_z_solar;

      writeSplat(
        rAcc * Math.cos(thAcc),
        rAcc * Math.sin(thAcc),
        zD,
        sAlong,
        sAcross,
        sZ,
        thAcc + 0.5 * Math.PI - pitchRad,
        lumEach,
        ageFinal,
        zMet,
        isYoung ? 0.14 * armVal : 0,
        isYoung ? 1 : 0,
        SplatComponent.DISC,
        0,
      );
    }
  }

  // 6. Hierarchical star-forming complexes
  if (nKnots > 0 && nComplex > 0 && arms > 0) {
    const per = (2 * Math.PI) / arms;
    const rMinSf = Math.max(armR0 * 1.02, 0.35);
    const pitchRad = (Math.min(Math.max(p.pitchDeg, 4), 62) * Math.PI) / 180;
    const mScale = Math.min(1, CFG.disc.arm_transverse_ref_m / arms);

    const rcArr = new Float32Array(nComplex);
    const phcArr = new Float32Array(nComplex);
    const zcArr = new Float32Array(nComplex);
    for (let c = 0; c < nComplex; c++) {
      const k = c % arms;
      const av = variation.arms[k % variation.arms.length]!;
      const u0 = randF32(p.seed, STREAM_PHOTO_KNOTS, c, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_KNOTS, c, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_KNOTS, c, 2);
      const rk = rMinSf + (av.rmax - rMinSf) * Math.pow(u0, 0.78);
      rcArr[c] = rk;
      phcArr[c] =
        armPhase(rk, k, p.pitchDeg, armR0, barActive, barAngle, barTipPhase, variation) +
        per * k +
        (u1 - 0.5) * 0.2 * mScale;
      zcArr[c] = (u2 - 0.5) * 0.35 * p.thick;
    }

    const lRaw = new Float64Array(nKnots);
    let lSum = 0;
    const alphaP = Math.max(CFG.star_formation.pareto_luminosity_alpha, 1.25);
    for (let i = 0; i < nKnots; i++) {
      const su3 = randF32(p.seed, STREAM_PHOTO_KNOTS, 10_000 + i, 3);
      const isCore = i % nSub < 2;
      const lr = Math.pow(Math.max(1 - 0.94 * su3, 0.05), -1 / (alphaP - 1)) * (isCore ? 1.4 : 0.85);
      lRaw[i] = lr;
      lSum += lr;
    }
    const lRef = Math.max(lSum / nKnots, 1e-6) * 2.5;

    for (let i = 0; i < nKnots; i++) {
      const sIdx = 10_000 + i;
      const pc = Math.floor(i / nSub);
      const isCore = i % nSub < 2;
      const su0 = randF32(p.seed, STREAM_PHOTO_KNOTS, sIdx, 0);
      const su1 = randF32(p.seed, STREAM_PHOTO_KNOTS, sIdx, 1);
      const su2 = randF32(p.seed, STREAM_PHOTO_KNOTS, sIdx, 2);
      const su3 = randF32(p.seed, STREAM_PHOTO_KNOTS, sIdx, 3);
      const g0 = boxMuller(su0, su1);
      const g1 = boxMuller(su2, su3);

      const dphi = (isCore
        ? CFG.star_formation.hii_core_downstream_rad
        : CFG.star_formation.ob_assoc_downstream_rad) * mScale;
      const rc = rcArr[pc] ?? 1;
      const ph = (phcArr[pc] ?? 0) + dphi;
      const psi = ph + 0.5 * Math.PI - pitchRad;
      const tx = Math.cos(psi);
      const ty = Math.sin(psi);
      const alongD = g0 * (isCore ? 0.035 : 0.11);
      const acrossD = g1 * (isCore ? 0.018 : 0.048) * mScale;

      const lum = (lumTot * wSf * (lRaw[i] ?? 0)) / Math.max(lSum, 1e-12);
      const relSz = Math.min(Math.sqrt((lRaw[i] ?? 1) / lRef), 2.2);
      const sAlong = isCore ? 0.024 + 0.025 * relSz : 0.055 + 0.05 * relSz;
      const sAcross = (isCore ? 0.018 + 0.018 * relSz : 0.03 + 0.028 * relSz) * mScale;
      const tRk = Math.min(Math.max(rc / 3.2, 0), 1);

      writeSplat(
        rc * Math.cos(ph) + alongD * tx - acrossD * ty,
        rc * Math.sin(ph) + alongD * ty + acrossD * tx,
        (zcArr[pc] ?? 0) + (su2 - 0.5) * 0.22 * p.thick,
        sAlong,
        sAcross,
        Math.max(0.015, 0.22 * p.thick),
        psi,
        lum,
        isCore ? CFG.star_formation.hii_log10_age_yr : CFG.star_formation.ob_assoc_log10_age_yr + 0.35 * su0,
        (1 - tRk) * 0.05 + tRk * -0.3,
        isCore ? CFG.star_formation.hii_nebular_fraction : CFG.star_formation.ob_nebular_fraction,
        2,
        SplatComponent.CLUMP,
        0,
      );
    }
  }

  // 7. Draine & Li (2007) G_dust emission splats balanced against absorbed bolometric luminosity
  const hRDust = CFG.dust.h_r_dust_to_star_ratio;
  const hZDust = Math.max(0.02, CFG.dust.h_z_dust_to_thin_ratio * 0.65 * p.thick);
  if (nDe > 0) {
    // Global absorbed fraction estimate matching 12-direction optical depth scale
    const kV = attenuationKLambda(0.55);
    const tauEff = 1.65 * p.dust * kV;
    const fAbs = Math.min(Math.max(1 - Math.exp(-tauEff), 0.01), 0.92);
    const absorbedBol = bolStellarSum * fAbs;

    const pitchRad = arms > 0 ? (Math.min(Math.max(p.pitchDeg, 4), 62) * Math.PI) / 180 : 0;
    const xs = new Float32Array(nDe);
    const ys = new Float32Array(nDe);
    const zs = new Float32Array(nDe);
    const armDs = new Float32Array(nDe);
    const uLocs = new Float64Array(nDe);
    let uSum = 0;

    for (let i = 0; i < nDe; i++) {
      const u0 = randF32(p.seed, STREAM_PHOTO_DUST, i, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_DUST, i, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_DUST, i, 2);
      const u3 = randF32(p.seed, STREAM_PHOTO_DUST, i, 3);

      const r = Math.min(Math.max(-hRDust * Math.log(Math.max(u0 * u1, 1e-5)), 0.12), 3.9);
      let phi = 2 * Math.PI * u2;
      if (arms > 0 && p.armStrength > 0 && u3 < 0.62) {
        const k = i % arms;
        const cotP = 1 / Math.tan(pitchRad);
        const r0a = barActive ? Math.max(0.85 * p.barLen, 0.25) : 0.25;
        phi =
          (2 * Math.PI * k) / arms +
          cotP * Math.log(Math.max(r, 0.25) / r0a) -
          0.14 +
          (u2 - 0.5) * 0.22;
      }
      const zSgn = u3 >= 0.5 ? 1 : -1;
      const zU = Math.min(Math.max(2 * Math.abs(u3 - 0.5), 1e-4), 0.99);
      let z = Math.min(Math.max(zSgn * -Math.log(1 - zU) * hZDust, -0.55), 0.55);
      if (!p.scaffoldOnly) {
        const n3 = fbm3d(r * Math.cos(phi) * 2.4, r * Math.sin(phi) * 2.4, z * 8.0, p.seed);
        z *= 0.7 + 0.6 * n3;
      }
      xs[i] = r * Math.cos(phi);
      ys[i] = r * Math.sin(phi);
      zs[i] = z;

      const [av] =
        arms > 0 && p.armStrength > 0
          ? armProfileAndMean(
              r,
              phi,
              arms,
              p.pitchDeg,
              p.armWidth,
              p.flocc,
              armR0,
              0.85 * armR0,
              CFG.disc.arm_taper_hr,
              barActive,
              barAngle,
              barTipPhase,
              p.seed,
              p.scaffoldOnly,
              variation,
            )
          : [0, 0];
      armDs[i] = av;
      const uRad = CFG.dust.umin_inner * Math.exp(-r / 1.45) + CFG.dust.umin_outer;
      const uLoc = Math.min(Math.max(uRad * (1 + 1.8 * av), 0.12), 24.0);
      uLocs[i] = uLoc;
      uSum += uLoc;
    }

    for (let i = 0; i < nDe; i++) {
      const x = xs[i] ?? 0;
      const y = ys[i] ?? 0;
      const z = zs[i] ?? 0;
      const r = Math.hypot(x, y);
      const th = Math.atan2(y, x);
      const av = armDs[i] ?? 0;
      const uLoc = uLocs[i] ?? 1;
      const lumIr = (absorbedBol * uLoc) / Math.max(uSum, 1e-12);
      const qPah =
        av > 0.65
          ? 0.65 * CFG.dust.default_q_pah + 0.35 * CFG.dust.hii_core_q_pah
          : CFG.dust.default_q_pah;
      const gammaPdr = av > 0.45 ? CFG.dust.pdr_gamma_arm * av : CFG.dust.pdr_gamma_diffuse;

      writeSplat(
        x,
        y,
        z,
        0.14 + 0.07 * r,
        0.08 + 0.04 * r,
        Math.max(0.025, 1.35 * hZDust),
        th + 0.5 * Math.PI - pitchRad,
        lumIr,
        qPah,
        Math.log10(uLoc),
        gammaPdr,
        3,
        SplatComponent.DUST_EMISSION,
        SplatFlags.IS_DUST_EMISSION,
      );
    }
  }

  // 8. Foreground Milky Way PSF/masking test stars
  if (nFg > 0) {
    const fMin = CFG.foreground_stars.rel_flux_min;
    const fMax = CFG.foreground_stars.rel_flux_max;
    for (let i = 0; i < nFg; i++) {
      const u0 = randF32(p.seed, STREAM_PHOTO_FGSTARS, i, 0);
      const u1 = randF32(p.seed, STREAM_PHOTO_FGSTARS, i, 1);
      const u2 = randF32(p.seed, STREAM_PHOTO_FGSTARS, i, 2);
      const u3 = randF32(p.seed, STREAM_PHOTO_FGSTARS, i, 3);
      const lumFg = lumTot * fMin * Math.pow(fMax / Math.max(fMin, 1e-6), u2);
      writeSplat(
        (u0 - 0.5) * 5.2,
        (u1 - 0.5) * 5.2,
        CFG.foreground_stars.front_z_offset_hr,
        0.009,
        0.009,
        0.009,
        0,
        lumFg,
        8.5 + 1.6 * u3,
        0.0,
        0.0,
        4,
        SplatComponent.FOREGROUND_STAR,
        SplatFlags.IS_FOREGROUND_STAR,
      );
    }
  }

  return {
    splats,
    residuals,
    count: cursor,
    ringREff,
    hRDust,
    hZDust,
  };
}
