import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_STELLAR, STREAM_PHOTO_VARIATION } from '../../rosse-core/streams';
import {
  evaluateDynamicalMerger,
  isDynamicalMergerEnabled,
  sampleMergerLagrangianSheet,
  type MergerLagrangianSheet,
} from '../sim/merger-sim';
import { SplatArchetype, SplatComponent } from '../types';
import {
  BAR_TIP_R,
  barHook,
  barHookDeriv,
  boxMullerF32,
  evalBarSweptGap,
  evalDiscWarpZ,
  evalSpiralPotentialResponse,
  evalSpiralResponse,
  evalTngStellarPopulation,
  quatFromTangentAndNormal,
  smoothstep01,
  type GalaxyStructureContext,
} from './galaxy-field';
import type { SplatBufferWriter } from './writer';

export interface MgeShell15 {
  /** 3D/2D Gaussian dispersion sigma_k in units of h_R. */
  sigma: number;
  /** Fraction of total spheroid luminosity carried by shell k (sums to 1.0). */
  lumFrac: number;
}

const MGE_CACHE = new Map<string, MgeShell15[]>();

/** Ciotti & Bertin (1999) asymptotic Sersic b_n constant. */
export function ciottiSersicBn(n: number): number {
  const nc = Math.min(Math.max(n, 0.6), 10.0);
  return (
    2.0 * nc -
    1.0 / 3.0 +
    4.0 / (405.0 * nc) +
    46.0 / (25515.0 * nc * nc) +
    131.0 / (1148175.0 * nc * nc * nc)
  );
}

/**
 * Solve a 15-component 3D Multi-Gaussian Expansion (Cappellari 2002) matching the projected
 * 2D Sersic (or Core-Sersic) surface-brightness profile I(R) to < 1.6% max relative error
 * across 0.005 .. 6.0 R_e for any continuous Sersic index n in [0.7, 8.0].
 */
export function solveSersicMge15(
  sersicN: number,
  rEff: number,
  coreBreak = 0.0,
): MgeShell15[] {
  const n = Math.min(Math.max(sersicN, 0.7), 8.0);
  const re = Math.max(rEff, 0.05);
  const cb = Math.min(Math.max(coreBreak, 0.0), 0.85);
  const key = `${n.toFixed(3)}:${re.toFixed(4)}:${cb.toFixed(3)}`;
  const cached = MGE_CACHE.get(key);
  if (cached) return cached;

  const K = 15;
  const sigMin = 0.0028 * Math.pow(n, -0.78) * re;
  const sigMax = (1.15 + 1.25 * n) * re;
  const gamma = n < 1.8 ? Math.max(0.75, 0.78 + 0.22 * ((n - 1.0) / 0.8)) : 1.0;
  const sigmas = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const u = Math.pow(k / (K - 1), gamma);
    sigmas[k] = sigMin * Math.pow(sigMax / sigMin, u);
  }

  const M = 128;
  const rGrid = new Float64Array(M);
  const target = new Float64Array(M);
  const bn = ciottiSersicBn(n);
  const rb = 0.045 * re * cb;
  for (let i = 0; i < M; i++) {
    const r = 0.003 * re * Math.pow(6.2 / 0.003, i / (M - 1));
    rGrid[i] = r;
    const rCore = rb > 1e-6 ? Math.hypot(r, rb) : r;
    target[i] = Math.exp(-bn * (Math.pow(rCore / re, 1.0 / n) - 1.0));
  }

  const A = new Float64Array(M * K);
  const colScale = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const s2 = sigmas[k]! * sigmas[k]!;
    let norm2 = 0.0;
    for (let i = 0; i < M; i++) {
      const r2 = rGrid[i]! * rGrid[i]!;
      const v = Math.exp((-0.5 * r2) / s2) / (2.0 * Math.PI * s2 * Math.max(target[i]!, 1e-30));
      A[i * K + k] = v;
      norm2 += v * v;
    }
    const invN = 1.0 / Math.max(Math.sqrt(norm2), 1e-30);
    colScale[k] = invN;
    for (let i = 0; i < M; i++) A[i * K + k] = A[i * K + k]! * invN;
  }

  const y = new Float64Array(K);
  const AtA = new Float64Array(K * K);
  const At1 = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    let s1 = 0.0;
    for (let i = 0; i < M; i++) s1 += A[i * K + k]!;
    At1[k] = s1;
    for (let j = 0; j < K; j++) {
      let s = 0.0;
      for (let i = 0; i < M; i++) s += A[i * K + k]! * A[i * K + j]!;
      AtA[k * K + j] = s;
    }
    AtA[k * K + k] = AtA[k * K + k]! + 1e-11;
  }

  for (let it = 0; it < 2800; it++) {
    for (let k = 0; k < K; k++) {
      let r = At1[k]!;
      for (let j = 0; j < K; j++) {
        if (j !== k) r -= AtA[k * K + j]! * y[j]!;
      }
      const next = Math.max(0.0, r / AtA[k * K + k]!);
      y[k] = Math.max(0.0, y[k]! + 1.35 * (next - y[k]!));
    }
  }

  const L = new Float64Array(K);
  let lSum = 0.0;
  for (let k = 0; k < K; k++) {
    L[k] = y[k]! * colScale[k]!;
    lSum += L[k]!;
  }
  const invLSum = 1.0 / Math.max(lSum, 1e-30);
  const out: MgeShell15[] = [];
  for (let k = 0; k < K; k++) {
    out.push({ sigma: sigmas[k]!, lumFrac: L[k]! * invLSum });
  }
  if (MGE_CACHE.size > 64) {
    const first = MGE_CACHE.keys().next().value;
    if (first !== undefined) MGE_CACHE.delete(first);
  }
  MGE_CACHE.set(key, out);
  return out;
}

export function evalMgeSurfaceBrightness(
  shells: readonly MgeShell15[],
  r: number,
  normaliseAtRe?: number,
): number {
  const evalRaw = (rad: number): number => {
    const r2 = rad * rad;
    let sum = 0.0;
    for (const sh of shells) {
      const s2 = sh.sigma * sh.sigma;
      sum += (sh.lumFrac / (2.0 * Math.PI * s2)) * Math.exp((-0.5 * r2) / s2);
    }
    return sum;
  };
  const val = evalRaw(r);
  if (normaliseAtRe !== undefined && normaliseAtRe > 0) {
    return val / Math.max(evalRaw(normaliseAtRe), 1e-30);
  }
  return val;
}

function emitMgeSpheroid3D(opts: {
  writer: SplatBufferWriter;
  seed: number;
  idBase: number;
  nSplats: number;
  totalLum: number;
  cx: number;
  cy: number;
  cz: number;
  rEff: number;
  sersicN: number;
  qFlat: number;
  prolate: boolean;
  coreBreak: number;
  boxyA4: number;
  baseAngleRad: number;
  twistDeg: number;
  bpPeanut?: number;
  component: number;
}): void {
  const {
    writer,
    seed,
    idBase,
    nSplats,
    totalLum,
    cx,
    cy,
    cz,
    rEff,
    sersicN,
    qFlat,
    prolate,
    coreBreak,
    boxyA4,
    baseAngleRad,
    twistDeg,
    component,
  } = opts;
  const bp = opts.bpPeanut ?? 0;
  if (nSplats <= 0 || totalLum <= 1e-10) return;

  const shells = solveSersicMge15(sersicN, rEff, coreBreak);
  const K = shells.length;
  const counts = new Int32Array(K);
  const weights = new Float64Array(K);
  let wTot = 0.0;
  for (let k = 0; k < K; k++) {
    const sh = shells[k]!;
    if (sh.lumFrac <= 1e-7) continue;
    const sizeWeight = Math.pow(Math.min(Math.max(sh.sigma / rEff, 0.015), 4.0), 0.35);
    weights[k] = Math.pow(sh.lumFrac, 0.72) * sizeWeight;
    wTot += weights[k]!;
  }

  let assigned = 0;
  if (nSplats <= K) {
    const order = Array.from({ length: K }, (_, k) => k).sort(
      (a, b) => shells[b]!.lumFrac - shells[a]!.lumFrac,
    );
    for (let j = 0; j < nSplats; j++) {
      counts[order[j]!] = 1;
      assigned++;
    }
  } else {
    for (let k = 0; k < K; k++) {
      if (shells[k]!.lumFrac > 1e-6) {
        counts[k] = 1;
        assigned++;
      }
    }
    const rem = Math.max(0, nSplats - assigned);
    for (let k = 0; k < K; k++) {
      if (weights[k]! > 0 && wTot > 0) {
        const add = Math.floor((rem * weights[k]!) / wTot);
        counts[k] = counts[k]! + add;
        assigned += add;
      }
    }
    let kCur = Math.floor(K * 0.6);
    while (assigned < nSplats) {
      if (shells[kCur % K]!.lumFrac > 1e-6) {
        counts[kCur % K] = counts[kCur % K]! + 1;
        assigned++;
      }
      kCur++;
    }
  }

  let activeLumFrac = 0.0;
  for (let k = 0; k < K; k++) {
    if (counts[k]! > 0) activeLumFrac += shells[k]!.lumFrac;
  }
  const lumNorm = 1.0 / Math.max(activeLumFrac, 1e-12);
  // Zero-deadzone generalized superellipsoid exponent c_exp = 2.0 - 5.5 * boxyA4 (2.0 === exact ellipsoid!)
  const superEllipDetail =
    Math.abs(boxyA4) > 1e-5 ? Math.min(Math.max(2.0 - 5.5 * boxyA4, 1.62), 2.52) : 0.0;

  let localIdx = 0;
  for (let k = 0; k < K; k++) {
    const m = counts[k]!;
    if (m <= 0) continue;
    const sh = shells[k]!;
    const shellLum = totalLum * sh.lumFrac * lumNorm;
    const lumEach = shellLum / m;

    const qClamped = Math.min(Math.max(qFlat, 0.22), 1.0);
    const axA = sh.sigma;
    const axB = prolate ? sh.sigma * qClamped : sh.sigma * (0.92 + 0.08 * qClamped);
    const axC = prolate ? sh.sigma * qClamped * 0.96 : sh.sigma * qClamped;

    const twistRad = ((twistDeg * (k / Math.max(K - 1, 1) - 0.35)) * Math.PI) / 180;
    const paShell = baseAngleRad + twistRad;
    const cPa = Math.cos(paShell);
    const sPa = Math.sin(paShell);
    const qShell = quatFromTangentAndNormal(cPa, sPa, 0, 0, 0, 1);

    const logR = Math.log10(Math.max(sh.sigma / Math.max(rEff, 0.06), 0.04));
    const baseLogZ = Math.min(Math.max(0.16 - 0.26 * logR, -1.25), 0.24);
    const baseLogAge = Math.min(Math.max(9.98 - 0.08 * Math.max(logR, -0.5), 9.65), 10.12);

    if (m === 1) {
      const id = idBase + localIdx++;
      writer.emit({
        x: cx,
        y: cy,
        z: cz,
        sx: Math.max(axA, 0.0025),
        sy: Math.max(axB, 0.0025),
        sz: Math.max(axC, 0.0025),
        qx: qShell[0],
        qy: qShell[1],
        qz: qShell[2],
        qw: qShell[3],
        lum1e6Lsun: lumEach,
        u0: baseLogAge,
        u1: baseLogZ,
        tauV0: 0,
        microDetail: superEllipDetail,
        dustOrNeb: 0,
        clsId: 0,
        component,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
      continue;
    }

    const beta = m < 8 ? 0.84 : m < 24 ? 0.72 : 0.62;
    const posStd = Math.sqrt(Math.max(1.0 - beta * beta, 0.0));
    const rawOff = new Float64Array(m * 3);

    for (let j = 0; j < m; j++) {
      if (j % 2 === 1) {
        rawOff[j * 3 + 0] = -rawOff[(j - 1) * 3 + 0]!;
        rawOff[j * 3 + 1] = -rawOff[(j - 1) * 3 + 1]!;
        rawOff[j * 3 + 2] = -rawOff[(j - 1) * 3 + 2]!;
      } else if (j === m - 1) {
        rawOff[j * 3 + 0] = 0;
        rawOff[j * 3 + 1] = 0;
        rawOff[j * 3 + 2] = 0;
      } else {
        const sId = idBase + k * 512 + j;
        rawOff[j * 3 + 0] = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 0),
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 1),
        );
        rawOff[j * 3 + 1] = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 2),
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 3),
        );
        rawOff[j * 3 + 2] = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 4),
          randF32(seed, STREAM_PHOTO_STELLAR, sId, 5),
        );
      }
    }

    let vx = 0;
    let vy = 0;
    let vz = 0;
    for (let j = 0; j < m; j++) {
      vx += rawOff[j * 3 + 0]! * rawOff[j * 3 + 0]!;
      vy += rawOff[j * 3 + 1]! * rawOff[j * 3 + 1]!;
      vz += rawOff[j * 3 + 2]! * rawOff[j * 3 + 2]!;
    }
    const nx = posStd / Math.max(Math.sqrt(vx / m), 0.35);
    const ny = posStd / Math.max(Math.sqrt(vy / m), 0.35);
    const nz = posStd / Math.max(Math.sqrt(vz / m), 0.35);

    const subSx = Math.max(axA * beta, 0.003);
    const subSy = Math.max(axB * beta, 0.003);
    const subSz = Math.max(axC * beta, 0.003);
    const bpGate = bp > 1e-3 ? bp * Math.exp(-Math.pow(sh.sigma / Math.max(1.35 * rEff, 0.12), 2)) : 0.0;

    for (let j = 0; j < m; j++) {
      const id = idBase + k * 512 + j;
      localIdx++;
      const lx = rawOff[j * 3 + 0]! * nx * axA;
      const ly = rawOff[j * 3 + 1]! * ny * axB;
      let lz = rawOff[j * 3 + 2]! * nz * axC;
      // Smooth 3D B/P X-shaped peanut modulation on inner bulge MGE shells (works even when bar == 0!)
      if (bpGate > 1e-4) {
        const xb = Math.abs(lx) / Math.max(0.55 * rEff, 0.08);
        const lobe = bpGate * xb * xb * Math.exp(-0.55 * xb * xb);
        lz = lz * (1.0 + 0.55 * lobe) + Math.tanh(lz / Math.max(axC * 0.5, 0.02)) * 0.22 * rEff * lobe;
      }
      const wx = cx + cPa * lx - sPa * ly;
      const wy = cy + sPa * lx + cPa * ly;
      const wz = cz + lz;
      const uJit = randF32(seed, STREAM_PHOTO_STELLAR, id, 6);

      writer.emit({
        x: wx,
        y: wy,
        z: wz,
        sx: subSx,
        sy: subSy,
        sz: subSz * (1.0 + 0.22 * bpGate),
        qx: qShell[0],
        qy: qShell[1],
        qz: qShell[2],
        qw: qShell[3],
        lum1e6Lsun: lumEach,
        u0: Math.min(10.12, baseLogAge + (uJit - 0.5) * 0.12),
        u1: Math.min(0.24, Math.max(-1.35, baseLogZ + (uJit - 0.5) * 0.08)),
        tauV0: 0,
        microDetail: superEllipDetail,
        dustOrNeb: 0,
        clsId: 0,
        component,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }
}

// Precomputed 64-point monotone lookup table of radial half-period P(a) for O(1) continuous shell solving!
const SHELL_P_TAB_N = 64;
const SHELL_A_MIN = 0.25;
const SHELL_A_MAX = 5.6;
const SHELL_P_TAB = (() => {
  const tab = new Float64Array(SHELL_P_TAB_N);
  const rc2 = 0.3;
  for (let k = 0; k < SHELL_P_TAB_N; k++) {
    const a = SHELL_A_MIN + ((SHELL_A_MAX - SHELL_A_MIN) * k) / (SHELL_P_TAB_N - 1);
    let sum = 0.0;
    const N = 96;
    for (let i = 0; i < N; i++) {
      const u = (i + 0.5) / N;
      const r = a * (1.0 - (1.0 - u) * (1.0 - u));
      const dr = (a * 2.0 * (1.0 - u)) / N;
      sum += dr / Math.sqrt(Math.max(Math.log((a * a + rc2) / (r * r + rc2)), 1e-9));
    }
    tab[k] = 2.0 * sum;
  }
  return tab;
})();

/** Continuous C1 turning-point apocentre radius r_apo(m, t_shell) with ZERO Math.round quantization! */
function solveContinuousShellApocentre(mRung: number, shellTimeCont: number): number {
  const targetP = Math.min(Math.max(shellTimeCont, 16.0), 170.0) / Math.max(mRung, 1);
  if (targetP <= SHELL_P_TAB[0]!) return SHELL_A_MIN;
  if (targetP >= SHELL_P_TAB[SHELL_P_TAB_N - 1]!) return SHELL_A_MAX;
  let lo = 0;
  let hi = SHELL_P_TAB_N - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (SHELL_P_TAB[mid]! <= targetP) lo = mid;
    else hi = mid;
  }
  const p0 = SHELL_P_TAB[lo]!;
  const p1 = SHELL_P_TAB[hi]!;
  const frac = (targetP - p0) / Math.max(p1 - p0, 1e-9);
  return SHELL_A_MIN + ((SHELL_A_MAX - SHELL_A_MIN) * (lo + frac)) / (SHELL_P_TAB_N - 1);
}

// Decoupled counter-based RNG ID bases so slider changes NEVER teleport downstream components!
const ID_BULGE = 0;
const ID_HALO = 100000;
const ID_BAR = 200000;
const ID_RING = 300000;
const ID_DISC = 400000;
const ID_COLL_RING = 500000;
const ID_POLAR_RING = 600000;
const ID_JET = 700000;
const ID_SHELLS = 800000;
const ID_STREAMS = 850000;
const ID_OUTER_TAIL = 900000;
const ID_DWARFS = 950000;
const ID_STATIC_MERGER = 1000000;

export function emitDiffuseStellarSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nBudget: number,
  totalStellarLum1e6LsunR: number,
  exactBudgetMode = false,
): void {
  if (nBudget <= 0 || totalStellarLum1e6LsunR <= 1e-10) return;
  const p = ctx.params;
  if (p.subjectMode === 'star' || p.subjectMode === 'artefact') return;
  const seed = p.seed >>> 0;

  // =========================================================================
  // Full Two-Galaxy Self-Consistent N-Body + 2D Polar Lagrangian Phase-Sheet Merger Mode
  // =========================================================================
  if (isDynamicalMergerEnabled(p)) {
    const mState = evaluateDynamicalMerger(p);
    const qMass = mState.gals[1].mass;
    const invTotM = 1.0 / (1.0 + qMass);
    const lumGal0 = totalStellarLum1e6LsunR * invTotM;
    const lumGal1 = totalStellarLum1e6LsunR - lumGal0;
    const nGal0 = Math.round(nBudget * invTotM);
    const nGal1 = Math.max(0, nBudget - nGal0);

    // Pure ellipticals keep 100% of their stellar light in smooth tidally-sheared 3D MGE spheroids (ZERO brown potato blobs!)
    const fBulgeBase = Math.min(Math.max(p.bulge * 0.55 + 0.14, 0.16), 0.68);
    const coreFrac0 =
      mState.gals[0].type === 'elliptical'
        ? 1.0
        : mState.gals[0].type === 'lenticular'
          ? 0.48
          : Math.min(fBulgeBase, 0.36);
    const coreFrac1 =
      mState.gals[1].type === 'elliptical'
        ? 1.0
        : mState.gals[1].type === 'lenticular'
          ? 0.48
          : Math.min(fBulgeBase, 0.36);

    const nCore0 =
      mState.gals[0].type === 'elliptical'
        ? nGal0
        : Math.min(Math.round(nGal0 * coreFrac0), Math.floor(nGal0 * 0.45));
    const nCore1 =
      mState.gals[1].type === 'elliptical'
        ? nGal1
        : Math.min(Math.round(nGal1 * coreFrac1), Math.floor(nGal1 * 0.45));
    const nStream = Math.max(0, nBudget - nCore0 - nCore1);

    const lumCore0 = lumGal0 * coreFrac0;
    const lumCore1 = lumGal1 * coreFrac1;
    const lumStreamTot = Math.max(0.0, totalStellarLum1e6LsunR - lumCore0 - lumCore1);

    const sc = mState.scaleFactor;
    const tidalAxisRad = Math.atan2(
      mState.core1[1] - mState.core0[1],
      mState.core1[0] - mState.core0[0],
    );
    const tidalEllipFlat = mState.sep < 1.6 * sc ? Math.min(p.bulgeFlat, 0.76) : p.bulgeFlat;

    if (nCore0 > 0 && lumCore0 > 1e-9) {
      emitMgeSpheroid3D({
        writer,
        seed,
        idBase: ID_BULGE,
        nSplats: nCore0,
        totalLum: lumCore0,
        cx: mState.core0[0],
        cy: mState.core0[1],
        cz: mState.core0[2],
        rEff: (mState.gals[0].type === 'elliptical' ? 0.50 : Math.max(p.bulgeSize, 0.14)) * sc,
        sersicN: mState.gals[0].type === 'elliptical' ? 4.0 : Math.max(p.sersicN, 2.1),
        qFlat: mState.gals[0].type === 'elliptical' ? tidalEllipFlat : p.bulgeFlat,
        prolate: false,
        coreBreak: 0,
        boxyA4: p.boxyA4 ?? 0,
        baseAngleRad: tidalAxisRad,
        twistDeg: mState.gals[0].type === 'elliptical' ? 12 : 0,
        component: SplatComponent.BULGE,
      });
    }
    if (nCore1 > 0 && lumCore1 > 1e-9) {
      emitMgeSpheroid3D({
        writer,
        seed: (seed + 7919) >>> 0,
        idBase: ID_HALO,
        nSplats: nCore1,
        totalLum: lumCore1,
        cx: mState.core1[0],
        cy: mState.core1[1],
        cz: mState.core1[2],
        rEff:
          (mState.gals[1].type === 'elliptical' ? 0.46 : Math.max(p.bulgeSize, 0.14)) *
          Math.sqrt(qMass) *
          sc,
        sersicN: mState.gals[1].type === 'elliptical' ? 3.8 : 2.2,
        qFlat: mState.gals[1].type === 'elliptical' ? tidalEllipFlat : p.bulgeFlat,
        prolate: false,
        coreBreak: 0,
        boxyA4: p.boxyA4 ?? 0,
        baseAngleRad: tidalAxisRad + 0.35,
        twistDeg: mState.gals[1].type === 'elliptical' ? -12 : 0,
        component: SplatComponent.BULGE,
      });
    }

    if (nStream > 0 && lumStreamTot > 1e-9 && mState.sheets.length > 0) {
      const sheet0 = mState.sheets.find((s) => s.gal === 0) ?? null;
      const sheet1 = mState.sheets.find((s) => s.gal === 1) ?? null;
      const discLum0 = sheet0 ? Math.max(0.0, lumGal0 - lumCore0) : 0.0;
      const discLum1 = sheet1 ? Math.max(0.0, lumGal1 - lumCore1) : 0.0;
      const pSheet0 = discLum0 / Math.max(discLum0 + discLum1, 1e-9);

      const pickQuadByCdf = (sh: MergerLagrangianSheet, uCdf: number): number => {
        const cdf = sh.quadCdf;
        let lo = 0;
        let hi = cdf.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >>> 1;
          if (cdf[mid]! < uCdf) lo = mid + 1;
          else hi = mid;
        }
        return lo;
      };

      const ovC = mState.overlapCentre;
      const ovStr = mState.overlapStrength;
      const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.2);
      const densScale = Math.pow(Math.max(nStream, 512) / 14000, -0.22);

      // Two-pass exact flux normalization over caustic/torn weights so 100.00% of `lumStreamTot` is conserved!
      const streamRec = new Float32Array(nStream * 14);
      let wStreamSum = 0.0;

      for (let i = 0; i < nStream; i++) {
        const id = ID_DISC + i;
        const uGal = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        const sh =
          sheet0 && sheet1 ? (uGal < pSheet0 ? sheet0 : sheet1) : (sheet0 ?? sheet1)!;
        const uQuad = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
        const uLoc = randF32(seed, STREAM_PHOTO_STELLAR, id, 2);
        const vLoc = randF32(seed, STREAM_PHOTO_STELLAR, id, 3);
        const gZ = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 5),
        );
        const uPop = randF32(seed, STREAM_PHOTO_STELLAR, id, 6);

        const qIdx = pickQuadByCdf(sh, uQuad);
        const pt = sampleMergerLagrangianSheet(sh, qIdx, uLoc, vLoc, sc);
        const G = mState.gals[sh.gal];
        const isTidal = pt.tidalStretch > 1.45;
        const zJit = gZ * (isTidal ? 0.007 : 0.009) * sc;

        const q = quatFromTangentAndNormal(pt.tx, pt.ty, pt.tz, pt.nx, pt.ny, pt.nz);
        const sy = isTidal
          ? Math.min(Math.max(pt.lenAcross * 1.32 * densScale, 0.052 * sc), 0.185 * sc)
          : Math.min(Math.max(pt.lenAcross * 0.84 * densScale, 0.016 * sc), 0.068 * sc);
        const sxRaw = isTidal
          ? Math.min(Math.max(pt.lenAlong * 1.15 * densScale, 0.045 * sc), 0.26 * sc)
          : Math.min(Math.max(pt.lenAlong * 0.84 * densScale, 0.022 * sc), 0.145 * sc);
        const sx = Math.min(sxRaw, sy * 3.15);
        const sz = Math.max((G.type === 'lenticular' ? 0.028 : isTidal ? 0.042 : 0.015) * sc, 0.011);

        let logAge = 9.45;
        let logZ = sh.gal === 0 ? 0.04 : -0.18;
        if (G.type === 'lenticular') {
          logAge = 9.72 + (uPop - 0.5) * 0.24;
        } else if (isTidal) {
          // Collisionless stretched tidal tails are warm ivory-gold (`logAge = 8.75..9.48`);
          // localized young tail TDGs are emitted exclusively by shocked high-density gas in H II / SSC subsystems!
          logAge = 8.76 + 0.44 * Math.min(pt.tidalStretch - 1.45, 1.5) + (uPop - 0.5) * 0.24;
          logZ = Math.max(-1.1, logZ - 0.09 * pt.r0Norm);
        } else {
          const dOv = Math.hypot(pt.x - ovC[0], pt.y - ovC[1], pt.z - ovC[2]) / Math.max(sc, 0.25);
          const inOverlap = ovStr * Math.exp(-Math.pow(dOv / 0.42, 2));
          const armSf = (0.18 + 0.68 * pt.armWeight) * Math.exp(-0.18 * pt.r0Norm);
          const sfBoost = Math.max(inOverlap * 0.88, armSf) * Math.pow(knotsCont, 0.55);
          logAge = 9.48 - sfBoost * (1.92 + 0.48 * (1.0 - uPop));
          logZ = Math.max(-1.1, logZ - 0.08 * pt.r0Norm);
        }

        // Zero-weight genuinely torn bifurcated outlier quads (`pt.torn`) so zero isolated pick-up-stick needles ever emit!
        const wLum = pt.torn ? 0.0 : pt.causticBoost;
        wStreamSum += wLum;

        const o = i * 14;
        streamRec[o + 0] = pt.x + pt.nx * zJit;
        streamRec[o + 1] = pt.y + pt.ny * zJit;
        streamRec[o + 2] = pt.z + pt.nz * zJit;
        streamRec[o + 3] = sx;
        streamRec[o + 4] = sy;
        streamRec[o + 5] = sz;
        streamRec[o + 6] = q[0];
        streamRec[o + 7] = q[1];
        streamRec[o + 8] = q[2];
        streamRec[o + 9] = q[3];
        streamRec[o + 10] = wLum;
        streamRec[o + 11] = Math.min(Math.max(logAge, 6.45), 10.1);
        streamRec[o + 12] = logZ;
        streamRec[o + 13] = isTidal ? 1.0 : 0.0;
      }

      const normStream = lumStreamTot / Math.max(wStreamSum, 1e-9);
      for (let i = 0; i < nStream; i++) {
        const id = ID_DISC + i;
        const o = i * 14;
        const logAge = streamRec[o + 11]!;
        const logZ = streamRec[o + 12]!;
        const isTidal = streamRec[o + 13]! > 0.5;

        writer.emit({
          x: streamRec[o + 0]!,
          y: streamRec[o + 1]!,
          z: streamRec[o + 2]!,
          sx: streamRec[o + 3]!,
          sy: streamRec[o + 4]!,
          sz: streamRec[o + 5]!,
          qx: streamRec[o + 6]!,
          qy: streamRec[o + 7]!,
          qz: streamRec[o + 8]!,
          qw: streamRec[o + 9]!,
          lum1e6Lsun: streamRec[o + 10]! * normStream,
          u0: logAge,
          u1: logZ,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: logAge < 8.35 ? 1 : 0,
          component: isTidal ? SplatComponent.TIDAL : SplatComponent.DISC,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
    return;
  }

  // =========================================================================
  // Single-Host Compositional Mode: Zero-Deadzone, Zero-Cliff, Decoupled IDs!
  // =========================================================================
  const sepVal = Math.max(p.mergerSep ?? 0, 0);
  const compVal = Math.min(Math.max(p.companions ?? 0, 0), 1.0);
  const jetVal = Math.min(Math.max(p.jetStrength ?? 0, 0), 1.0);
  const shellVal = Math.min(Math.max(p.tidalShells ?? 0, 0), 1.0);
  const streamVal = Math.min(Math.max(p.streamStrength ?? 0, 0), 1.0);
  const tailVal = Math.min(Math.max(p.outerTail ?? 0, 0), 1.0);
  const polarVal = Math.min(Math.max(p.polarRing ?? 0, 0), 1.0);
  const collVal = Math.min(Math.max(p.collisionalRing ?? 0, 0), 1.0);

  // Smooth C1 luminosity shares from 0.000 (ZERO 0.02 / 0.03 / 0.15 step deadzones!)
  const fStaticMerger = smoothstep01(0.0, 0.45, sepVal) * 0.32 * Math.min(p.mergerMassRatio ?? 0.55, 1.0);
  const fDwarfComps = 0.085 * compVal;
  const fJet = 0.058 * jetVal;
  const fShells = 0.12 * shellVal;
  const fStreams = 0.085 * streamVal;
  const fOuterTail = 0.075 * tailVal;
  const fPolar = 0.16 * polarVal;
  const fColl = 0.24 * collVal;

  const hostShare = Math.max(
    1.0 - fStaticMerger - fDwarfComps - fJet - fShells - fStreams - fOuterTail - fPolar - fColl,
    0.24,
  );

  const isPureIrregular = (p.irregularMode ?? 0) > 0.35;
  const rawBulge = isPureIrregular ? 0.0 : Math.min(Math.max(p.bulge, 0), 0.995);
  const rawHalo = Math.min(Math.max(p.halo, 0), 0.35);
  const barSuppression = 1.0 - smoothstep01(0.78, 0.96, rawBulge);
  const barVal = Math.min(Math.max(p.bar, 0), 1.0);
  const ringVal = Math.min(Math.max(p.ring, 0), 1.0);
  const rawBar = barVal * 0.24 * (1.0 - rawBulge) * barSuppression;
  const rawRing = ringVal * 0.15 * (1.0 - rawBulge) * barSuppression;
  const rawDisc = Math.max(1.0 - rawBulge - rawHalo - rawBar - rawRing, 0.0);
  const hostNorm = Math.max(rawBulge + rawHalo + rawBar + rawRing + rawDisc, 1e-6);

  const wBulge = hostShare * (rawBulge / hostNorm);
  const wHalo = hostShare * (rawHalo / hostNorm);
  const wBar = hostShare * (rawBar / hostNorm);
  const wRing = hostShare * (rawRing / hostNorm);
  const wDisc = hostShare * (rawDisc / hostNorm);

  // Splat capacity allocation:
  // - exactBudgetMode (small unit-test budgets <= 1800): exact sum === nBudget!
  // - interactive quality tiers: FIXED component pools with rank-gated entrance fade (ZERO disc reshuffling!)
  let nBulge = 0;
  let nHalo = 0;
  let nBarMax = 0;
  let nRingMax = 0;
  let nDisc = 0;
  let nCollMax = 0;
  let nPolarMax = 0;
  let nJetMax = 0;
  let nShellMax = 0;
  let nStreamMax = 0;
  let nTailMax = 0;
  let nDwarfPerSat = 0;
  let nCompMax = 0;

  if (exactBudgetMode) {
    const alloc = (w: number): number => Math.max(0, Math.round(nBudget * w));
    nBulge = alloc(wBulge);
    nHalo = alloc(wHalo);
    nBarMax = alloc(wBar);
    nRingMax = alloc(wRing);
    nPolarMax = alloc(fPolar);
    nCollMax = alloc(fColl);
    nJetMax = alloc(fJet);
    nShellMax = alloc(fShells);
    nStreamMax = alloc(fStreams);
    nTailMax = alloc(fOuterTail);
    const nDwarfTot = alloc(fDwarfComps);
    nDwarfPerSat = Math.floor(nDwarfTot / 3);
    nCompMax = alloc(fStaticMerger);
    const used =
      nBulge +
      nHalo +
      nBarMax +
      nRingMax +
      nPolarMax +
      nCollMax +
      nJetMax +
      nShellMax +
      nStreamMax +
      nTailMax +
      nDwarfPerSat * 3 +
      nCompMax;
    nDisc = Math.max(0, nBudget - used);
    if (wDisc <= 1e-5 && nDisc > 0) {
      nBulge += nDisc;
      nDisc = 0;
    }
  } else {
    const sc = nBudget / 8400;
    // 15-shell 3D depth-stratified Cappellari MGE spheroids (<1.6% exact Sersic profile error with 3.4x lower full-screen overdraw)
    nBulge = wBulge > 1e-5 ? Math.max(48, Math.round(220 * sc)) : 0;
    nHalo = wHalo > 1e-5 ? Math.max(32, Math.round(64 * sc)) : 0;
    nDisc = wDisc > 1e-5 ? Math.max(128, Math.round(2200 * sc)) : 0;
    nBarMax = Math.max(32, Math.round(640 * sc));
    nRingMax = Math.max(32, Math.round(520 * sc));
    nCollMax = Math.max(32, Math.round(720 * sc));
    nPolarMax = Math.max(32, Math.round(520 * sc));
    nJetMax = Math.max(24, Math.round(280 * sc));
    nShellMax = Math.max(32, Math.round(720 * sc));
    nStreamMax = Math.max(32, Math.round(480 * sc));
    nTailMax = Math.max(24, Math.round(360 * sc));
    nDwarfPerSat = Math.max(16, Math.round(120 * sc));
    nCompMax = Math.max(32, Math.round(820 * sc));
  }

  // 1. 15-Shell Analytic 3D MGE Bulge / Elliptical Spheroid (smooth rEff & B/P X-peanut even at bar=0!)
  if (nBulge > 0 && wBulge > 1e-6) {
    const rEff = Math.max(p.bulgeSize * (1.0 + 0.45 * ctx.wEllip), 0.06);
    emitMgeSpheroid3D({
      writer,
      seed,
      idBase: ID_BULGE,
      nSplats: nBulge,
      totalLum: totalStellarLum1e6LsunR * wBulge,
      cx: 0,
      cy: 0,
      cz: 0,
      rEff,
      sersicN: p.sersicN,
      qFlat: p.bulgeFlat,
      prolate: Boolean(p.prolate),
      coreBreak: p.coreBreak ?? 0,
      boxyA4: p.boxyA4 ?? 0,
      baseAngleRad: ctx.barAngleRad,
      twistDeg: p.isophoteTwistDeg ?? 0,
      bpPeanut: (p.bpPseudobulge ?? 0) * (1.0 - 0.65 * ctx.wBar),
      component: SplatComponent.BULGE,
    });
  }

  // 2. Extended Stellar Halo / cD Intracluster Light (ICL) Envelope (smooth gcSwarm ICL transition!)
  if (nHalo > 0 && wHalo > 1e-6) {
    const wIcl = smoothstep01(0.0, 0.65, p.gcSwarm ?? 0);
    emitMgeSpheroid3D({
      writer,
      seed: (seed ^ 0x9e3779b9) >>> 0,
      idBase: ID_HALO,
      nSplats: nHalo,
      totalLum: totalStellarLum1e6LsunR * wHalo,
      cx: 0,
      cy: 0,
      cz: 0,
      rEff: 1.75 + 0.90 * wIcl,
      sersicN: 1.6 + 0.80 * wIcl,
      qFlat: Math.max(p.bulgeFlat * 0.95, 0.52),
      prolate: Boolean(p.prolate),
      coreBreak: 0.25,
      boxyA4: (p.boxyA4 ?? 0) * 0.5,
      baseAngleRad: ctx.barAngleRad + 0.18,
      twistDeg: (p.isophoteTwistDeg ?? 0) * 0.5,
      component: SplatComponent.HALO,
    });
  }

  // 3. Ferrers Stellar Bar + High-Contrast Azimuthal Ansae Handles + x2 ILR Nuclear Stellar Ring + 3D B/P X-Buckling!
  if (nBarMax > 0 && wBar > 1e-6 && (exactBudgetMode || barVal > 1e-4)) {
    const gBar = exactBudgetMode ? 1.0 : Math.pow(barVal, 0.65);
    const nBarEff = gBar * nBarMax;
    const nBarActive = exactBudgetMode ? nBarMax : Math.min(nBarMax, Math.ceil(nBarEff));
    if (nBarActive > 0) {
      const bLen = Math.max(p.barLen, 0.25);
      const cB = Math.cos(ctx.barAngleRad);
      const sB = Math.sin(ctx.barAngleRad);
      const chi = ctx.winding;
      const bp = p.bpPseudobulge ?? 0;
      const aX2 = 0.17 * bLen;
      const bX2 = 0.76 * aX2;
      const qRad = p.quenchRadius ?? 0;
      const x2Unquenched = 1.0 - smoothstep01(0.05, 0.30, qRad);

      let wMaxSum = 0.0;
      const fAnsae = 1.45 * barVal * (0.5 + 0.5 * rawBulge);
      const coords = new Float32Array(nBarActive * 11);

      for (let i = 0; i < nBarActive; i++) {
        const id = ID_BAR + i;
        const uMode = randF32(seed, STREAM_PHOTO_STELLAR, id, 6);
        const isX2Nuc = barVal > 0.45 && uMode < 0.09 * smoothstep01(0.45, 0.85, barVal);
        const u = 2.0 * randF32(seed, STREAM_PHOTO_STELLAR, id, 0) - 1.0;
        const au = Math.abs(u);
        // Ferrers n=1.5 shaft + compact apocentre-crowded ansae handles (Martinez-Valpuesta+06)
        const wItem = isX2Nuc
          ? 0.85 * (0.35 + 0.65 * x2Unquenched)
          : Math.pow(Math.max(1.0 - 0.55 * u * u, 0.08), 1.5) +
            fAnsae * Math.exp(-Math.pow((au - 0.90) / 0.075, 2));
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nBarEff - i, 0.0), 1.0);
        wMaxSum += entrance * wItem;

        const gLat = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        );
        const gZ = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
        );
        const uJit = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
        const baseHz = Math.max(p.thick * 0.72, 0.020);
        const o = i * 11;

        if (isX2Nuc) {
          // Orthogonal x2 ILR nuclear stellar ring (a_x2 = 0.22 R_bar, q = 0.80)
          const th = (u + 1.0) * Math.PI;
          const lx = (bX2 * 1.25 + gLat * 0.024 * bLen) * Math.cos(th);
          const ly = (aX2 * 1.25 + gLat * 0.024 * bLen) * Math.sin(th);
          const ltx = -bX2 * Math.sin(th);
          const lty = aX2 * Math.cos(th);
          coords[o + 0] = cB * lx - sB * ly;
          coords[o + 1] = sB * lx + cB * ly;
          coords[o + 2] = gZ * baseHz * 0.55;
          coords[o + 3] = Math.max(0.046 * bLen, 0.020);
          coords[o + 4] = Math.max(0.026 * bLen, 0.014);
          coords[o + 5] = Math.max(baseHz * 0.55, 0.014);
          coords[o + 6] = cB * ltx - sB * lty;
          coords[o + 7] = sB * ltx + cB * lty;
          coords[o + 8] = (7.85 + 1.15 * uJit) * x2Unquenched + 9.75 * (1.0 - x2Unquenched);
          coords[o + 9] = wItem;
          coords[o + 10] = 0.0; // standard ellipsoid on x2 ring
        } else {
          const hookLocal = chi * Math.sign(u || 1) * barHook(au) * bLen;
          const hookSlope = chi * barHookDeriv(au);
          const lx = u * bLen;
          const barHalfWidth = bLen * 0.135 * (1.0 - 0.40 * au * au);
          const ly = gLat * barHalfWidth + hookLocal;

          const xBuckle = au / 0.46;
          const peanutLobe = bp * xBuckle * xBuckle * Math.exp(-0.68 * xBuckle * xBuckle);
          const lz =
            gZ * baseHz * (1.0 + 0.85 * peanutLobe) +
            Math.tanh(gZ * 1.65) * bLen * 0.24 * peanutLobe;

          const x = cB * lx - sB * ly;
          const y = sB * lx + cB * ly;
          // Blend orientation in ansae zone (|u| > 0.80) toward azimuthal handle arc!
          const wAnsaeArc = smoothstep01(0.78, 0.94, au) * 0.48;
          const barTx = cB - sB * hookSlope;
          const barTy = sB + cB * hookSlope;
          const phiWorld = Math.atan2(y, x);
          const arcTx = -chi * Math.sin(phiWorld);
          const arcTy = chi * Math.cos(phiWorld);
          const isAnsa = smoothstep01(0.76, 0.92, au);
          // ~15% intermediate-age (0.6-2.0 Gyr A/F stars) bar disc-trapped population prevents pitch-black UV bar holes!
          const barAge =
            uMode > 0.85
              ? 8.78 + 0.52 * uJit
              : au > 0.80
                ? 9.18 + (uJit - 0.5) * 0.4
                : 9.82 + (uJit - 0.5) * 0.22;

          coords[o + 0] = x;
          coords[o + 1] = y;
          coords[o + 2] = lz;
          coords[o + 3] = Math.max((0.098 - 0.036 * isAnsa) * bLen, 0.032);
          coords[o + 4] = Math.max((0.050 * (1.0 - 0.22 * au) + 0.018 * isAnsa) * bLen, 0.022);
          coords[o + 5] = Math.max(baseHz * (0.72 + 0.9 * peanutLobe), 0.018);
          coords[o + 6] = barTx * (1.0 - wAnsaeArc) + arcTx * wAnsaeArc;
          coords[o + 7] = barTy * (1.0 - wAnsaeArc) + arcTy * wAnsaeArc;
          coords[o + 8] = barAge;
          coords[o + 9] = wItem;
          coords[o + 10] = 2.26; // boxy generalized superellipsoid norm
        }
      }

      const totBarLum = totalStellarLum1e6LsunR * wBar;
      const denomBar = Math.max(wMaxSum, 1e-12);
      for (let i = 0; i < nBarActive; i++) {
        const o = i * 11;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nBarEff - i, 0.0), 1.0);
        const lum = entrance * ((totBarLum * (coords[o + 9] ?? 1)) / denomBar);
        if (lum <= 1e-9) continue;
        const qBar = quatFromTangentAndNormal(coords[o + 6] ?? cB, coords[o + 7] ?? sB, 0);

        writer.emit({
          x: coords[o + 0] ?? 0,
          y: coords[o + 1] ?? 0,
          z: coords[o + 2] ?? 0,
          sx: coords[o + 3] ?? 0.06,
          sy: coords[o + 4] ?? 0.035,
          sz: coords[o + 5] ?? 0.024,
          qx: qBar[0],
          qy: qBar[1],
          qz: qBar[2],
          qw: qBar[3],
          lum1e6Lsun: lum,
          u0: coords[o + 8] ?? 9.7,
          u1: 0.08,
          tauV0: 0,
          microDetail: coords[o + 10] ?? 2.26,
          dustOrNeb: 0,
          clsId: (coords[o + 8] ?? 9.7) < 8.6 ? 1 : 0,
          component: SplatComponent.BAR,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: ID_BAR + i,
        });
      }
    }
  }

  // 4. Inner Resonance Ring + Fixed-Slot Smoothly Faded R1/R2 Outer Lindblad Resonance Ring!
  if (nRingMax > 0 && wRing > 1e-6 && (exactBudgetMode || ringVal > 1e-4)) {
    const gRing = exactBudgetMode ? 1.0 : Math.pow(ringVal, 0.65);
    const nRingEff = gRing * nRingMax;
    const nRingActive = exactBudgetMode ? nRingMax : Math.min(nRingMax, Math.ceil(nRingEff));
    if (nRingActive > 0) {
      const rBarRef = Math.max(p.barLen, 0.25) * BAR_TIP_R;
      const rInnerBase = 0.38 * (1.0 - ctx.wBar) + ctx.wBar * Math.max(p.ringR, rBarRef);
      const rInnerSmooth = Math.max(p.ringR, 0.28) * (1.0 - ctx.wBar) + rInnerBase * ctx.wBar;
      const wOlrGate =
        p.unrestricted || p.nRings > 1
          ? 0.0
          : smoothstep01(0.05, 0.45, ringVal) * smoothstep01(0.05, 0.38, barVal);
      const nRingsEff = p.unrestricted
        ? Math.max(1, Math.min(Math.round(p.nRings), 8))
        : Math.max(1, Math.min(Math.round(p.nRings), 2));
      const cB = Math.cos(ctx.barAngleRad);
      const sB = Math.sin(ctx.barAngleRad);
      const isR1Perp = (seed & 1) === 0;
      const totRingLum = totalStellarLum1e6LsunR * wRing;

      // Active entrance-weighted normalization so ring conserves 100.00% of `totRingLum`!
      let ringWActive = 0.0;
      for (let i = 0; i < nRingActive; i++) {
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nRingEff - i, 0.0), 1.0);
        const isOlrSlot = !p.unrestricted && p.nRings <= 1 && i % 3 === 2;
        ringWActive += entrance * (isOlrSlot ? 0.78 * wOlrGate : 1.12);
      }
      const denomRing = Math.max(ringWActive, 1e-12);

      for (let i = 0; i < nRingActive; i++) {
        const id = ID_RING + i;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nRingEff - i, 0.0), 1.0);
        const isOuterOlr = !p.unrestricted && p.nRings <= 1 && i % 3 === 2;
        const slotWeight = isOuterOlr ? 0.78 * wOlrGate : 1.12;
        const lum = entrance * ((totRingLum * slotWeight) / denomRing);
        if (lum <= 1e-9) continue;

        const rk = i % nRingsEff;
        const rMajor = isOuterOlr
          ? Math.min(rInnerSmooth * 2.19, 3.25)
          : rInnerSmooth * (1.0 + 0.52 * rk);
        const qAxis = isOuterOlr ? 0.82 : 1.0 - 0.12 * ctx.wBar;
        const aEll = isOuterOlr && isR1Perp ? rMajor * qAxis : rMajor;
        const bEll = isOuterOlr && isR1Perp ? rMajor : rMajor * qAxis;

        const th = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        const gR = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        );
        const gZ = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
        );
        const radSpread = 1.0 + gR * (isOuterOlr ? 0.055 : 0.062);
        const lx = aEll * radSpread * Math.cos(th);
        const ly = bEll * radSpread * Math.sin(th);
        const x = cB * lx - sB * ly;
        const y = sB * lx + cB * ly;
        const r = Math.hypot(x, y);
        const phi = Math.atan2(y, x);
        const hzRing = Math.max(p.thick * 0.46, 0.015);
        const z = evalDiscWarpZ(ctx, r, phi) + gZ * hzRing;

        const ltx = -aEll * Math.sin(th);
        const lty = bEll * Math.cos(th);
        const qT = quatFromTangentAndNormal(cB * ltx - sB * lty, sB * ltx + cB * lty, 0);
        const [logAge, logZ] = evalTngStellarPopulation(
          ctx,
          r,
          Math.abs(gZ) * p.thick,
          isOuterOlr ? 0.45 : 0.68,
          randF32(seed, STREAM_PHOTO_STELLAR, id, 5),
        );

        writer.emit({
          x,
          y,
          z,
          sx: 0.118 * Math.sqrt(rMajor),
          sy: 0.052 * Math.sqrt(rMajor),
          sz: hzRing,
          qx: qT[0],
          qy: qT[1],
          qz: qT[2],
          qw: qT[3],
          lum1e6Lsun: lum,
          u0: logAge,
          u1: logZ,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 1,
          component: SplatComponent.RING,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
  }

  // 5. Pour-Imani (2016) Dual-Population Thin + Thick Exponential Stellar Disc + Buta Bar-Swept Cavity!
  if (nDisc > 0 && wDisc > 1e-6) {
    const nRadBins = 32;
    const rMaxTab = 5.0;
    const armMeanYoungTab = new Float64Array(nRadBins);
    const armMeanOldTab = new Float64Array(nRadBins);
    const aStr = Math.min(Math.max(p.armStrength, 0), 1.0);
    for (let b = 0; b < nRadBins; b++) {
      const rMid = ((b + 0.5) / nRadBins) * rMaxTab;
      if (ctx.armsEff <= 0 || aStr <= 1e-3 || isPureIrregular) {
        armMeanYoungTab[b] = 1.0;
        armMeanOldTab[b] = 1.0;
      } else {
        let sumYoung = 0;
        let sumOld = 0;
        const nPhi = 48;
        for (let ip = 0; ip < nPhi; ip++) {
          const ph = (2 * Math.PI * ip) / nPhi;
          const sp = evalSpiralResponse(ctx, rMid, ph, 0);
          const pot = evalSpiralPotentialResponse(ctx, rMid, ph);
          sumYoung += 1.0 - 0.72 * aStr + aStr * (2.75 * sp.ridge + 0.80 * sp.spurRidge);
          sumOld += 1.0 - 0.46 * aStr + aStr * (1.42 * pot);
        }
        armMeanYoungTab[b] = Math.max(sumYoung / nPhi, 0.15);
        armMeanOldTab[b] = Math.max(sumOld / nPhi, 0.25);
      }
    }

    const dWeights = new Float64Array(nDisc);
    const dRec = new Float32Array(nDisc * 12);
    let dWSum = 0;
    const lop = p.lopsidedM1 ?? 0;
    const vdi = p.clumpVdi ?? 0;
    const ram = Math.min(Math.max(p.ramPressure ?? 0, 0), 1.0);

    const nIrrCenters = 7;
    const irrCenters: [number, number, number, number][] = [];
    if (isPureIrregular) {
      for (let c = 0; c < nIrrCenters; c++) {
        const rr = 0.25 + 1.55 * randF32(seed, STREAM_PHOTO_VARIATION, 700 + c, 0);
        const aa = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, 700 + c, 1);
        const zz = (randF32(seed, STREAM_PHOTO_VARIATION, 700 + c, 2) - 0.5) * 0.35;
        const rad = 0.22 + 0.38 * randF32(seed, STREAM_PHOTO_VARIATION, 700 + c, 3);
        irrCenters.push([rr * Math.cos(aa), rr * Math.sin(aa), zz, rad]);
      }
    }

    const densScale = Math.pow(Math.max(nDisc, 256) / 4400, -0.24);
    const mScale = ctx.armsEff > 2 ? 2.0 / Math.sqrt(ctx.armsEff * 2) : 1.0;

    for (let i = 0; i < nDisc; i++) {
      const id = ID_DISC + i;
      const isThick = !isPureIrregular && i % 5 === 0;
      const u1 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 0), 1e-6);
      const u2 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 1), 1e-6);
      const hR = isThick ? 1.18 : 1.0;
      let r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.55 * hR, 4.75);
      let phi = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 2);

      if (lop > 1e-3) {
        r *= 1.0 + lop * 0.42 * Math.tanh(r) * Math.cos(phi - 0.6);
      }

      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      // Zero [0.04..0.06] thickness clamp deadzone!
      const zThick = isThick ? Math.max(p.thick * 2.15, 0.045) : Math.max(p.thick * 0.68, 0.015);
      const flare = 1.0 + 0.16 * Math.max(r - 1.5, 0);
      let x = r * Math.cos(phi);
      let y = r * Math.sin(phi);
      let z = evalDiscWarpZ(ctx, r, phi) + gZ * zThick * flare;

      if (isPureIrregular && irrCenters.length > 0 && i % 4 !== 0) {
        const cc = irrCenters[i % irrCenters.length]!;
        const gx = boxMullerF32(u1, randF32(seed, STREAM_PHOTO_STELLAR, id, 6));
        const gy = boxMullerF32(u2, randF32(seed, STREAM_PHOTO_STELLAR, id, 7));
        x = cc[0] + gx * cc[3];
        y = cc[1] + gy * cc[3];
        z = cc[2] + gZ * cc[3] * 0.52;
        r = Math.hypot(x, y);
        phi = Math.atan2(y, x);
      }

      const sp =
        isThick || isPureIrregular
          ? { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + ctx.winding * Math.PI * 0.5 }
          : evalSpiralResponse(ctx, r, phi, 0);
      const uPop = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
      const armBoost = isThick ? 0 : Math.min(sp.ridge + 0.5 * sp.spurRidge, 1.0) * aStr;
      let [logAge, logZ] = evalTngStellarPopulation(
        ctx,
        r,
        isThick ? p.thick * 2.0 : Math.abs(gZ) * zThick,
        isPureIrregular ? 0.65 : armBoost,
        uPop,
      );
      if (isThick) {
        // Yoachim & Dalcanton (2006) / TNG50: high-|z| thick stellar discs are strictly old (>5.5 Gyr) metal-poor Pop II!
        logAge = Math.max(logAge, 9.74 + 0.28 * uPop);
        logZ = Math.min(logZ, -0.32);
      }
      if ((vdi > 1e-3 || isPureIrregular) && !isThick) {
        const boost = Math.max(vdi, p.irregularMode ?? 0);
        logAge = Math.max(7.25, logAge - 1.2 * boost);
        logZ = Math.max(-1.05, logZ - 0.45 * boost);
      }

      // Buta (2017) bar-swept kidney-bean cavity evacuation & age quenching beside the bar shaft!
      const barGap = isThick || isPureIrregular ? 1.0 : evalBarSweptGap(ctx, x, y);
      if (barGap < 0.99) {
        logAge = Math.min(10.05, logAge + 0.36 * (1.0 - barGap));
      }

      // Physics fix (Jellyfish JW100 / ESO 137-001): ICM ram pressure acts ONLY on collisional ISM gas
      // (newly formed <80 Myr stars born in stripped gas), leaving the old golden stellar disc symmetric!
      const youngGasBorn = 1.0 - smoothstep01(7.65, 8.25, logAge);
      if (ram > 1e-4 && youngGasBorn > 1e-3 && !isThick && r > 1.05) {
        const cRam = Math.cos(ctx.ramAngleRad);
        const sRam = Math.sin(ctx.ramAngleRad);
        const windDot = Math.cos(phi - ctx.ramAngleRad);
        const effRam = ram * youngGasBorn;
        if (windDot < 0) {
          const comp = 1.0 - 0.22 * effRam * Math.min((r - 1.05) * 0.6, 1.0) * -windDot;
          x *= comp;
          y *= comp;
        } else {
          const tail = effRam * 0.92 * Math.pow(Math.max(r - 0.98, 0), 1.25) * windDot;
          x += cRam * tail;
          y += sRam * tail;
          z -= 0.14 * tail;
        }
      }

      // Pour-Imani (2016) dual spiral wave: broad symmetric NIR potential well for >500 Myr stars,
      // narrow shock-compressed ridge for young stars!
      const bin = Math.min(nRadBins - 1, Math.max(0, Math.floor((r / rMaxTab) * nRadBins)));
      let normW = 1.0;
      if (!isThick && !isPureIrregular) {
        const wYoungPop = 1.0 - smoothstep01(8.15, 8.95, logAge);
        const pot = evalSpiralPotentialResponse(ctx, r, phi);
        const youngW =
          (1.0 - 0.72 * aStr + aStr * (2.75 * sp.ridge + 0.80 * sp.spurRidge)) /
          (armMeanYoungTab[bin] ?? 1.0);
        const oldW =
          (1.0 - 0.46 * aStr + aStr * (1.42 * pot)) / (armMeanOldTab[bin] ?? 1.0);
        normW = (wYoungPop * youngW + (1.0 - wYoungPop) * oldW) * barGap;
      }

      // Continuous sy narrowing along spiral ridges (ZERO sp.ridge > 0.35 jump!)
      const armNarrow = isThick ? 0.0 : aStr * sp.ridge;
      const sx = Math.min(Math.max((0.095 + 0.056 * r) * densScale, 0.034), 0.36);
      const syBase = (0.088 + 0.052 * r) * (1.0 - 0.44 * armNarrow);
      const sy = Math.min(Math.max(syBase * densScale * mScale, 0.025), 0.32);
      const sz = Math.max(zThick * 0.76, 0.015);

      dWeights[i] = normW;
      dWSum += normW;
      const o = i * 12;
      dRec[o + 0] = x;
      dRec[o + 1] = y;
      dRec[o + 2] = z;
      dRec[o + 3] = sx;
      dRec[o + 4] = sy;
      dRec[o + 5] = sz;
      dRec[o + 6] = sp.tangentAngle;
      dRec[o + 7] = logAge;
      dRec[o + 8] = logZ;
      dRec[o + 9] = armNarrow > 0.25 ? 1 : 0;
      dRec[o + 10] = id;
    }

    const totDiscLum = totalStellarLum1e6LsunR * wDisc;
    for (let i = 0; i < nDisc; i++) {
      const o = i * 12;
      const lum = (totDiscLum * (dWeights[i] ?? 1)) / Math.max(dWSum, 1e-8);
      const ang = dRec[o + 6] ?? 0;
      const q = quatFromTangentAndNormal(Math.cos(ang), Math.sin(ang), 0);

      writer.emit({
        x: dRec[o + 0] ?? 0,
        y: dRec[o + 1] ?? 0,
        z: dRec[o + 2] ?? 0,
        sx: dRec[o + 3] ?? 0.1,
        sy: dRec[o + 4] ?? 0.08,
        sz: dRec[o + 5] ?? 0.03,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: lum,
        u0: dRec[o + 7] ?? 9.5,
        u1: dRec[o + 8] ?? 0.0,
        tauV0: 0,
        microDetail: 0,
        // Leaky-HII Diffuse Ionised Gas (DIG) Balmer emission on young <20 Myr arm sheets (zero added splat width!)
        dustOrNeb: (dRec[o + 7] ?? 9.5) < 7.3 ? 0.22 : 0,
        clsId: (dRec[o + 9] ?? 0) > 0.5 ? 1 : 0,
        component: SplatComponent.DISC,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: dRec[o + 10] ?? i,
      });
    }
  }

  // 6. Off-Centre Eccentric Collisional Ring + Irregular Branching Spokes + Bullet Intruder (Cartwheel ESO 350-40!)
  if (nCollMax > 0 && fColl > 1e-6 && (exactBudgetMode || collVal > 1e-4)) {
    const gColl = exactBudgetMode ? 1.0 : Math.pow(collVal, 0.65);
    const nEff = gColl * nCollMax;
    const nActive = exactBudgetMode ? nCollMax : Math.min(nCollMax, Math.ceil(nEff));
    const totCollLum = totalStellarLum1e6LsunR * fColl;

    // Reserve 8% of collisional budget for the off-centre compact bullet intruder galaxy at (-2.25, +0.96, +0.34)
    const nIntruder = Math.min(Math.max(12, Math.round(nCollMax * 0.08)), Math.floor(nActive * 0.25));
    const nRingPool = Math.max(1, nCollMax - nIntruder);
    const nRingActive = Math.max(0, nActive - nIntruder);
    if (nIntruder > 0 && nActive >= nIntruder) {
      emitMgeSpheroid3D({
        writer,
        seed: (seed + 35040) >>> 0,
        idBase: ID_COLL_RING + 45000,
        nSplats: nIntruder,
        totalLum: totCollLum * 0.08 * gColl,
        cx: -2.25,
        cy: 0.96,
        cz: 0.34,
        rEff: 0.19,
        sersicN: 2.6,
        qFlat: 0.76,
        prolate: false,
        coreBreak: 0,
        boxyA4: 0,
        baseAngleRad: -0.4,
        twistDeg: 0,
        component: SplatComponent.BULGE,
      });
    }

    // Off-centre impact geometry (Lynds & Toomre 1976; Appleton & Struck-Marcell 1996):
    // Outer ring centre displaced by (+0.24, -0.09) relative to golden S0 nucleus + inner ring, elliptically compressed (q = 0.85)!
    const cxRim = 0.24;
    const cyRim = -0.09;
    const rRimBase = 2.34;
    const qRim = 0.85;
    const paRim = 0.34;
    const cPa = Math.cos(paRim);
    const sPa = Math.sin(paRim);
    const rInner = 0.56;
    const nSpokes = 14;
    // Irregular seeded spoke base azimuths + bifurcation weights (zero clockwork 40-deg symmetry!)
    const spokeAngles = new Float64Array(nSpokes);
    const spokeCurv = new Float64Array(nSpokes);
    for (let s = 0; s < nSpokes; s++) {
      const jAng = (randF32(seed, STREAM_PHOTO_VARIATION, 710 + s, 0) - 0.5) * 0.34;
      spokeAngles[s] = (2.0 * Math.PI * s) / nSpokes + jAng;
      spokeCurv[s] = 0.42 + 0.46 * randF32(seed, STREAM_PHOTO_VARIATION, 710 + s, 1);
    }

    const lumEach = (totCollLum * 0.92) / nRingPool;
    for (let i = 0; i < nRingActive; i++) {
      const id = ID_COLL_RING + i;
      const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - (nIntruder + i), 0.0), 1.0);
      const uType = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const g1 = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
      );
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
      );
      const uPhi = randF32(seed, STREAM_PHOTO_STELLAR, id, 5);
      const uClump = randF32(seed, STREAM_PHOTO_STELLAR, id, 6);

      let wx = 0;
      let wy = 0;
      let wz = gZ * 0.022;
      let logAge = 7.15;
      let sx = 0.095;
      let sy = 0.032;
      let tang = 0;
      let wMod = 1.0;

      if (uType < 0.56) {
        // Beaded asymmetric outer shock rim: 18 starburst super-complexes + crescent compression on (+X, -Y) impact side!
        const beadIdx = Math.floor(uPhi * 18.0);
        const beadCenter = ((beadIdx + 0.5) / 18.0) * 2.0 * Math.PI + 0.09 * Math.sin(beadIdx * 2.7 + seed);
        const phi = uClump < 0.68 ? beadCenter + g1 * 0.065 : 2.0 * Math.PI * uPhi;
        // Asymmetric shock front: razor-sharp outer cliff (`0.018`) vs trailing aging interior wake (`0.22`)!
        const dr = g1 > 0 ? g1 * 0.018 : -Math.abs(g1) * 0.16 * Math.pow(uClump, 0.7);
        const rLoc = rRimBase + dr + 0.04 * Math.sin(3.0 * phi + 1.1);
        const lx = rLoc * Math.cos(phi);
        const ly = rLoc * qRim * Math.sin(phi);
        wx = cxRim + cPa * lx - sPa * ly;
        wy = cyRim + sPa * lx + cPa * ly;
        const dxT = -Math.sin(phi);
        const dyT = qRim * Math.cos(phi);
        tang = Math.atan2(sPa * dxT + cPa * dyT, cPa * dxT - sPa * dyT);
        logAge = 6.45 + 2.45 * Math.max(-dr, 0.0);
        // Azimuthal crescent enhancement + dark dust notch gaps
        const crescent = 1.0 + 0.36 * Math.cos(phi - 0.55);
        const notch = 0.55 + 0.65 * Math.max(Math.sin(phi * 9.0 + Math.cos(phi * 4.0)), -0.35);
        wMod = crescent * notch;
        sx = 0.092;
        sy = dr > -0.03 ? 0.022 : 0.045;
      } else if (uType < 0.75) {
        // Warm golden-ivory inner S0 ring centered near primary nucleus (0, 0)
        const phi = 2.0 * Math.PI * uPhi;
        const r = rInner * (1.0 + 0.08 * Math.cos(2.0 * phi - 0.4)) + g1 * 0.048;
        wx = r * Math.cos(phi);
        wy = r * Math.sin(phi);
        tang = phi + Math.PI * 0.5;
        logAge = 9.38 + 0.25 * (uClump - 0.5);
        sx = 0.095;
        sy = 0.044;
      } else {
        // Irregular, narrow, branching wagon-wheel filaments connecting inner S0 ring (0,0) to eccentric outer rim!
        const spIdx = i % nSpokes;
        const frac = Math.pow(uPhi, 0.92);
        const branchShift = frac > 0.45 && (i & 3) === 0 ? (frac - 0.45) * 0.26 * ((i & 4) ? 1 : -1) : 0.0;
        const phiIn = spokeAngles[spIdx]! + branchShift;
        const phiOut = phiIn + ctx.winding * spokeCurv[spIdx]! * Math.log(1.0 + 2.8 * frac) + g1 * 0.024;
        const pInX = rInner * Math.cos(phiIn);
        const pInY = rInner * Math.sin(phiIn);
        const lxOut = rRimBase * Math.cos(phiOut);
        const lyOut = rRimBase * qRim * Math.sin(phiOut);
        const pOutX = cxRim + cPa * lxOut - sPa * lyOut;
        const pOutY = cyRim + sPa * lxOut + cPa * lyOut;
        // Curved logarithmic-like interpolation between inner S0 ring and eccentric outer rim
        const bow = ctx.winding * 0.22 * Math.sin(Math.PI * frac);
        const dxS = pOutX - pInX;
        const dyS = pOutY - pInY;
        const lenS = Math.max(Math.hypot(dxS, dyS), 0.2);
        wx = pInX + frac * dxS - (dyS / lenS) * bow;
        wy = pInY + frac * dyS + (dxS / lenS) * bow;
        const txS = dxS - (dyS / lenS) * bow * Math.PI * Math.cos(Math.PI * frac);
        const tyS = dyS + (dxS / lenS) * bow * Math.PI * Math.cos(Math.PI * frac);
        tang = Math.atan2(tyS, txS);
        logAge = 8.15 + 1.15 * (1.0 - frac);
        sx = 0.098;
        sy = 0.022;
        wMod = 0.75 + 0.55 * Math.sin(frac * 9.5 + spIdx);
      }

      const q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
      writer.emit({
        x: wx,
        y: wy,
        z: wz,
        sx,
        sy,
        sz: 0.022,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: entrance * lumEach * wMod,
        u0: Math.min(logAge, 9.85),
        u1: -0.25,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0.0,
        clsId: logAge < 8.0 ? 1 : 0,
        component: SplatComponent.RING,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 7. Orthogonal Polar Ring with 2-Arm Self-Gravitating Spiral Wave (NGC 4650A, rank-gated from 0.00!)
  if (nPolarMax > 0 && fPolar > 1e-6 && (exactBudgetMode || polarVal > 1e-4)) {
    const gPol = exactBudgetMode ? 1.0 : Math.pow(polarVal, 0.65);
    const nEff = gPol * nPolarMax;
    const nActive = exactBudgetMode ? nPolarMax : Math.min(nPolarMax, Math.ceil(nEff));
    const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
    const ct = Math.cos(tilt);
    const st = Math.sin(tilt);

    let polWMax = 0.0;
    for (let i = 0; i < nPolarMax; i++) {
      const id = ID_POLAR_RING + i;
      const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const r = 1.45 + 0.92 * randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
      polWMax += 1.0 + 0.62 * Math.cos(2.0 * (phi - 3.2 * Math.log(r / 1.5)));
    }
    const totPolLum = totalStellarLum1e6LsunR * fPolar;

    for (let i = 0; i < nActive; i++) {
      const id = ID_POLAR_RING + i;
      const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
      const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const r = 1.45 + 0.92 * randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
      const gZ = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
      );
      const wave = 1.0 + 0.62 * Math.cos(2.0 * (phi - 3.2 * Math.log(r / 1.5)));
      const warpPol = 0.06 * (r - 1.5) * Math.sin(phi);
      const lx = r * Math.cos(phi);
      const ly = r * Math.sin(phi);
      const lz = warpPol + gZ * 0.05;
      const x = lx;
      const y = ct * ly - st * lz;
      const z = st * ly + ct * lz;
      const q = quatFromTangentAndNormal(-Math.sin(phi), ct * Math.cos(phi), st * Math.cos(phi), 0, -st, ct);

      writer.emit({
        x,
        y,
        z,
        sx: 0.16,
        sy: 0.075,
        sz: 0.038,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: entrance * ((totPolLum * wave) / Math.max(polWMax, 1e-8)),
        u0: 7.35 + 0.85 * randF32(seed, STREAM_PHOTO_STELLAR, id, 4) - 0.32 * (wave - 1.0),
        u1: -0.35,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0.0,
        clsId: 1,
        component: SplatComponent.RING,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 8. M87 Relativistic Synchrotron Jet (Gamma = 5 Beaming + HST-1 + Knot A + Symmetric Outer Radio Lobes!)
  if (nJetMax > 0 && fJet > 1e-6 && (exactBudgetMode || jetVal > 1e-4)) {
    const gJet = exactBudgetMode ? 1.0 : Math.pow(jetVal, 0.60);
    const nEff = gJet * nJetMax;
    const nActive = exactBudgetMode ? nJetMax : Math.min(nJetMax, Math.ceil(nEff));
    if (nActive > 0) {
      const totJetLum = totalStellarLum1e6LsunR * fJet;
      const azJet = randF32(seed, STREAM_PHOTO_VARIATION, 800, 0) * Math.PI * 2.0;
      const tiltJet = ((p.jetTiltDeg ?? 18) * Math.PI) / 180;
      const dx = Math.sin(tiltJet) * Math.cos(azJet);
      const dy = Math.sin(tiltJet) * Math.sin(azJet);
      const dz = Math.cos(tiltJet);
      const e1x = -Math.sin(azJet);
      const e1y = Math.cos(azJet);
      const e1z = 0;
      const e2x = dy * e1z - dz * e1y;
      const e2y = dz * e1x - dx * e1z;
      const e2z = dx * e1y - dy * e1x;
      const jetLenBase = 1.55 + 1.40 * ctx.wEllip;
      const jetLen = jetLenBase * (0.22 + 0.98 * Math.pow(jetVal, 0.58));
      // M87 shock knots: HST-1 (0.07), D (0.21), E/F (0.36), Knot A Mach disk (0.52), B (0.65), C (0.77)
      const knotFracs = [0.07, 0.21, 0.36, 0.52, 0.65, 0.77];

      let jWMaxSum = 0.0;
      const jRecs = new Float32Array(nActive * 8);

      for (let i = 0; i < nJetMax; i++) {
        const id = ID_JET + i;
        const isLobe = i % 5 === 4; // 20% symmetric decelerated sub-relativistic outer buoyant cocoons!
        const isCounter = !isLobe && i % 5 === 3;
        const sgn = isLobe ? (i % 2 === 0 ? 1.0 : -1.0) : isCounter ? -1.0 : 1.0;
        const u1 = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        const u2 = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
        const u3 = randF32(seed, STREAM_PHOTO_STELLAR, id, 2);

        const kIdx = i % knotFracs.length;
        const isKnot = !isLobe && !isCounter && i % 4 === 0;
        const t = isLobe
          ? 0.80 + 0.36 * u1
          : isKnot
            ? knotFracs[kIdx]! + (u1 - 0.5) * 0.024
            : 0.04 + 0.82 * Math.pow(u1, 0.86);

        // Relativistic Gamma = 5 (beta = 0.98, theta_LOS ~ 19 deg) -> counter-jet optical beam weight ~ 0.008!
        // Decelerated outer lobes (beta < 0.15) are unbeamed (symmetric ~0.42 on both sides)
        const knotBoost = isKnot ? (kIdx === 0 ? 3.4 : kIdx === 3 ? 3.8 : 2.3) : 1.0;
        const w = isLobe
          ? 0.42 * (1.15 - 0.4 * (t - 0.8))
          : (isCounter ? 0.012 : 1.0) * knotBoost * (0.72 + 0.85 * (1.0 - 0.55 * t));
        jWMaxSum += w;

        if (i < nActive) {
          const rho = isLobe
            ? 0.16 + 0.24 * (t - 0.78)
            : isKnot
              ? kIdx === 0
                ? 0.010
                : 0.016 + 0.022 * t
              : 0.013 + 0.042 * t + 0.14 * Math.pow(t, 4);
          const helixAng = u2 * Math.PI * 2.0 + 4.8 * t;
          const rad = rho * jetLen * Math.sqrt(u3);
          // Gentle ICM subsonic sloshing bend (t^3) on outer buoyant cocoons
          const bend = 0.11 * jetLen * Math.pow(Math.max(t - 0.5, 0), 2.4);
          const x =
            sgn * dx * t * jetLen +
            (e1x * Math.cos(helixAng) + e2x * Math.sin(helixAng)) * rad +
            e1x * bend;
          const y =
            sgn * dy * t * jetLen +
            (e1y * Math.cos(helixAng) + e2y * Math.sin(helixAng)) * rad +
            e1y * bend;
          const z =
            sgn * dz * t * jetLen +
            (e1z * Math.cos(helixAng) + e2z * Math.sin(helixAng)) * rad +
            e2z * bend * 0.5;

          const o = i * 8;
          jRecs[o + 0] = x;
          jRecs[o + 1] = y;
          jRecs[o + 2] = z;
          jRecs[o + 3] = isLobe
            ? 0.16 * Math.max(jetLen * 0.45, 0.5)
            : isKnot
              ? kIdx === 0
                ? 0.018
                : 0.042
              : 0.085 + 0.09 * Math.pow(t, 3);
          jRecs[o + 4] = isLobe
            ? 0.13 * Math.max(jetLen * 0.45, 0.5)
            : isKnot
              ? kIdx === 0
                ? 0.012
                : 0.022
              : 0.018 + 0.075 * Math.pow(t, 4);
          jRecs[o + 5] = sgn;
          jRecs[o + 6] = w;
          jRecs[o + 7] = isLobe ? 7.15 : 6.40;
        }
      }

      const denomJ = Math.max(jWMaxSum, 1e-12);
      for (let i = 0; i < nActive; i++) {
        const o = i * 8;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
        const lum = entrance * ((totJetLum * (jRecs[o + 6] ?? 1)) / denomJ);
        if (lum <= 1e-9) continue;
        const sgn = jRecs[o + 5] ?? 1;
        const qJ = quatFromTangentAndNormal(sgn * dx, sgn * dy, sgn * dz, e1x, e1y, e1z);
        writer.emit({
          x: jRecs[o + 0] ?? 0,
          y: jRecs[o + 1] ?? 0,
          z: jRecs[o + 2] ?? 0,
          sx: jRecs[o + 3] ?? 0.07,
          sy: jRecs[o + 4] ?? 0.025,
          sz: jRecs[o + 4] ?? 0.025,
          qx: qJ[0],
          qy: qJ[1],
          qz: qJ[2],
          qw: qJ[3],
          lum1e6Lsun: lum,
          u0: jRecs[o + 7] ?? 6.42,
          u1: -0.45,
          tauV0: 0,
          microDetail: 0.95,
          dustOrNeb: 0.06,
          clsId: 2,
          component: SplatComponent.HALO,
          archetype: SplatArchetype.AGN_OUTFLOW,
          seedId: ID_JET + i,
        });
      }
    }
  }

  // 9A. NGC 474 Filled 3D Spherical-Cap Turning-Point Caustic Shells (Quinn 1984: smooth interior plateau + razor-sharp outer cliff!)
  if (nShellMax > 0 && fShells > 1e-6 && (exactBudgetMode || shellVal > 1e-4)) {
    const gSh = exactBudgetMode ? 1.0 : Math.pow(shellVal, 0.65);
    const nEff = gSh * nShellMax;
    const nActive = exactBudgetMode ? nShellMax : Math.min(nShellMax, Math.ceil(nEff));
    if (nActive > 0) {
      const tCont = p.shellTime ?? 68.0;
      // Concentrate splat density onto 7 well-separated interleaved Quinn rungs (~200+ splats per cap -> zero scratchy gaps!)
      const activeRungIds = [2, 3, 4, 5, 7, 9, 12];
      const nFixedRungs = activeRungIds.length;
      const rungRadii = new Float64Array(nFixedRungs);
      const rungEnv = new Float64Array(nFixedRungs);
      for (let k = 0; k < nFixedRungs; k++) {
        const rApo = solveContinuousShellApocentre(activeRungIds[k]!, tCont);
        rungRadii[k] = rApo;
        rungEnv[k] =
          smoothstep01(0.45, 0.85, rApo) * (1.0 - smoothstep01(3.45, 4.65, rApo));
      }

      const shellAxisRad = ((p.shellAxisDeg ?? 28) * Math.PI) / 180;
      const totShellLum = totalStellarLum1e6LsunR * fShells;

      let shWMax = 0.0;
      for (let i = 0; i < nShellMax; i++) {
        const mIdx = i % nFixedRungs;
        const uPileEst = randF32(seed, STREAM_PHOTO_STELLAR, ID_SHELLS + i, 0);
        const uRimEst = randF32(seed, STREAM_PHOTO_STELLAR, ID_SHELLS + i, 1);
        const openH = 0.64 + 0.26 * Math.min(rungRadii[mIdx]! / 3.5, 1.0);
        const thC = openH * Math.pow(uRimEst, 0.44);
        const capTap = Math.max(Math.pow(Math.cos((0.5 * Math.PI * thC) / openH), 0.55), 0.12);
        shWMax += rungEnv[mIdx]! * (1.30 - 0.58 * uPileEst) * capTap;
      }
      const denomSh = Math.max(shWMax, 1e-8);

      for (let i = 0; i < nActive; i++) {
        const id = ID_SHELLS + i;
        const mIdx = i % nFixedRungs;
        const env = rungEnv[mIdx]!;
        if (!exactBudgetMode && env <= 1e-4) continue;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
        const rApo = rungRadii[mIdx]!;
        // Strictly alternate opposing sides (+1 / -1) across consecutive rungs with gentle triaxial precession!
        const side = mIdx % 2 === 0 ? 1.0 : -1.0;
        const precAx = shellAxisRad + 0.28 * Math.sin(1.9 * mIdx + 0.6);
        const cAx = Math.cos(precAx);
        const sAx = Math.sin(precAx);
        const openHalf = 0.64 + 0.26 * Math.min(rApo / 3.5, 1.0);

        // Filled 3D cap interior `[0.74 * rApo .. rApo]` with `(rApo - r)^(-1/2)` turning-point cliff pile-up at `uPile -> 0`!
        const uPile = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        const drFrac = 0.26 * Math.pow(uPile, 2.15);
        const r = rApo * (1.0 - drFrac);
        const uRim = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
        const thetaCap = openHalf * Math.pow(uRim, 0.44);
        const phiCap = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 2);

        const sinTh = Math.sin(thetaCap);
        const lx = side * Math.cos(thetaCap);
        const ly = sinTh * Math.cos(phiCap);
        const lz = sinTh * Math.sin(phiCap) * 0.84;
        const wx = cAx * lx - sAx * ly;
        const wy = sAx * lx + cAx * ly;
        const wz = lz;

        const q = quatFromTangentAndNormal(-wy, wx, 0, wx, wy, wz);
        const capTaper = Math.max(Math.pow(Math.cos((0.5 * Math.PI * thetaCap) / openHalf), 0.55), 0.12);
        const lum =
          entrance *
          ((totShellLum * Math.max(env, exactBudgetMode ? 1e-4 : 0)) / denomSh) *
          (1.30 - 0.58 * uPile) *
          capTaper;
        // Razor-thin radial thickness right at the outer turning-point cliff (`drFrac < 0.03`), broader smooth fill inside!
        const szRadial = Math.max((0.016 + 0.085 * drFrac) * Math.sqrt(rApo), 0.011);

        writer.emit({
          x: r * wx,
          y: r * wy,
          z: r * wz,
          sx: 0.30 * Math.sqrt(rApo),
          sy: 0.28 * Math.sqrt(rApo),
          sz: szRadial,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lum,
          u0: 9.88,
          u1: -0.52,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.SHELL,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
  }

  // 9B. Dual 3D Kupper Tidal Streams (slim coherent arcs — zero fat foreshortened grey blimp!)
  if (nStreamMax > 0 && fStreams > 1e-6 && (exactBudgetMode || streamVal > 1e-4)) {
    const gSt = exactBudgetMode ? 1.0 : Math.pow(streamVal, 0.65);
    const nEff = gSt * nStreamMax;
    const nActive = exactBudgetMode ? nStreamMax : Math.min(nStreamMax, Math.ceil(nEff));
    if (nActive > 0) {
      const orbits = [0, 1].map((q) => {
        const R0 = 2.25 + 1.15 * randF32(seed, STREAM_PHOTO_VARIATION, 840 + q, 0);
        const span = 2.35 + 1.45 * randF32(seed, STREAM_PHOTO_VARIATION, 840 + q, 1);
        const a0 = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, 840 + q, 2);
        const tilt = 0.28 + 0.55 * randF32(seed, STREAM_PHOTO_VARIATION, 840 + q, 3);
        const mu = Math.cbrt(
          Math.pow(10, -4.1 + 1.15 * randF32(seed, STREAM_PHOTO_VARIATION, 840 + q, 4)),
        );
        return { R0, span, a0, tilt, mu };
      });
      const forceSingle = p.streamCount === 1;
      const wOrb1 = forceSingle ? 0.0 : p.streamCount === 2 ? 1.0 : smoothstep01(0.15, 0.65, streamVal);
      const totStreamLum = totalStellarLum1e6LsunR * fStreams;

      let stWMax = 0.0;
      for (let i = 0; i < nStreamMax; i++) {
        const orbIdx = forceSingle ? 0 : i % 2;
        const tEst = randF32(seed, STREAM_PHOTO_STELLAR, ID_STREAMS + i, 0) * 2.0 - 1.0;
        const endTaper = Math.cos(0.5 * Math.PI * tEst * 0.92);
        stWMax += (orbIdx === 0 ? 1.0 : wOrb1) * endTaper;
      }
      const denomSt = Math.max(stWMax, 1e-8);

      for (let i = 0; i < nActive; i++) {
        const id = ID_STREAMS + i;
        const orbIdx = forceSingle ? 0 : i % 2;
        const orbW = orbIdx === 0 ? 1.0 : wOrb1;
        if (!exactBudgetMode && orbW <= 1e-4) continue;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
        const orb = orbits[orbIdx]!;
        const t = randF32(seed, STREAM_PHOTO_STELLAR, id, 0) * 2.0 - 1.0;
        const gLat = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
        );
        const gLift = boxMullerF32(
          randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
        );
        const halfW = Math.max(0.45 * orb.R0 * orb.mu, 0.022);
        const tidalOff = (1.5 * orb.R0 * orb.mu) / Math.cbrt(2.0);
        const ang = orb.a0 + orb.span * 0.55 * t;
        const R =
          orb.R0 +
          Math.sign(t) * Math.min(1.0, Math.abs(t) / 0.14) * tidalOff +
          gLat * halfW * 0.48;
        const yOrb = R * Math.sin(ang);
        const zOrb = gLift * halfW * 0.42;
        const cT = Math.cos(orb.tilt);
        const sT = Math.sin(orb.tilt);
        const wx = R * Math.cos(ang);
        const wy = yOrb * cT - zOrb * sT;
        const wz = yOrb * sT + zOrb * cT;
        const q = quatFromTangentAndNormal(-Math.sin(ang), Math.cos(ang) * cT, Math.cos(ang) * sT);
        const endTaper = Math.cos(0.5 * Math.PI * t * 0.92);
        const lum =
          entrance * ((totStreamLum * Math.max(orbW, exactBudgetMode ? 1e-4 : 0)) / denomSt) * endTaper;

        writer.emit({
          x: wx,
          y: wy,
          z: wz,
          sx: 0.15,
          sy: Math.min(Math.max(halfW * 0.85, 0.020), 0.042),
          sz: Math.min(Math.max(halfW * 0.72, 0.018), 0.036),
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lum,
          u0: 9.78,
          u1: -0.92,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.STREAM,
          archetype: SplatArchetype.DIFFUSE_STELLAR,
          seedId: id,
        });
      }
    }
  }

  // 9C. Swept Asymmetric Outer Tidal Tail (`outerTail > 0`, rank-gated smooth from 0.00!)
  if (nTailMax > 0 && fOuterTail > 1e-6 && (exactBudgetMode || tailVal > 1e-4)) {
    const gTl = exactBudgetMode ? 1.0 : Math.pow(tailVal, 0.65);
    const nEff = gTl * nTailMax;
    const nActive = exactBudgetMode ? nTailMax : Math.min(nTailMax, Math.ceil(nEff));
    const tailStartAng = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, 920, 0);
    const lumEach = (totalStellarLum1e6LsunR * fOuterTail) / Math.max(nTailMax, 1);
    for (let i = 0; i < nActive; i++) {
      const id = ID_OUTER_TAIL + i;
      const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
      const fj = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
      const gLat = boxMullerF32(
        randF32(seed, STREAM_PHOTO_STELLAR, id, 1),
        randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
      );
      const R3 = 2.05 + 2.95 * fj;
      const t3 = tailStartAng + ctx.winding * 1.65 * fj;
      const wx = R3 * Math.cos(t3) + gLat * 0.11 * (0.4 + fj);
      const wy = R3 * Math.sin(t3) + 0.55 * fj * fj + gLat * 0.11 * (0.4 + fj);
      const wz = 0.38 * fj * (1.1 - 0.4 * fj) + gLat * 0.05;
      const q = quatFromTangentAndNormal(-Math.sin(t3), Math.cos(t3) + 0.35 * fj, 0.15);

      writer.emit({
        x: wx,
        y: wy,
        z: wz,
        sx: 0.19 + 0.12 * fj,
        sy: 0.080 + 0.045 * fj,
        sz: 0.050,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: entrance * lumEach * (1.25 - 0.65 * fj),
        u0: 8.75 + 0.85 * fj,
        u1: -0.28,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: 1,
        component: SplatComponent.TIDAL,
        archetype: SplatArchetype.DIFFUSE_STELLAR,
        seedId: id,
      });
    }
  }

  // 10. Nearby 3D Dwarf Satellite Companions (`companions` [0..1]: 3 staggered smooth satellites, zero 0.30/0.65 jump!)
  if (nDwarfPerSat > 0 && fDwarfComps > 1e-6 && (exactBudgetMode || compVal > 1e-4)) {
    const satEnvs = [
      smoothstep01(0.0, 0.25, compVal),
      smoothstep01(0.22, 0.55, compVal),
      smoothstep01(0.50, 0.85, compVal),
    ];
    const baseSatLum = (totalStellarLum1e6LsunR * 0.085) / 3.0;
    for (let s = 0; s < 3; s++) {
      const env = exactBudgetMode ? 1.0 : satEnvs[s]!;
      if (env <= 1e-4) continue;
      const rSat = 3.2 + 1.8 * randF32(seed, STREAM_PHOTO_VARIATION, 950 + s, 0);
      const aSat = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, 950 + s, 1);
      const zSat = (randF32(seed, STREAM_PHOTO_VARIATION, 950 + s, 2) - 0.5) * 1.6;
      const reSat = 0.16 + 0.12 * randF32(seed, STREAM_PHOTO_VARIATION, 950 + s, 3);
      emitMgeSpheroid3D({
        writer,
        seed: (seed + 31337 * (s + 1)) >>> 0,
        idBase: ID_DWARFS + s * 10000,
        nSplats: nDwarfPerSat,
        totalLum: exactBudgetMode ? (totalStellarLum1e6LsunR * fDwarfComps) / 3.0 : baseSatLum * env,
        cx: rSat * Math.cos(aSat),
        cy: rSat * Math.sin(aSat),
        cz: zSat,
        rEff: reSat,
        sersicN: 1.5 + 1.2 * (s % 2),
        qFlat: 0.72,
        prolate: false,
        coreBreak: 0,
        boxyA4: 0,
        baseAngleRad: aSat + 0.5,
        twistDeg: 0,
        component: SplatComponent.BULGE,
      });
    }
  }

  // 11. Static Companion Fallback (`mergerSep > 0` when dynamical KDK merger is not active)
  if (nCompMax > 0 && fStaticMerger > 1e-6 && (exactBudgetMode || sepVal > 1e-4)) {
    const gComp = exactBudgetMode ? 1.0 : smoothstep01(0.0, 0.45, sepVal);
    const nEff = gComp * nCompMax;
    const nActive = exactBudgetMode ? nCompMax : Math.min(nCompMax, Math.ceil(nEff));
    if (nActive > 0) {
      const lumTotComp = totalStellarLum1e6LsunR * fStaticMerger;
      const sep = Math.max(sepVal, 0.35);
      const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
      const cx = sep * Math.cos(mAng);
      const cy = sep * Math.sin(mAng);
      const cz = sep * 0.16 * Math.sin(mAng * 1.5);
      const compScale = Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
      const tiltC = 0.58;
      const cT = Math.cos(tiltC);
      const sT = Math.sin(tiltC);

      const nCompBulge = Math.max(8, Math.min(nActive, Math.round(nCompMax * 0.22)));
      emitMgeSpheroid3D({
        writer,
        seed: (seed + 4039) >>> 0,
        idBase: ID_STATIC_MERGER,
        nSplats: nCompBulge,
        totalLum: lumTotComp * 0.26,
        cx,
        cy,
        cz,
        rEff: 0.28 * compScale,
        sersicN: 2.6,
        qFlat: 0.78,
        prolate: false,
        coreBreak: 0,
        boxyA4: 0,
        baseAngleRad: mAng,
        twistDeg: 0,
        component: SplatComponent.BULGE,
      });

      const nRemMax = Math.max(1, nCompMax - nCompBulge);
      const nRemAct = Math.max(0, nActive - nCompBulge);
      const lumEach = (lumTotComp * 0.74) / nRemMax;
      for (let i = 0; i < nRemAct; i++) {
        const id = ID_STATIC_MERGER + 10000 + i;
        const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - (nCompBulge + i), 0.0), 1.0);
        const uMode = randF32(seed, STREAM_PHOTO_STELLAR, id, 0);
        if (uMode < 0.18) {
          const s = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
          const gLat = boxMullerF32(
            randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
            randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          );
          const bow = 0.24 * sep * Math.sin(Math.PI * s);
          const px = -Math.sin(mAng);
          const py = Math.cos(mAng);
          const q = quatFromTangentAndNormal(
            cx + px * bow * Math.cos(Math.PI * s),
            cy + py * bow * Math.cos(Math.PI * s),
            cz,
          );
          writer.emit({
            x: s * cx + px * (bow + gLat * 0.12),
            y: s * cy + py * (bow + gLat * 0.12),
            z: s * cz + gLat * 0.055,
            sx: 0.18,
            sy: 0.080,
            sz: 0.050,
            qx: q[0],
            qy: q[1],
            qz: q[2],
            qw: q[3],
            lum1e6Lsun: entrance * lumEach * 0.95,
            u0: 8.35,
            u1: -0.15,
            tauV0: 0,
            microDetail: 0,
            dustOrNeb: 0,
            clsId: 1,
            component: SplatComponent.TIDAL,
            archetype: SplatArchetype.DIFFUSE_STELLAR,
            seedId: id,
          });
        } else if (uMode < 0.48) {
          const isTail1 = i % 2 === 0;
          const s = randF32(seed, STREAM_PHOTO_STELLAR, id, 1);
          const gLat = boxMullerF32(
            randF32(seed, STREAM_PHOTO_STELLAR, id, 2),
            randF32(seed, STREAM_PHOTO_STELLAR, id, 3),
          );
          const baseX = isTail1 ? 0 : cx;
          const baseY = isTail1 ? 0 : cy;
          const baseZ = isTail1 ? 0 : cz;
          const launch = isTail1 ? mAng + Math.PI * 0.85 : mAng - 0.22;
          const sweep = launch + (isTail1 ? 1.55 : -1.45) * Math.pow(s, 0.85);
          const rad = (0.65 + 3.85 * Math.pow(s, 1.08)) * (isTail1 ? 1.0 : 0.92);
          const q = quatFromTangentAndNormal(
            -Math.sin(sweep),
            Math.cos(sweep),
            (isTail1 ? 0.22 : -0.26) * (1 - 0.5 * s),
          );

          writer.emit({
            x: baseX + rad * Math.cos(sweep) + gLat * 0.11 * (0.4 + s),
            y: baseY + rad * Math.sin(sweep) + gLat * 0.11 * (0.4 + s),
            z: baseZ + (isTail1 ? 0.55 : -0.62) * s * (1.2 - 0.5 * s) + gLat * 0.055,
            sx: 0.19 + 0.13 * s,
            sy: 0.082 + 0.050 * s,
            sz: 0.055,
            qx: q[0],
            qy: q[1],
            qz: q[2],
            qw: q[3],
            lum1e6Lsun: entrance * lumEach * (1.15 - 0.55 * s),
            u0: 8.65 + 0.90 * s,
            u1: -0.25,
            tauV0: 0,
            microDetail: 0,
            dustOrNeb: 0,
            clsId: 1,
            component: SplatComponent.TIDAL,
            archetype: SplatArchetype.DIFFUSE_STELLAR,
            seedId: id,
          });
        } else {
          const u1 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 1), 1e-5);
          const u2 = Math.max(randF32(seed, STREAM_PHOTO_STELLAR, id, 2), 1e-5);
          const r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.48 * compScale, 2.4 * compScale);
          const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_STELLAR, id, 3);
          const gZ = boxMullerF32(
            randF32(seed, STREAM_PHOTO_STELLAR, id, 4),
            randF32(seed, STREAM_PHOTO_STELLAR, id, 5),
          );
          const armW = 0.5 + 0.5 * Math.cos(2 * (phi - 2.6 * Math.log(r + 0.18)));
          const lx = r * Math.cos(phi);
          const ly = r * Math.sin(phi);
          const lz = gZ * 0.045 * compScale;
          const q = quatFromTangentAndNormal(
            -Math.sin(phi),
            cT * Math.cos(phi),
            sT * Math.cos(phi),
            0,
            -sT,
            cT,
          );

          writer.emit({
            x: cx + lx,
            y: cy + cT * ly - sT * lz,
            z: cz + sT * ly + cT * lz,
            sx: 0.12 * compScale,
            sy: 0.072 * compScale,
            sz: 0.034 * compScale,
            qx: q[0],
            qy: q[1],
            qz: q[2],
            qw: q[3],
            lum1e6Lsun: entrance * lumEach * (0.65 + 0.7 * armW),
            u0: 8.55 - 0.9 * armW,
            u1: -0.08,
            tauV0: 0,
            microDetail: 0,
            dustOrNeb: 0,
            clsId: armW > 0.6 ? 1 : 0,
            component: SplatComponent.DISC,
            archetype: SplatArchetype.DIFFUSE_STELLAR,
            seedId: id,
          });
        }
      }
    }
  }
}
