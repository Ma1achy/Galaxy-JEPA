import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_VARIATION } from '../../rosse-core/streams';
import type { ProceduralGalaxyParams, QualityTierId } from '../types';

export interface ArmVariation {
  pitchMult: number;
  amp: number;
  phase: number;
  rMax: number;
  wiggleAmp: number;
  wiggleFreq: number;
  wigglePhase: number;
}

export interface SpurVariation {
  armIdx: number;
  r0: number;
  length: number;
  launchTanPitch: number;
  shearFactor: number;
  amp: number;
  meanderPhase: number;
}

/** Major outer-disc spiral arm bifurcation / branch (M51 / M74 / M101 secondary arm forks). */
export interface ArmBranchVariation {
  parentArmIdx: number;
  rFork: number;
  rMax: number;
  tanPitchBranch: number;
  amp: number;
  wigglePhase: number;
}

/**
 * Tier-3 Proto-Cluster Hub in a 3-Tier Soneira-Peebles Multiplicative Fractal Hierarchy
 * (Elmegreen & Efremov 1997; Grasha+17 PHANGS-HST two-point power-law clustering xi(r) ~ r^-0.80).
 * Shared across Dust GMCs, H II Blisters, Young OB Clusters, and Resolved Supergiant Stars!
 */
export interface SfComplexHub {
  rShock: number;
  phiShock: number;
  tangentAngle: number;
  radius: number;
  massWeight: number;
  gmaScale: number;
  armIdx: number;
  isSpurOrBranch: boolean;
}

/** Ragged harmonic supernova/OB-wind cleared ISM superbubble cavity (PHANGS-JWST Lee+23 / Barnes+23). */
export interface SuperbubbleCavity {
  x: number;
  y: number;
  radius: number;
  harmA2: number;
  harmP2: number;
  harmA3: number;
  harmP3: number;
  aspect: number;
  angleRad: number;
}

/** Swing-amplified finite-arc wavelet (Julian & Toomre 1966 / Elmegreen 1982 flocculent fleece). */
export interface FlocWavelet {
  r0: number;
  phi0: number;
  dPhiHalf: number;
  sigR: number;
  tanPitchLocal: number;
  amp: number;
}

/**
 * 3D spatial anchor emitted by L0 Globular Clusters (`kind = 0`), Young OB Associations (`kind = 1`),
 * and Giant H II Complexes (`kind = 2`) so `CameraStarfieldRefiner` resolves thousands of King/Plummer
 * RGB + Horizontal-Branch + Blue-Straggler stars, EFF fractal OB trapezia, and reflection nebulae on zoom!
 */
export interface ClusterNebulaAnchor {
  x: number;
  y: number;
  z: number;
  radius: number;
  lum1e6Lsun: number;
  logAge: number;
  logZ: number;
  /** 0 = Globular Cluster (King/Plummer), 1 = Young OB / SSC (EFF + binaries), 2 = Giant H II Rosette. */
  kind: 0 | 1 | 2;
  /** Slot of this young anchor's emitted macro donor in the same generated model. */
  macroRootSlot?: number;
}

export const BAR_TIP_Y = 0.28;
export const BAR_HOOK_U = 0.7;
export const BAR_TIP_R = Math.hypot(1.0, BAR_TIP_Y);
export const BAR_TIP_PHASE = Math.atan(BAR_TIP_Y);

export function smoothstep01(e0: number, e1: number, x: number): number {
  const t = Math.min(Math.max((x - e0) / Math.max(e1 - e0, 1e-6), 0.0), 1.0);
  return t * t * (3.0 - 2.0 * t);
}

/** Quartic bar-tip hook lateral offset at u = |x|/bLen in units of bLen (Rosse ADR 0129). */
export function barHook(u: number): number {
  if (u <= BAR_HOOK_U) return 0;
  const t = (u - BAR_HOOK_U) / (1.0 - BAR_HOOK_U);
  return BAR_TIP_Y * t * t * t * t;
}

/** Derivative d(barHook)/du for exact C1 bar-spline tangent quaternion orientation. */
export function barHookDeriv(u: number): number {
  if (u <= BAR_HOOK_U) return 0;
  const t = (u - BAR_HOOK_U) / (1.0 - BAR_HOOK_U);
  return (4.0 * BAR_TIP_Y * t * t * t) / (1.0 - BAR_HOOK_U);
}

/**
 * C-infinity generalized variable-pitch bar-departure winding integral at u = ln(R / r0) >= 0.
 * At `wBar = 1` (`bar >= 0.32`), matches Rosse ADR 0121 bit-for-bit (`p0 = 0.5*p, b = p`).
 * As `wBar -> 0` (`bar -> 0`), smoothly converges to pure logarithmic spiral `u / tan(p)` with ZERO step jump!
 */
export function barWindingCpu(pRad: number, u: number, wBar = 1.0): number {
  const pClamped = Math.min(Math.max(pRad, 0.07), 1.05);
  const wb = Math.min(Math.max(wBar, 0.0), 1.0);
  const uc = Math.min(Math.max(u, 0.0), 0.5);
  const tail = Math.max(u - uc, 0.0) / Math.tan(pClamped);
  if (wb < 1e-4) {
    return uc / Math.tan(pClamped) + tail;
  }
  const p0 = (1.0 - 0.5 * wb) * pClamped;
  const b = wb * pClamped;
  return (Math.log(Math.sin(p0 + b * uc)) - Math.log(Math.sin(p0))) / b + tail;
}

export interface GalaxyStructureContext {
  params: ProceduralGalaxyParams;
  armsEff: number;
  winding: 1 | -1;
  tanPitch: number;
  barAngleRad: number;
  warpAngleRad: number;
  ramAngleRad: number;
  wBar: number;
  wEllip: number;
  wFlocc: number;
  rCoreRot: number;
  rCorotation: number;
  omegaPattern: number;
  arms: ArmVariation[];
  spurs: SpurVariation[];
  armBranches: ArmBranchVariation[];
  flocWavelets: FlocWavelet[];
  sfComplexes: SfComplexHub[];
  sfComplexCdf: Float64Array;
  superbubbles: SuperbubbleCavity[];
  anchors: ClusterNebulaAnchor[];
}

export function tierBudgets(
  tier: QualityTierId | undefined,
  interactiveScrub = false,
): {
  nStellarMacro: number;
  nDustMacro: number;
  baseResolvedStars: number;
  octreeDynamicCap: number;
} {
  if (interactiveScrub) {
    return {
      nStellarMacro: 3200,
      nDustMacro: 1600,
      baseResolvedStars: 6000,
      octreeDynamicCap: 8000,
    };
  }
  switch (tier ?? 'desktop_96k') {
    case 'laptop_32k':
      return {
        nStellarMacro: 4600,
        nDustMacro: 2400,
        baseResolvedStars: 11000,
        octreeDynamicCap: 14000,
      };
    case 'ultra_180k':
      return {
        nStellarMacro: 13500,
        nDustMacro: 7200,
        baseResolvedStars: 48000,
        octreeDynamicCap: 96000,
      };
    case 'desktop_96k':
    default:
      return {
        nStellarMacro: 8400,
        nDustMacro: 4600,
        baseResolvedStars: 26000,
        octreeDynamicCap: 76000,
      };
  }
}

export function boxMullerF32(u1: number, u2: number): number {
  const r = Math.sqrt(-2.0 * Math.log(Math.max(u1, 1e-7)));
  return r * Math.cos(2.0 * Math.PI * u2);
}

export function quatFromTangentAndNormal(
  tx: number,
  ty: number,
  tz: number,
  uzx = 0,
  uzy = 0,
  uzz = 1,
): [number, number, number, number] {
  const tn = Math.max(Math.hypot(tx, ty, tz), 1e-8);
  const x0 = tx / tn;
  const x1 = ty / tn;
  const x2 = tz / tn;

  // Local z = normal orthogonalised against x
  const dotXZ = x0 * uzx + x1 * uzy + x2 * uzz;
  let z0 = uzx - dotXZ * x0;
  let z1 = uzy - dotXZ * x1;
  let z2 = uzz - dotXZ * x2;
  const zn = Math.hypot(z0, z1, z2);
  if (zn < 1e-5) {
    z0 = 0;
    z1 = 0;
    z2 = 1;
  } else {
    z0 /= zn;
    z1 /= zn;
    z2 /= zn;
  }
  // Local y = z cross x
  const y0 = z1 * x2 - z2 * x1;
  const y1 = z2 * x0 - z0 * x2;
  const y2 = z0 * x1 - z1 * x0;

  // Columns [x, y, z] -> quaternion [qx, qy, qz, qw]
  const m00 = x0;
  const m01 = y0;
  const m02 = z0;
  const m10 = x1;
  const m11 = y1;
  const m12 = z1;
  const m20 = x2;
  const m21 = y2;
  const m22 = z2;
  const tr = m00 + m11 + m22;
  let qx = 0;
  let qy = 0;
  let qz = 0;
  let qw = 1;
  if (tr > 0) {
    const s = Math.sqrt(tr + 1.0) * 2;
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  const qn = Math.max(Math.hypot(qx, qy, qz, qw), 1e-8);
  return [qx / qn, qy / qn, qz / qn, qw / qn];
}

export function buildGalaxyStructureContext(params: ProceduralGalaxyParams): GalaxyStructureContext {
  const seed = params.seed >>> 0;
  const armsEff = params.unrestricted
    ? Math.max(0, Math.round(params.arms))
    : Math.min(Math.max(0, Math.round(params.arms)), 8);
  const winding: 1 | -1 = (params.winding ?? 1) < 0 ? -1 : 1;
  const pitchRad = (Math.min(Math.max(params.pitchDeg, 4.5), 58) * Math.PI) / 180;
  const tanPitch = Math.tan(pitchRad);

  // Combine params.vary AND params.flocc continuously so the Flocculence slider is NEVER dead!
  const floccClamped = Math.min(Math.max(params.flocc, 0.0), 1.0);
  const baseVary = params.vary !== undefined ? Math.min(Math.max(params.vary, 0.0), 1.5) : 0.42;
  const vary = params.scaffoldOnly
    ? 0.0
    : Math.min(baseVary * (0.68 + 0.75 * floccClamped) + 0.34 * floccClamped, 1.55);

  // Continuous C1 morphological blend weights (zero boolean cliffs!)
  const wBar = smoothstep01(0.0, 0.32, params.bar);
  const armAct = params.armStrength * Math.min(armsEff, 1);
  const wEllip = smoothstep01(0.58, 0.88, params.bulge) * (1.0 - smoothstep01(0.0, 0.28, armAct));
  const wFlocc = params.scaffoldOnly ? 0.0 : smoothstep01(0.45, 0.90, floccClamped);

  // Dimensionless flat-core rotation curve Omega(R) = (R^2 + r_c^2)^-1/2 & corotation radius R_CR
  const rCoreRot = Math.max(0.14, 0.32 - 0.14 * Math.min(params.bulge, 1.0));
  const rBarTipFull = Math.max(params.barLen, 0.25) * BAR_TIP_R;
  const rCorotation =
    wBar > 0.05
      ? Math.max(1.28 * rBarTipFull * wBar + (1.0 - wBar) * 2.35, 2.22)
      : 2.35 + 0.35 * floccClamped;
  const omegaPattern = 1.0 / Math.hypot(rCorotation, rCoreRot);

  const arms: ArmVariation[] = [];
  const nA = Math.max(1, armsEff);
  let basePitchMult = 1.0;
  for (let k = 0; k < nA; k++) {
    const idx = 100 + k;
    const g0 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 0),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 1),
    );
    if (k === 0) basePitchMult = 1 + 0.09 * vary * g0;
    const pm = k === 0 ? basePitchMult : basePitchMult * (1 + 0.11 * vary * g0);
    const amp = 1.0 - 0.25 * Math.min(vary, 1.0) * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2);
    const gPh = boxMullerF32(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 3),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
    );
    const phase = 0.14 * vary * gPh;
    const rMax = 2.95 + 1.35 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 5);
    const wiggleAmp = 0.15 * vary * randF32(seed, STREAM_PHOTO_VARIATION, idx, 6);
    const wiggleFreq = 1.6 + 2.2 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 7);
    const wigglePhase = 2 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 8);
    arms.push({ pitchMult: pm, amp, phase, rMax, wiggleAmp, wiggleFreq, wigglePhase });
  }

  // Quasi-periodic Poisson-clustered Kim & Ostriker (2002, 2006) magneto-Jeans sheared feathers (30-55 deg to arm!)
  const rBarMin = 0.18 * (1.0 - wBar) + wBar * (rBarTipFull + 0.04);
  const rSpurMax = Math.max(rBarMin + 0.45, Math.min(rCorotation * 0.96, 3.05));
  const spurs: SpurVariation[] = [];
  const spursPerArm = 24;
  const nSpurs = armsEff > 0 && !params.scaffoldOnly ? Math.min(96, armsEff * spursPerArm) : 0;
  const armPitchDeg = (Math.atan(tanPitch) * 180) / Math.PI;
  for (let s = 0; s < nSpurs; s++) {
    const idx = 300 + s;
    const armIdx = s % Math.max(1, armsEff);
    const jInArm = Math.floor(s / Math.max(1, armsEff));
    const nInArm = Math.max(1, Math.ceil(nSpurs / Math.max(1, armsEff)));
    const clusterWarp = 0.075 * Math.sin(2.7 * jInArm + (seed % 37) * 0.21);
    const uJ = Math.min(
      Math.max(
        (jInArm + 0.5 + 0.92 * (randF32(seed, STREAM_PHOTO_VARIATION, idx, 0) - 0.5)) / nInArm + clusterWarp,
        0.015,
      ),
      0.985,
    );
    const r0 = rBarMin * Math.pow(rSpurMax / Math.max(rBarMin, 0.14), uJ);
    // Launch at +34..+54 deg steeper pitch than the host spiral arm so feathers cross the interarm cleanly!
    const deltaLaunchDeg = 34.0 + 20.0 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 1);
    const launchDeg = Math.min(armPitchDeg + deltaLaunchDeg, 74.0);
    const uLen = randF32(seed, STREAM_PHOTO_VARIATION, idx, 2);
    spurs.push({
      armIdx,
      r0,
      length: (0.20 + 0.56 * Math.pow(uLen, 1.28)) * (0.72 + 0.22 * r0),
      launchTanPitch: Math.tan((launchDeg * Math.PI) / 180),
      shearFactor: 0.48 + 0.45 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 3),
      amp: 0.62 + 0.38 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
      meanderPhase: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 5),
    });
  }

  // Outer-disc spiral arm bifurcations / secondary branches (M51 / M74 / M101, 1-2 branches per primary arm)
  const armBranches: ArmBranchVariation[] = [];
  if (armsEff >= 2 && !params.scaffoldOnly) {
    const nBranches = Math.min(6, armsEff + (armsEff === 2 ? 1 : 0));
    for (let b = 0; b < nBranches; b++) {
      const idx = 520 + b;
      const parentArmIdx = b % armsEff;
      const rFork = Math.max(rBarMin + 0.35, 0.95 + 0.85 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 0));
      const branchDeltaDeg = 8.5 + 8.5 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 1);
      const branchPitchRad = Math.min(((armPitchDeg + branchDeltaDeg) * Math.PI) / 180, 1.15);
      armBranches.push({
        parentArmIdx,
        rFork,
        rMax: Math.min(rFork + 0.95 + 0.75 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2), 3.35),
        tanPitchBranch: Math.tan(branchPitchRad),
        amp: 0.48 + 0.24 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 3),
        wigglePhase: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
      });
    }
  }

  // 96-wavelet Swing-Amplified flocculent fleece (Julian & Toomre 1966 / NGC 4414)
  const flocWavelets: FlocWavelet[] = [];
  if (!params.scaffoldOnly) {
    for (let w = 0; w < 96; w++) {
      const idx = 700 + w;
      const uR = randF32(seed, STREAM_PHOTO_VARIATION, idx, 0);
      const r0 = 0.24 + 2.95 * Math.pow(uR, 0.78);
      flocWavelets.push({
        r0,
        phi0: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 1),
        dPhiHalf: (0.16 + 0.36 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2)) / Math.sqrt(Math.max(r0, 0.35)),
        sigR: 0.052 + 0.036 * r0,
        tanPitchLocal: Math.max(0.14, tanPitch * (0.75 + 0.55 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 3))),
        amp: 0.55 + 0.45 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
      });
    }
  }

  const ctxObj: GalaxyStructureContext = {
    params,
    armsEff,
    winding,
    tanPitch,
    barAngleRad: (params.barAngleDeg * Math.PI) / 180,
    warpAngleRad: ((params.warpAngleDeg ?? 25) * Math.PI) / 180,
    ramAngleRad: ((params.ramAngleDeg ?? 135) * Math.PI) / 180,
    wBar,
    wEllip,
    wFlocc,
    rCoreRot,
    rCorotation,
    omegaPattern,
    arms,
    spurs,
    armBranches,
    flocWavelets,
    sfComplexes: [],
    sfComplexCdf: new Float64Array(0),
    superbubbles: [],
    anchors: [],
  };

  // Populate 3-Tier Soneira-Peebles Hierarchical Star-Forming Complex Tree (D_2 = 1.20 => xi(r) ~ r^-0.80)
  // & 64 Irregular Harmonic SF-Cleared Superbubble Cavities (<0.12 ms once per model rebuild!)
  if (!params.scaffoldOnly && armsEff > 0 && wEllip < 0.95) {
    const nGma = 34;
    const hubs: SfComplexHub[] = [];
    const tier2Centers: { x: number; y: number; r: number; r2: number; tang: number; mass: number }[] = [];

    for (let g = 0; g < nGma; g++) {
      const gId = 1200 + g;
      const uType = randF32(seed, STREAM_PHOTO_VARIATION, gId, 0);
      const uRad = randF32(seed, STREAM_PHOTO_VARIATION, gId, 1);
      const gMassZ = boxMullerF32(
        Math.max(randF32(seed, STREAM_PHOTO_VARIATION, gId, 2), 1e-6),
        randF32(seed, STREAM_PHOTO_VARIATION, gId, 3),
      );
      let r1 = 0.16 + 2.55 * Math.pow(uRad, 0.84);
      let phi1 = 0;
      let tang1 = 0;
      let armIdx = g % armsEff;
      let isSpurOrBranch = false;
      let hubMode: 0 | 1 | 2 | 3 = 0; // 0 = main arm, 1 = spur, 2 = branch, 3 = flocc
      let spIdxCur = 0;
      let sPosCur = 0.5;
      let brIdxCur = 0;

      if (wFlocc > 0.2 && uType < 0.72 * wFlocc && flocWavelets.length > 0) {
        const fw = flocWavelets[g % flocWavelets.length]!;
        const dPhi = (randF32(seed, STREAM_PHOTO_VARIATION, gId, 4) * 2 - 1) * fw.dPhiHalf;
        phi1 = fw.phi0 + dPhi;
        r1 = Math.max(0.16, fw.r0 * Math.exp(winding * dPhi * fw.tanPitchLocal));
        tang1 = phi1 + winding * (Math.PI * 0.5 - Math.atan(fw.tanPitchLocal));
        isSpurOrBranch = true;
        hubMode = 3;
      } else if (uType < 0.16 && spurs.length > 0) {
        spIdxCur = (g * 3) % spurs.length;
        sPosCur = 0.16 + 0.68 * uRad;
        const pt = evalSpurPoint(ctxObj, spIdxCur, sPosCur, 0.0);
        r1 = pt.r;
        phi1 = pt.phi;
        tang1 = pt.tangentAngle;
        armIdx = spurs[spIdxCur]!.armIdx;
        isSpurOrBranch = true;
        hubMode = 1;
      } else if (uType < 0.28 && armBranches.length > 0) {
        brIdxCur = g % armBranches.length;
        const br = armBranches[brIdxCur]!;
        r1 = br.rFork + (br.rMax - br.rFork) * (0.12 + 0.82 * uRad);
        const kinB = evalSpiralKinematics(ctxObj, r1);
        phi1 = evalArmBranchAngleAtR(ctxObj, br, r1, kinB.dustPhaseRad);
        tang1 = phi1 + winding * (Math.PI * 0.5 - Math.atan(br.tanPitchBranch));
        armIdx = br.parentArmIdx;
        isSpurOrBranch = true;
        hubMode = 2;
      } else {
        const kin1 = evalSpiralKinematics(ctxObj, r1);
        phi1 = spiralArmAngleAtR(ctxObj, armIdx, r1, kin1.dustPhaseRad);
        const pitchLoc = Math.atan(tanPitch * (arms[armIdx]?.pitchMult ?? 1));
        tang1 = phi1 + winding * (Math.PI * 0.5 - pitchLoc);
        hubMode = 0;
      }

      const kinG = evalSpiralKinematics(ctxObj, r1);
      const sinPitchArm = tanPitch / Math.hypot(1.0, tanPitch);
      // Pareto/LogNormal giant complex mass distribution (3-5 giant 30-Dor/NGC-604 complexes + many smaller GMAs!)
      const m1 =
        Math.exp(Math.min(Math.max(0.82 * gMassZ, -1.8), 2.1)) *
        (0.28 + 0.85 * kinG.shockGate) *
        (isSpurOrBranch ? 0.58 : 1.0) *
        Math.exp(-0.34 * r1);
      const scaleR1 = (0.092 + 0.040 * r1) * (0.75 + 0.35 * Math.min(m1, 2.2));
      const tx1 = Math.cos(tang1);
      const ty1 = Math.sin(tang1);
      const nx1 = -ty1;
      const ny1 = tx1;
      const x1 = r1 * Math.cos(phi1);
      const y1 = r1 * Math.sin(phi1);

      for (let c2 = 0; c2 < 3; c2++) {
        const c2Id = 1500 + g * 3 + c2;
        const sPar2 = (randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 0) * 2 - 1) * 1.22 * scaleR1;
        const gPerp2 = boxMullerF32(
          Math.max(randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 1), 1e-6),
          randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 2),
        );
        const sPerp2 = Math.min(Math.max(gPerp2, -2.0), 2.0) * 0.28 * scaleR1;
        const scaleR2 = 0.40 * scaleR1;
        const m2 = m1 * (0.35 + 1.35 * Math.pow(randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 3), 1.7));

        let r2Cyl = r1;
        let phi2 = phi1;
        let tang2 = tang1;
        if (hubMode === 0) {
          r2Cyl = Math.max(0.11, r1 + sPar2 * sinPitchArm);
          const kin2 = evalSpiralKinematics(ctxObj, r2Cyl);
          phi2 = spiralArmAngleAtR(ctxObj, armIdx, r2Cyl, kin2.dustPhaseRad) + sPerp2 / Math.max(r2Cyl, 0.18);
          const pitch2 = Math.atan(tanPitch * (arms[armIdx]?.pitchMult ?? 1));
          tang2 = phi2 + winding * (Math.PI * 0.5 - pitch2) + (randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 4) - 0.5) * 0.26;
        } else if (hubMode === 2) {
          const br = armBranches[brIdxCur]!;
          const sinBr = br.tanPitchBranch / Math.hypot(1.0, br.tanPitchBranch);
          r2Cyl = Math.min(Math.max(br.rFork + 0.03, r1 + sPar2 * sinBr), br.rMax + 0.15);
          const kin2 = evalSpiralKinematics(ctxObj, r2Cyl);
          phi2 = evalArmBranchAngleAtR(ctxObj, br, r2Cyl, kin2.dustPhaseRad) + sPerp2 / Math.max(r2Cyl, 0.22);
          tang2 = phi2 + winding * (Math.PI * 0.5 - Math.atan(br.tanPitchBranch)) + (randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 4) - 0.5) * 0.26;
        } else if (hubMode === 1) {
          const sp = spurs[spIdxCur]!;
          const s2 = Math.min(Math.max(sPosCur + sPar2 / Math.max(sp.length, 0.22), 0.04), 0.96);
          const pt2 = evalSpurPoint(ctxObj, spIdxCur, s2, 0.0);
          r2Cyl = pt2.r;
          phi2 = pt2.phi + (sPerp2 * 0.65) / Math.max(r2Cyl, 0.20);
          tang2 = pt2.tangentAngle + (randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 4) - 0.5) * 0.24;
        } else {
          const x2c = x1 + tx1 * sPar2 + nx1 * sPerp2;
          const y2c = y1 + ty1 * sPar2 + ny1 * sPerp2;
          r2Cyl = Math.max(Math.hypot(x2c, y2c), 0.10);
          phi2 = Math.atan2(y2c, x2c);
          tang2 = tang1 + (randF32(seed, STREAM_PHOTO_VARIATION, c2Id, 4) - 0.5) * 0.30;
        }
        const x2 = r2Cyl * Math.cos(phi2);
        const y2 = r2Cyl * Math.sin(phi2);
        tier2Centers.push({ x: x2, y: y2, r: r2Cyl, r2: scaleR2, tang: tang2, mass: m2 });

        const tx2 = Math.cos(tang2);
        const ty2 = Math.sin(tang2);
        const nx2 = -ty2;
        const ny2 = tx2;
        for (let c3 = 0; c3 < 3; c3++) {
          const c3Id = 2000 + (g * 3 + c2) * 3 + c3;
          const sPar3 = (randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 0) * 2 - 1) * 1.18 * scaleR2;
          const gPerp3 = boxMullerF32(
            Math.max(randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 1), 1e-6),
            randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 2),
          );
          const sPerp3 = Math.min(Math.max(gPerp3, -1.9), 1.9) * 0.28 * scaleR2;
          const scaleR3 = 0.40 * scaleR2;
          const m3 = m2 * (0.28 + 1.65 * Math.pow(randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 3), 1.9));

          let r3 = r2Cyl;
          let phi3 = phi2;
          let tang3 = tang2;
          if (hubMode === 0) {
            r3 = Math.max(0.09, r2Cyl + sPar3 * sinPitchArm);
            const kin3 = evalSpiralKinematics(ctxObj, r3);
            phi3 = spiralArmAngleAtR(ctxObj, armIdx, r3, kin3.dustPhaseRad) + (sPerp2 + sPerp3) / Math.max(r3, 0.18);
            const pitch3 = Math.atan(tanPitch * (arms[armIdx]?.pitchMult ?? 1));
            tang3 = phi3 + winding * (Math.PI * 0.5 - pitch3) + (randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 4) - 0.5) * 0.24;
          } else if (hubMode === 2) {
            const br = armBranches[brIdxCur]!;
            const sinBr = br.tanPitchBranch / Math.hypot(1.0, br.tanPitchBranch);
            r3 = Math.min(Math.max(br.rFork + 0.02, r2Cyl + sPar3 * sinBr), br.rMax + 0.20);
            const kin3 = evalSpiralKinematics(ctxObj, r3);
            phi3 = evalArmBranchAngleAtR(ctxObj, br, r3, kin3.dustPhaseRad) + (sPerp2 + sPerp3) / Math.max(r3, 0.22);
            tang3 = phi3 + winding * (Math.PI * 0.5 - Math.atan(br.tanPitchBranch)) + (randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 4) - 0.5) * 0.24;
          } else if (hubMode === 1) {
            const sp = spurs[spIdxCur]!;
            const s3 = Math.min(Math.max(sPosCur + (sPar2 + sPar3) / Math.max(sp.length, 0.22), 0.03), 0.98);
            const pt3 = evalSpurPoint(ctxObj, spIdxCur, s3, 0.0);
            r3 = pt3.r;
            phi3 = pt3.phi + ((sPerp2 + sPerp3) * 0.65) / Math.max(r3, 0.20);
            tang3 = pt3.tangentAngle + (randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 4) - 0.5) * 0.22;
          } else {
            const x3 = x2 + tx2 * sPar3 + nx2 * sPerp3;
            const y3 = y2 + ty2 * sPar3 + ny2 * sPerp3;
            r3 = Math.max(Math.hypot(x3, y3), 0.08);
            phi3 = Math.atan2(y3, x3);
            tang3 = tang2 + (randF32(seed, STREAM_PHOTO_VARIATION, c3Id, 4) - 0.5) * 0.26;
          }
          hubs.push({
            rShock: r3,
            phiShock: phi3,
            tangentAngle: tang3,
            radius: scaleR3,
            massWeight: Math.max(m3, 1e-5),
            gmaScale: scaleR1,
            armIdx,
            isSpurOrBranch,
          });
        }
      }
    }

    const cdf = new Float64Array(hubs.length);
    let accM = 0;
    for (let i = 0; i < hubs.length; i++) {
      accM += hubs[i]!.massWeight;
      cdf[i] = accM;
    }
    if (accM > 1e-12) {
      for (let i = 0; i < hubs.length; i++) cdf[i] = cdf[i]! / accM;
    }
    ctxObj.sfComplexes = hubs;
    ctxObj.sfComplexCdf = cdf;

    // Seed 64 irregular harmonic SF-cleared superbubble cavities (42 active complex bubbles + 22 sheared interarm relics)
    tier2Centers.sort((a, b) => b.mass - a.mass);
    const bubbles: SuperbubbleCavity[] = [];
    const nActiveBub = Math.min(42, tier2Centers.length);
    for (let b = 0; b < nActiveBub; b++) {
      const tc = tier2Centers[b]!;
      const bId = 3100 + b;
      const kinB = evalSpiralKinematics(ctxObj, tc.r);
      const uAge = randF32(seed, STREAM_PHOTO_VARIATION, bId, 0);
      const driftPhi = kinB.driftPerUnitTime * (0.26 + 0.52 * uAge);
      const phiB = Math.atan2(tc.y, tc.x) + driftPhi;
      bubbles.push({
        x: tc.r * Math.cos(phiB),
        y: tc.r * Math.sin(phiB),
        radius: Math.min(Math.max(tc.r2 * (0.85 + 1.15 * uAge), 0.034), 0.13),
        harmA2: 0.16 + 0.14 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 1),
        harmP2: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, bId, 2),
        harmA3: 0.10 + 0.12 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 3),
        harmP3: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, bId, 4),
        aspect: 1.15 + 0.45 * uAge,
        angleRad: tc.tang,
      });
    }
    for (let b = 0; b < 22; b++) {
      const bId = 3200 + b;
      const rRel = 0.36 + 2.05 * Math.pow(randF32(seed, STREAM_PHOTO_VARIATION, bId, 0), 0.85);
      const phiRel = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, bId, 1);
      bubbles.push({
        x: rRel * Math.cos(phiRel),
        y: rRel * Math.sin(phiRel),
        radius: 0.062 + 0.115 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 2),
        harmA2: 0.20 + 0.14 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 3),
        harmP2: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, bId, 4),
        harmA3: 0.12 + 0.10 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 5),
        harmP3: 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, bId, 6),
        aspect: 1.45 + 0.45 * randF32(seed, STREAM_PHOTO_VARIATION, bId, 7),
        angleRad: phiRel + winding * (Math.PI * 0.5 - 0.55),
      });
    }
    ctxObj.superbubbles = bubbles;
  }

  return ctxObj;
}

/** O(log N) binary-search draw from the 3-tier Soneira-Peebles `ctx.sfComplexes` CDF. */
export function sampleSfComplexHub(ctx: GalaxyStructureContext, u01: number): SfComplexHub | null {
  const n = ctx.sfComplexes.length;
  if (n === 0) return null;
  let lo = 0;
  let hi = n - 1;
  const cdf = ctx.sfComplexCdf;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if ((cdf[mid] ?? 1) < u01) lo = mid + 1;
    else hi = mid;
  }
  return ctx.sfComplexes[lo] ?? null;
}

/** Azimuthal angle along outer-disc spiral arm bifurcation `br` at radius `r >= br.rFork`. */
export function evalArmBranchAngleAtR(
  ctx: GalaxyStructureContext,
  br: ArmBranchVariation,
  r: number,
  phaseShiftRad = 0,
): number {
  const phiFork = spiralArmAngleAtR(ctx, br.parentArmIdx, br.rFork, phaseShiftRad);
  const u = Math.log(Math.max(r / Math.max(br.rFork, 0.15), 1.0));
  const wig = 0.045 * Math.sin(3.4 * u + br.wigglePhase) * smoothstep01(0.0, 0.22, u);
  return phiFork + ctx.winding * (u / Math.max(br.tanPitchBranch, 0.12) + wig);
}

/** Smoothly interpolated cylindrical radius of the hooked bar tip (`0.28` unbarred -> `bLen * BAR_TIP_R` barred). */
export function barTipRadius(ctx: GalaxyStructureContext): number {
  const rBarFull = Math.max(ctx.params.barLen, 0.25) * BAR_TIP_R;
  return 0.28 + ctx.wBar * (rBarFull - 0.28);
}

/** Smoothly interpolated azimuthal angle of the hooked bar tip feeding spiral arm `armK`. */
export function barTipAngle(ctx: GalaxyStructureContext, armK: number): number {
  const m = Math.max(1, ctx.armsEff);
  const hookPhi = ctx.wBar * ctx.winding * BAR_TIP_PHASE;
  return ctx.barAngleRad + (2.0 * Math.PI * (armK % m)) / m + hookPhi;
}

/**
 * Roberts (1969) / Egusa et al. (2009) dynamical spiral density-wave kinematics at radius `r`:
 * - `deltaOmega`: Omega(r) - Omega_p (>0 inside corotation, <0 outside corotation)
 * - `shockGate`: M_perp^2 / (1 + M_perp^2) in [0, 1] (vanishes smoothly at corotation R_CR!)
 * - `dustPhaseRad`: +chi * sgn(deltaOmega) * delta_0 * shockGate (inner concave shock inside R_CR!)
 * - `driftPerUnitTime`: -chi * deltaOmega (downstream stellar aging drift from the dust shock!)
 */
export function evalSpiralKinematics(
  ctx: GalaxyStructureContext,
  r: number,
): {
  omega: number;
  deltaOmega: number;
  shockGate: number;
  dustPhaseRad: number;
  driftPerUnitTime: number;
} {
  const rSafe = Math.max(r, 0.06);
  const omega = 1.0 / Math.hypot(rSafe, ctx.rCoreRot);
  const deltaOmega = omega - ctx.omegaPattern;
  const sinPitch = ctx.tanPitch / Math.hypot(1.0, ctx.tanPitch);
  const csEff = 0.046;
  const machPerp = (rSafe * Math.abs(deltaOmega) * sinPitch) / csEff;
  const shockGate = (machPerp * machPerp) / (1.0 + machPerp * machPerp);
  const mNorm = Math.max(ctx.armsEff * 0.5, 1.0);
  const sgn = deltaOmega >= 0 ? 1.0 : -1.0;
  const dustPhaseRad = ctx.winding * sgn * (0.165 / mNorm) * shockGate;
  return {
    omega,
    deltaOmega,
    shockGate,
    dustPhaseRad,
    driftPerUnitTime: -ctx.winding * deltaOmega,
  };
}

/**
 * Buta (2017) / Kim et al. (2014) bar-swept dark disc cavity factor G_gap in [0.26, 1.0]
 * creating NGC 1300 / NGC 1365's characteristic low-surface-brightness spacers beside the bar shaft!
 */
export function evalBarSweptGap(ctx: GalaxyStructureContext, x: number, y: number): number {
  const barStr = Math.min(Math.max(ctx.params.bar, 0.0), 1.0) * ctx.wBar;
  if (barStr <= 1e-3) return 1.0;
  const r = Math.hypot(x, y);
  const bLen = Math.max(ctx.params.barLen, 0.25);
  const aX2 = 0.17 * bLen;
  if (r <= 1.15 * aX2 || r >= 1.15 * bLen) return 1.0;

  const cb = Math.cos(ctx.barAngleRad);
  const sb = Math.sin(ctx.barAngleRad);
  const yBar = -x * sb + y * cb;
  const sin2Theta = (yBar * yBar) / Math.max(r * r, 1e-6);
  const wRad =
    smoothstep01(1.18 * aX2, 0.38 * bLen, r) * (1.0 - smoothstep01(0.82 * bLen, 1.12 * bLen, r));
  return 1.0 - 0.72 * barStr * wRad * Math.pow(sin2Theta, 0.85);
}

/** 3D integral-sign outer disc S-warp z_warp(R, phi) in h_R (van der Kruit & Searle / NGC 4013). */
export function evalDiscWarpZ(ctx: GalaxyStructureContext, r: number, phi: number): number {
  const wStr = ctx.params.warpStrength ?? 0;
  if (wStr <= 1e-4 || r <= 1.25) return 0;
  const dr = r - 1.25;
  const amp = (wStr * (dr * dr)) / (1.0 + 0.45 * dr * dr);
  return amp * Math.sin(phi - ctx.warpAngleRad);
}

/**
 * Azimuthal angle phi_arm(R) of spiral arm k at cylindrical radius R (with C-infinity smooth bar-to-arm join!).
 */
export function spiralArmAngleAtR(
  ctx: GalaxyStructureContext,
  armK: number,
  r: number,
  phaseShiftRad = 0,
): number {
  const av = ctx.arms[armK % ctx.arms.length]!;
  const r0 = barTipRadius(ctx);
  const wig = av.wiggleAmp * Math.sin(av.wiggleFreq * Math.log(Math.max(r, 0.12)) + av.wigglePhase);

  if (ctx.wBar > 1e-4) {
    const rClamped = ctx.wBar > 0.99 ? Math.max(r, r0) : Math.max(r, 0.08 + ctx.wBar * (r0 - 0.08));
    const u = Math.log(Math.max(rClamped / r0, 1e-4));
    const pRad = Math.atan(Math.max(ctx.tanPitch * av.pitchMult, 0.075));
    const ramp = 1.0 - ctx.wBar + ctx.wBar * smoothstep01(r0, r0 + 0.65, r);
    return (
      barTipAngle(ctx, armK) +
      phaseShiftRad +
      ctx.winding * (barWindingCpu(pRad, Math.max(u, 0.0), ctx.wBar) + Math.min(u, 0.0) / Math.tan(pRad) + ramp * (av.phase + wig))
    );
  }

  const basePhi =
    ctx.barAngleRad + (2.0 * Math.PI * (armK % Math.max(1, ctx.armsEff))) / Math.max(1, ctx.armsEff);
  const logPart = Math.log(Math.max(r, 0.08) / r0) / Math.max(ctx.tanPitch * av.pitchMult, 0.075);
  return basePhi + phaseShiftRad + ctx.winding * (av.phase + logPart + wig);
}

/**
 * Evaluate exact 3D curved position & local tangent of sheared Kim & Ostriker feather `spurIdx` at `s in [0, 1]`.
 */
export function evalSpurPoint(
  ctx: GalaxyStructureContext,
  spurIdx: number,
  sFrac: number,
  extraPhaseRad = 0,
): { r: number; phi: number; x: number; y: number; tangentAngle: number } {
  const sp = ctx.spurs[spurIdx % Math.max(1, ctx.spurs.length)]!;
  const s = Math.min(Math.max(sFrac, 0.0), 1.0);
  const kin0 = evalSpiralKinematics(ctx, sp.r0);
  const dirSgn = kin0.deltaOmega >= 0 ? 1.0 : -1.0;
  const r = Math.max(0.12, sp.r0 + dirSgn * s * sp.length);
  const phiBase = spiralArmAngleAtR(ctx, sp.armIdx, sp.r0, kin0.dustPhaseRad + extraPhaseRad);

  // Differential shear q_shear = -d ln Omega / d ln R bends feather trailing downstream while keeping
  // pitch 30-55 deg steeper than the host arm (capped at 0.26 so feathers NEVER bend parallel into stripes!)
  const qShear = (sp.r0 * sp.r0) / (sp.r0 * sp.r0 + ctx.rCoreRot * ctx.rCoreRot);
  const scaleL = sp.length / Math.max(sp.r0, 0.18);
  const invTanArm = 1.0 / Math.max(ctx.tanPitch, 0.12);
  const invTanLaunch = 1.0 / Math.max(sp.launchTanPitch, 0.35);
  const meander = (0.022 * Math.sin(4.4 * s + sp.meanderPhase) * s) / Math.max(r, 0.25);
  const phi =
    phiBase +
    ctx.winding * dirSgn * scaleL * (s * invTanLaunch + 0.26 * sp.shearFactor * qShear * s * s * invTanArm) +
    meander;

  const drDs = dirSgn * sp.length;
  const dphiDs =
    ctx.winding * dirSgn * scaleL * (invTanLaunch + 0.52 * sp.shearFactor * qShear * s * invTanArm) +
    (0.022 * (4.4 * Math.cos(4.4 * s + sp.meanderPhase) * s + Math.sin(4.4 * s + sp.meanderPhase))) /
      Math.max(r, 0.25);
  const tx = drDs * Math.cos(phi) - r * dphiDs * Math.sin(phi);
  const ty = drDs * Math.sin(phi) + r * dphiDs * Math.cos(phi);
  const tangentAngle = Math.atan2(ty, tx);
  return { r, phi, x: r * Math.cos(phi), y: r * Math.sin(phi), tangentAngle };
}

/** Evaluate Swing-Amplified flocculent fleece response in [0, 1] at `(r, phi)` (NGC 4414). */
export function evalFlocculentResponse(
  ctx: GalaxyStructureContext,
  r: number,
  phi: number,
  radialEdgeShift = 0.0,
): { fleece: number; tangentAngle: number } {
  const chi = ctx.winding;
  if (ctx.flocWavelets.length === 0 || r < 0.14 || r > 3.85) {
    return { fleece: 0, tangentAngle: phi + chi * (Math.PI * 0.5 - Math.atan(ctx.tanPitch)) };
  }
  let best = 0;
  let bestPitch = ctx.tanPitch;
  for (let i = 0; i < ctx.flocWavelets.length; i++) {
    const w = ctx.flocWavelets[i]!;
    if (Math.abs(r - w.r0) > w.sigR * 3.8) continue;
    let dPhi = ((phi - w.phi0) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    if (Math.abs(dPhi) > w.dPhiHalf * 2.6) continue;
    const rSpine = w.r0 * Math.exp(chi * dPhi * w.tanPitchLocal) + radialEdgeShift;
    const dr = (r - rSpine) / w.sigR;
    const da = dPhi / w.dPhiHalf;
    const val = w.amp * Math.exp(-0.5 * (dr * dr + da * da));
    if (val > best) {
      best = val;
      bestPitch = w.tanPitchLocal;
    }
  }
  return {
    fleece: Math.min(best, 1.0),
    tangentAngle: phi + chi * (Math.PI * 0.5 - Math.atan(bestPitch)),
  };
}

/**
 * Broad symmetric old-stellar NIR potential density wave (Pour-Imani et al. 2016: >1 Gyr backbone).
 */
export function evalSpiralPotentialResponse(
  ctx: GalaxyStructureContext,
  r: number,
  phi: number,
): number {
  if (ctx.armsEff <= 0 || ctx.params.armStrength <= 1e-3) return 0;
  const rInnerCut = 0.20 + ctx.wBar * (Math.max(ctx.params.barLen, 0.25) * 0.90 - 0.20);
  const rFull = 0.44 + ctx.wBar * (barTipRadius(ctx) + 0.14 - 0.44);
  const innerGate = smoothstep01(rInnerCut, rFull, r);
  if (innerGate <= 1e-3) return 0;

  const m = ctx.armsEff;
  const radialFlare = Math.pow(Math.min(Math.max(r, 0.35), 3.0), 0.38);
  const sigPhiOld = Math.max(((0.30 + 0.46 * ctx.params.armWidth) * radialFlare) / Math.max(m * 0.5, 1), 0.09);
  let best = 0;
  for (let k = 0; k < m; k++) {
    const av = ctx.arms[k]!;
    const phiArm = spiralArmAngleAtR(ctx, k, r, 0.0);
    const dPhi = ((phi - phiArm) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    const outerGate = Math.exp(-Math.max(r - av.rMax, 0) * 1.25);
    const segMod = 1.0 + 0.24 * Math.sin(2.8 * Math.log(Math.max(r, 0.2)) + av.wigglePhase);
    const resp = av.amp * segMod * outerGate * Math.exp(-0.5 * (dPhi / sigPhiOld) ** 2);
    if (resp > best) best = resp;
  }
  for (let b = 0; b < ctx.armBranches.length; b++) {
    const br = ctx.armBranches[b]!;
    if (r <= br.rFork || r > br.rMax + 0.45) continue;
    const phiBr = evalArmBranchAngleAtR(ctx, br, r, 0.0);
    const dPhi = ((phi - phiBr) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    const forkEnv = smoothstep01(br.rFork, br.rFork + 0.25, r) * Math.exp(-Math.max(r - br.rMax, 0) * 1.6);
    const resp = br.amp * forkEnv * Math.exp(-0.5 * (dPhi / (sigPhiOld * 0.85)) ** 2);
    if (resp > best) best = resp;
  }
  return Math.min(best, 1.15) * innerGate * (1.0 - 0.72 * ctx.wFlocc);
}

/**
 * Evaluate spiral arm ridge response in [0, 1] and tangent direction at (R, phi).
 */
export function evalSpiralResponse(
  ctx: GalaxyStructureContext,
  r: number,
  phi: number,
  phaseOffsetRad = 0,
): { ridge: number; spurRidge: number; nearestArm: number; tangentAngle: number } {
  const chi = ctx.winding;
  if (ctx.armsEff <= 0 || ctx.params.armStrength <= 1e-3) {
    return { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + chi * Math.PI * 0.5 };
  }
  const rInnerCut = 0.16 + ctx.wBar * (Math.max(ctx.params.barLen, 0.25) * 0.90 - 0.16);
  const rFull = 0.38 + ctx.wBar * (barTipRadius(ctx) + 0.14 - 0.38);
  const innerGate = smoothstep01(rInnerCut, rFull, r);
  if (innerGate <= 1e-3) {
    return { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + chi * Math.PI * 0.5 };
  }

  const m = ctx.armsEff;
  // Radial arm-width flaring (sigma_arm ~ r^0.45) so arms broaden naturally into outer disc instead of constant-width tubes!
  const radialFlare = Math.pow(Math.min(Math.max(r, 0.32), 3.1), 0.45);
  const sigPhi = Math.max(((0.15 + 0.42 * ctx.params.armWidth) * radialFlare) / Math.max(m * 0.5, 1), 0.045);

  let bestRidge = 0;
  let bestArm = 0;
  for (let k = 0; k < m; k++) {
    const av = ctx.arms[k]!;
    const phiArm = spiralArmAngleAtR(ctx, k, r, phaseOffsetRad);
    let dPhi = ((phi - phiArm) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    // Asymmetric density-wave shock profile: steeper on inner concave upstream side (chi * dPhi > 0)
    if (dPhi * chi > 0) dPhi *= 1.42;
    const outerGate = Math.exp(-Math.max(r - av.rMax, 0) * 1.4);
    const segMod = 1.0 + 0.32 * Math.sin(3.1 * Math.log(Math.max(r, 0.18)) + av.wigglePhase * 1.3);
    const resp = av.amp * segMod * outerGate * Math.exp(-0.5 * (dPhi / sigPhi) ** 2);
    if (resp > bestRidge) {
      bestRidge = resp;
      bestArm = k;
    }
  }
  for (let b = 0; b < ctx.armBranches.length; b++) {
    const br = ctx.armBranches[b]!;
    if (r <= br.rFork || r > br.rMax + 0.38) continue;
    const phiBr = evalArmBranchAngleAtR(ctx, br, r, phaseOffsetRad);
    let dPhi = ((phi - phiBr) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    if (dPhi * chi > 0) dPhi *= 1.35;
    const forkEnv = smoothstep01(br.rFork, br.rFork + 0.22, r) * Math.exp(-Math.max(r - br.rMax, 0) * 1.7);
    const resp = br.amp * forkEnv * Math.exp(-0.5 * (dPhi / (sigPhi * 0.78)) ** 2);
    if (resp > bestRidge) {
      bestRidge = resp;
      bestArm = br.parentArmIdx;
    }
  }

  let spurBest = 0;
  for (let s = 0; s < ctx.spurs.length; s++) {
    const sp = ctx.spurs[s]!;
    const dr = Math.abs(r - sp.r0);
    if (dr > sp.length + 0.06) continue;
    const u = Math.min(Math.max((r - sp.r0) / Math.max(sp.length, 0.1), 0.0), 1.0);
    const pt = evalSpurPoint(ctx, s, u, phaseOffsetRad);
    const dPhi = ((phi - pt.phi) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    const env = sp.amp * Math.sin(u * Math.PI);
    const resp = env * Math.exp(-0.5 * (dPhi / (sigPhi * 0.52)) ** 2);
    if (resp > spurBest) spurBest = resp;
  }

  // Blend in Swing-Amplified flocculent fleece smoothly as flocc -> 1 (NGC 4414!)
  let grandScale = 1.0;
  let floccAdd = 0.0;
  let floccTan = 0.0;
  if (ctx.wFlocc > 1e-3) {
    grandScale = 1.0 - 0.80 * ctx.wFlocc;
    const fl = evalFlocculentResponse(ctx, r, phi, phaseOffsetRad * -0.18 * chi);
    floccAdd = ctx.wFlocc * fl.fleece;
    floccTan = fl.tangentAngle;
  }

  let pitchLocal = Math.atan(ctx.tanPitch * (ctx.arms[bestArm]?.pitchMult ?? 1));
  if (ctx.wBar > 1e-3) {
    const r0 = barTipRadius(ctx);
    const u = Math.min(Math.max(Math.log(Math.max(r, r0) / r0), 0.0), 0.5);
    const pBar = (1.0 - 0.5 * ctx.wBar) * pitchLocal + ctx.wBar * pitchLocal * u;
    pitchLocal = pBar;
  }
  const grandTan = phi + chi * (Math.PI * 0.5 - pitchLocal);
  const tangentAngle = ctx.wFlocc > 0.6 ? floccTan : grandTan;

  return {
    ridge: Math.min(bestRidge * grandScale + floccAdd, 1.0) * innerGate,
    spurRidge: spurBest * grandScale * innerGate,
    nearestArm: bestArm,
    tangentAngle,
  };
}

/**
 * TNG50 radial/vertical stellar population gradients + smooth C1 inside-out kinetic-AGN quenching
 * + continuous `knots` star-formation modulation (ZERO 0.14 or 0.50 step cliffs!).
 * Returns `[log10_age_yr, log10_Z_solar, sf_active_gate]`.
 */
export function evalTngStellarPopulation(
  ctx: GalaxyStructureContext,
  r: number,
  zAbs: number,
  armBoost: number,
  jitterU: number,
): [number, number, number] {
  const p = ctx.params;
  const qRad = p.quenchRadius ?? 0;
  // Smooth C1 inside-out quenching activation (quenchGate === 1.0 at qRad = 0, zero jump at qRad = 0 -> 0.05!)
  const qAct = smoothstep01(0.0, 0.22, qRad);
  const rawSig = 1.0 / (1.0 + Math.exp(-(r - qRad) / 0.18));
  const quenchGate = 1.0 - qAct * (1.0 - rawSig);

  // Continuous zBase & vertical thick-disc metal-poor drop (zero bulge > 0.7 or thick = 0.06 cliff!)
  const zBase = 0.08 + 0.04 * smoothstep01(0.45, 0.85, p.bulge);
  const hThick = Math.max(p.thick, 0.02);
  const logZ = Math.min(
    Math.max(zBase - 0.11 * r - 0.65 * Math.min(zAbs / hThick, 1.2) + (jitterU - 0.5) * 0.16, -1.45),
    0.24,
  );

  // Inside-out disc age gradient + smooth continuous `knots` * `armBoost` rejuvenation + smooth quench blend
  const thickFrac = Math.min(zAbs / Math.max(hThick * 1.15, 0.025), 1.0);
  const baseAge = 9.54 - 0.26 * Math.min(r, 3.2) + 0.42 * thickFrac + (jitterU - 0.5) * 0.26;
  const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.2);
  const sfArm = Math.pow(Math.min(Math.max(armBoost, 0.0), 1.0), 0.72) * Math.pow(knotsCont, 0.65);
  const activeAge = baseAge - sfArm * (2.05 + 0.40 * (1.0 - jitterU));
  const quenchedAge = Math.max(baseAge, 9.86 + 0.22 * (1.0 - quenchGate));
  const logAge = quenchedAge * (1.0 - quenchGate) + activeAge * quenchGate;

  return [Math.min(Math.max(logAge, 6.2), 10.12), logZ, quenchGate];
}
