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
  pitchMult: number;
  phaseOffset: number;
}

export interface GalaxyStructureContext {
  params: ProceduralGalaxyParams;
  armsEff: number;
  tanPitch: number;
  barAngleRad: number;
  warpAngleRad: number;
  ramAngleRad: number;
  arms: ArmVariation[];
  spurs: SpurVariation[];
}

export function tierBudgets(tier: QualityTierId | undefined): {
  nStellarMacro: number;
  nDustMacro: number;
  baseResolvedStars: number;
  octreeDynamicCap: number;
} {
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
        baseResolvedStars: 24000,
        octreeDynamicCap: 46000,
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
  const armsEff = params.unrestricted ? Math.max(0, Math.round(params.arms)) : Math.min(Math.max(0, Math.round(params.arms)), 8);
  const pitchRad = (Math.min(Math.max(params.pitchDeg, 5), 55) * Math.PI) / 180;
  const tanPitch = Math.tan(pitchRad);
  const vary = params.scaffoldOnly ? 0.0 : 0.45 + 0.45 * params.flocc;

  const arms: ArmVariation[] = [];
  const nA = Math.max(1, armsEff);
  let basePitchMult = 1.0;
  for (let k = 0; k < nA; k++) {
    const idx = 100 + k;
    const g0 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 0),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 1),
    );
    if (k === 0) basePitchMult = 1 + 0.1 * vary * g0;
    const pm = k === 0 ? basePitchMult : basePitchMult * (1 + 0.12 * vary * g0);
    const amp = 1.0 - 0.28 * vary * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2);
    const gPh = boxMullerF32(
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 3),
      randF32(seed, STREAM_PHOTO_VARIATION, idx, 4),
    );
    const phase = 0.14 * vary * gPh;
    const rMax = 2.9 + 1.35 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 5);
    const wiggleAmp = 0.16 * vary * randF32(seed, STREAM_PHOTO_VARIATION, idx, 6);
    const wiggleFreq = 1.6 + 2.2 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 7);
    const wigglePhase = 2 * Math.PI * randF32(seed, STREAM_PHOTO_VARIATION, idx, 8);
    arms.push({ pitchMult: pm, amp, phase, rMax, wiggleAmp, wiggleFreq, wigglePhase });
  }

  // Generate abundant sheared inter-arm feathers/spurs (32..64 spurs across the disc!)
  const spurs: SpurVariation[] = [];
  const nSpurs = armsEff > 0 && !params.scaffoldOnly ? Math.min(64, Math.max(24, armsEff * 18)) : 0;
  for (let s = 0; s < nSpurs; s++) {
    const idx = 300 + s;
    spurs.push({
      armIdx: s % Math.max(1, armsEff),
      r0: 0.48 + 2.55 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 0),
      length: 0.28 + 0.65 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 1),
      pitchMult: 2.05 + 1.35 * randF32(seed, STREAM_PHOTO_VARIATION, idx, 2),
      phaseOffset: (randF32(seed, STREAM_PHOTO_VARIATION, idx, 3) - 0.35) * 0.42,
    });
  }

  return {
    params,
    armsEff,
    tanPitch,
    barAngleRad: (params.barAngleDeg * Math.PI) / 180,
    warpAngleRad: ((params.warpAngleDeg ?? 25) * Math.PI) / 180,
    ramAngleRad: ((params.ramAngleDeg ?? 135) * Math.PI) / 180,
    arms,
    spurs,
  };
}

/** 3D integral-sign outer disc S-warp z_warp(R, phi) in h_R (van der Kruit & Searle / NGC 4013). */
export function evalDiscWarpZ(ctx: GalaxyStructureContext, r: number, phi: number): number {
  const wStr = ctx.params.warpStrength ?? 0;
  if (wStr <= 1e-4 || r <= 1.25) return 0;
  const dr = r - 1.25;
  const amp = wStr * (dr * dr) / (1.0 + 0.45 * dr * dr);
  return amp * Math.sin(phi - ctx.warpAngleRad);
}

/** Azimuthal angle phi_arm(R) of spiral arm k at cylindrical radius R (including bar join). */
export function spiralArmAngleAtR(
  ctx: GalaxyStructureContext,
  armK: number,
  r: number,
  phaseShiftRad = 0,
): number {
  const av = ctx.arms[armK % ctx.arms.length]!;
  const rAnchor = ctx.params.bar > 0.25 ? Math.max(ctx.params.barLen * 0.86, 0.35) : 0.35;
  const basePhi =
    ctx.barAngleRad +
    (2 * Math.PI * armK) / Math.max(1, ctx.armsEff) +
    av.phase +
    phaseShiftRad;
  const logPart = Math.log(Math.max(r, 0.08) / rAnchor) / Math.max(ctx.tanPitch * av.pitchMult, 0.08);
  const wig = av.wiggleAmp * Math.sin(av.wiggleFreq * Math.log(Math.max(r, 0.12)) + av.wigglePhase);
  return basePhi + logPart + wig;
}

/**
 * Evaluate spiral arm ridge response in [0, 1] and signed phase delta to nearest arm at (R, phi).
 * `phaseOffsetRad < 0` shifts upstream into the concave dark dust shock lane; `> 0` shifts downstream into H II!
 */
export function evalSpiralResponse(
  ctx: GalaxyStructureContext,
  r: number,
  phi: number,
  phaseOffsetRad = 0,
): { ridge: number; spurRidge: number; nearestArm: number; tangentAngle: number } {
  if (ctx.armsEff <= 0 || ctx.params.armStrength <= 1e-3) {
    return { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + Math.PI * 0.5 };
  }
  const rInnerCut = ctx.params.bar > 0.3 ? ctx.params.barLen * 0.78 : 0.22;
  const innerGate = Math.min(Math.max((r - rInnerCut) / 0.28, 0), 1);
  if (innerGate <= 1e-3) {
    return { ridge: 0, spurRidge: 0, nearestArm: 0, tangentAngle: phi + Math.PI * 0.5 };
  }

  const m = ctx.armsEff;
  const sigPhi = Math.max((0.16 + 0.42 * ctx.params.armWidth) / Math.max(m * 0.5, 1), 0.045);

  let bestRidge = 0;
  let bestArm = 0;
  for (let k = 0; k < m; k++) {
    const av = ctx.arms[k]!;
    const phiArm = spiralArmAngleAtR(ctx, k, r, phaseOffsetRad);
    let dPhi = ((phi - phiArm) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    // Asymmetric shock profile: steeper on concave upstream side
    if (dPhi < 0) dPhi *= 1.28;
    const outerGate = Math.exp(-Math.max(r - av.rMax, 0) * 1.4);
    const resp = av.amp * outerGate * Math.exp(-0.5 * (dPhi / sigPhi) ** 2);
    if (resp > bestRidge) {
      bestRidge = resp;
      bestArm = k;
    }
  }

  let spurBest = 0;
  for (let s = 0; s < ctx.spurs.length; s++) {
    const sp = ctx.spurs[s]!;
    const dr = r - sp.r0;
    if (dr < -0.05 || dr > sp.length) continue;
    const u = dr / sp.length;
    const phiBase = spiralArmAngleAtR(ctx, sp.armIdx, sp.r0, phaseOffsetRad + sp.phaseOffset);
    const phiSpur =
      phiBase + Math.log(Math.max(r, 0.1) / Math.max(sp.r0, 0.1)) / Math.max(ctx.tanPitch * sp.pitchMult, 0.12);
    const dPhi = ((phi - phiSpur) % (2 * Math.PI) + 3 * Math.PI) % (2 * Math.PI) - Math.PI;
    const env = Math.sin(Math.min(Math.max(u, 0), 1) * Math.PI);
    const resp = env * Math.exp(-0.5 * (dPhi / (sigPhi * 0.55)) ** 2);
    if (resp > spurBest) spurBest = resp;
  }

  const pitchLocal = Math.atan(ctx.tanPitch * (ctx.arms[bestArm]?.pitchMult ?? 1));
  const tangentAngle = phi + Math.PI * 0.5 - pitchLocal;
  return {
    ridge: bestRidge * innerGate,
    spurRidge: spurBest * innerGate,
    nearestArm: bestArm,
    tangentAngle,
  };
}

/**
 * TNG50 radial/vertical stellar population gradients + inside-out kinetic-AGN quenching!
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
  // Smooth inside-out quenching gate (0 inside quenched cavity, 1 in star-forming outer ring/disc)
  const quenchGate = qRad > 0.02 ? 1.0 / (1.0 + Math.exp(-(r - qRad) / 0.18)) : 1.0;

  // Negative radial metallicity gradient (-0.11 dex / h_R) & vertical thick-disc metal-poor drop
  const zBase = p.bulge > 0.7 ? 0.12 : 0.08;
  const logZ = Math.min(
    Math.max(zBase - 0.11 * r - 0.65 * Math.min(zAbs / Math.max(p.thick, 0.06), 1.2) + (jitterU - 0.5) * 0.16, -1.45),
    0.24,
  );

  // Inside-out disc age gradient + vertical thick-disc old stars + young sapphire-blue spiral arm stars
  const thickFrac = Math.min(zAbs / Math.max(p.thick * 1.15, 0.05), 1.0);
  let logAge = 9.52 - 0.28 * Math.min(r, 3.2) + 0.42 * thickFrac + (jitterU - 0.5) * 0.28;
  if (quenchGate < 0.5) {
    // Quenched cavity ages rapidly toward red-and-dead 6-10 Gyr population
    logAge = Math.max(logAge, 9.82 + 0.25 * (1 - quenchGate));
  } else if (armBoost > 0.14) {
    const sfBoost = Math.pow(Math.min((armBoost - 0.14) / 0.86, 1.0), 0.65);
    logAge -= sfBoost * quenchGate * (2.15 + 0.42 * (1.0 - jitterU));
  }
  return [Math.min(Math.max(logAge, 6.2), 10.12), logZ, quenchGate];
}
