import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_KNOTS } from '../../rosse-core/streams';
import { SplatArchetype, SplatComponent } from '../types';
import {
  boxMullerF32,
  evalDiscWarpZ,
  quatFromTangentAndNormal,
  spiralArmAngleAtR,
  type GalaxyStructureContext,
} from './galaxy-field';
import type { SplatBufferWriter } from './writer';

/**
 * Subsystem 2: 3DGRT Frothy Wind-Blown Stromgren H II Nebulae (`ARCHETYPE_HII_NEBULA`).
 * Driven by first-principles FSPS v3.2 + Cloudy emission lines (F657N H-alpha + [O III] + H-beta),
 * producing luminous ruby-pink/magenta hollow ionized shells, pillars, and outer PDR dust rims.
 */
export function emitHiiNebulaeSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nBudget: number,
  totalNebLum1e6LsunR: number,
): void {
  if (nBudget <= 0 || totalNebLum1e6LsunR <= 0) return;
  const p = ctx.params;
  const seed = p.seed >>> 0;
  const qRad = p.quenchRadius ?? 0;
  const ram = p.ramPressure ?? 0;
  const coll = p.collisionalRing ?? 0;
  const polar = p.polarRing ?? 0;
  const sep = p.mergerSep ?? 0;
  const vdi = p.clumpVdi ?? 0;

  // Group into multi-scale H II complexes (~2-3 sub-shells per giant complex for lacy rosette texture)
  const rawRecords: {
    x: number;
    y: number;
    z: number;
    size: number;
    weight: number;
    age: number;
    logZ: number;
    pdrTau: number;
    tang: number;
    id: number;
  }[] = [];

  let drawIdx = 0;
  let wSum = 0;

  for (let i = 0; i < nBudget; i++) {
    const id = drawIdx++;
    const uMode = randF32(seed, STREAM_PHOTO_KNOTS, id, 0);
    const u1 = randF32(seed, STREAM_PHOTO_KNOTS, id, 1);
    const u2 = randF32(seed, STREAM_PHOTO_KNOTS, id, 2);
    const g1 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_KNOTS, id, 3),
      randF32(seed, STREAM_PHOTO_KNOTS, id, 4),
    );
    const g2 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_KNOTS, id, 5),
      randF32(seed, STREAM_PHOTO_KNOTS, id, 6),
    );

    let x = 0;
    let y = 0;
    let z = 0;
    let size = 0.045;
    let weight = 1.0;
    let tang = 0;
    let logZ = 0.02;

    if (coll > 0.2 && uMode < 0.72 * coll) {
      // Cartwheel expanding outer starburst shock rim: discrete jewel-like H II complexes!
      const nRimComplexes = 42;
      const cIdx = i % nRimComplexes;
      const basePhi = (2 * Math.PI * cIdx) / nRimComplexes + 0.08 * Math.sin(cIdx * 3.7);
      const phi = basePhi + g2 * 0.018;
      const r = 2.38 + g1 * 0.032;
      x = r * Math.cos(phi);
      y = r * Math.sin(phi);
      z = g2 * 0.018;
      size = 0.016 + 0.028 * Math.pow(u2, 2.4);
      weight = 1.4 + 2.4 * Math.pow(u2, 2.0);
      tang = phi + Math.PI * 0.5;
      logZ = -0.25;
    } else if (ram > 0.15 && uMode < 0.48 * ram) {
      // Ram-pressure stripped Jellyfish downwind star-forming tentacles + bow shock!
      const cRam = Math.cos(ctx.ramAngleRad);
      const sRam = Math.sin(ctx.ramAngleRad);
      if (u1 < 0.28) {
        // Compressed upwind bow-shock starburst arc
        const phi = ctx.ramAngleRad + Math.PI + (u2 - 0.5) * 1.65;
        const r = 1.08 + g1 * 0.06;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g2 * 0.025;
        size = 0.048 + 0.045 * u2;
        weight = 1.9;
        tang = phi + Math.PI * 0.5;
      } else {
        // 6 distinct narrow gas tentacles streaming 1.2..4.4 h_R downwind!
        const tentId = i % 6;
        const latBase = ((tentId - 2.5) / 2.5) * 0.92;
        const dist = 0.8 + 3.5 * Math.pow(u2, 0.88);
        const wiggle = 0.11 * Math.sin(dist * 2.6 + tentId * 1.7);
        const lat = latBase * (1 + 0.14 * dist) + wiggle + g1 * 0.045;
        x = cRam * dist - sRam * lat;
        y = sRam * dist + cRam * lat;
        z = -0.14 * dist + g2 * 0.038;
        size = 0.032 + 0.045 * (1 - 0.4 * (dist / 4.3));
        weight = 1.35 * Math.exp(-0.22 * dist);
        tang = ctx.ramAngleRad;
      }
    } else if (sep > 0.15 && uMode < 0.42) {
      // Interacting Antennae merger shock-compressed overlap starburst + companion arms!
      const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
      const cx = sep * Math.cos(mAng);
      const cy = sep * Math.sin(mAng);
      const cz = sep * 0.16 * Math.sin(mAng * 1.5);
      if (u1 < 0.62) {
        // Intense shock-compressed overlap bridge between primary and companion (like NGC 4038/4039!)
        const t = 0.28 + 0.44 * u2;
        const perpX = -Math.sin(mAng);
        const perpY = Math.cos(mAng);
        x = t * cx + perpX * g1 * 0.24;
        y = t * cy + perpY * g1 * 0.24;
        z = t * cz + g2 * 0.09;
        size = 0.048 + 0.075 * Math.pow(randF32(seed, STREAM_PHOTO_KNOTS, id, 7), 2.0);
        weight = 2.4;
        tang = mAng;
      } else {
        // Companion spiral arm H II complexes
        const compScale = Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
        const r = (0.25 + 1.45 * u2) * compScale;
        const armK = i % 2;
        const phi = armK * Math.PI + 2.6 * Math.log(r / Math.max(0.2 * compScale, 0.05) + 0.4) + g1 * 0.14;
        const tiltC = 0.58;
        const ly = r * Math.sin(phi);
        const lz = g2 * 0.025;
        x = cx + r * Math.cos(phi);
        y = cy + Math.cos(tiltC) * ly - Math.sin(tiltC) * lz;
        z = cz + Math.sin(tiltC) * ly + Math.cos(tiltC) * lz;
        size = 0.036 * compScale + 0.035 * Math.pow(u1, 2);
        weight = 1.3;
        tang = phi + Math.PI * 0.5;
      }
    } else if (polar > 0.15 && uMode < 0.45 * polar) {
      // Polar-ring young H II complexes
      const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
      const phi = 2 * Math.PI * u1;
      const r = 1.55 + 0.75 * u2 + g1 * 0.05;
      const ly = r * Math.sin(phi);
      const lz = g2 * 0.03;
      x = r * Math.cos(phi);
      y = Math.cos(tilt) * ly - Math.sin(tilt) * lz;
      z = Math.sin(tilt) * ly + Math.cos(tilt) * lz;
      size = 0.04 + 0.035 * u2;
      weight = 1.15;
      tang = phi + Math.PI * 0.5;
      logZ = -0.35;
    } else if (p.bar > 0.42 && uMode < 0.16) {
      // Circumnuclear starburst ring (R ~ 0.22 h_R) + bar-tip ansae H II hotspots (NGC 1300 / NGC 1097!)
      if (u1 < 0.55 && qRad < 0.25) {
        const phi = 2 * Math.PI * u2;
        const r = 0.21 + g1 * 0.025;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g2 * 0.018;
        size = 0.032 + 0.024 * u1;
        weight = 1.55;
        tang = phi + Math.PI * 0.5;
      } else {
        const tipSign = i % 2 === 0 ? 1 : -1;
        const bLen = Math.max(p.barLen, 0.55);
        const lx = tipSign * bLen * (0.88 + 0.12 * u2) + g1 * 0.07;
        const ly = -tipSign * 0.12 * bLen + g2 * 0.07;
        x = Math.cos(ctx.barAngleRad) * lx - Math.sin(ctx.barAngleRad) * ly;
        y = Math.sin(ctx.barAngleRad) * lx + Math.cos(ctx.barAngleRad) * ly;
        z = g1 * 0.022;
        size = 0.046 + 0.035 * u2;
        weight = 1.65;
        tang = ctx.barAngleRad + Math.PI * 0.5;
      }
    } else if (ctx.armsEff > 0 && p.armStrength > 0.12) {
      // Spiral arm & spur downstream Stromgren H II complexes (M51 / NGC 628 beads & rosettes!)
      const rMin = Math.max(qRad * 0.92, p.bar > 0.35 ? p.barLen * 0.82 : 0.26);
      const r = rMin + (3.15 - Math.min(rMin, 2.4)) * Math.pow(u1, 0.78);
      let phi = 0;
      if (u2 < 0.22 && ctx.spurs.length > 0) {
        // Inter-arm feather H II complexes
        const sp = ctx.spurs[i % ctx.spurs.length]!;
        const rSp = sp.r0 + u1 * sp.length;
        const phi0 = spiralArmAngleAtR(ctx, sp.armIdx, sp.r0, 0.07 + sp.phaseOffset);
        phi =
          phi0 +
          Math.log(Math.max(rSp, 0.12) / Math.max(sp.r0, 0.12)) /
            Math.max(ctx.tanPitch * sp.pitchMult, 0.12) +
          g1 * 0.05;
        x = rSp * Math.cos(phi);
        y = rSp * Math.sin(phi);
        z = evalDiscWarpZ(ctx, rSp, phi) + g2 * 0.022;
        tang = phi + Math.PI * 0.35;
      } else {
        const armK = i % ctx.armsEff;
        // Shift +0.045 rad onto the bright downstream stellar arm ridge clear of the -0.115 rad dust shock!
        const phiArm = spiralArmAngleAtR(ctx, armK, r, 0.045);
        const scatterPhi = (0.038 + 0.095 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1);
        phi = phiArm + g1 * scatterPhi;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.024;
        const pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
        tang = phi + Math.PI * 0.5 - pitchLoc;
      }
      const rCur = Math.hypot(x, y);
      const quenchGate = qRad > 0.02 ? 1.0 / (1.0 + Math.exp(-(rCur - qRad) / 0.15)) : 1.0;
      const uPareto = randF32(seed, STREAM_PHOTO_KNOTS, id, 7);
      // Pareto-like H II luminosity function dN/dL ~ L^-2: compact jewel-like beads + 30-Doradus rosettes!
      const massDraw = 0.28 + 3.4 * Math.pow(uPareto, 3.3) * (1.0 + 1.3 * vdi);
      size = (0.011 + 0.026 * Math.pow(uPareto, 2.2)) * (1.0 + 0.55 * vdi);
      weight = massDraw * quenchGate * Math.exp(-0.28 * rCur);
      logZ = Math.min(Math.max(0.1 - 0.11 * rCur, -1.35), 0.22);
    } else {
      // Unarmed / dwarf irregular / VDI clumpy disc distributed compact H II regions
      const rMin = Math.max(qRad, 0.12);
      const r = rMin + 2.15 * Math.sqrt(u1);
      const phi = 2 * Math.PI * u2;
      if ((p.lopsidedM1 ?? 0) > 0.05) {
        x = r * Math.cos(phi) + 0.32 * (p.lopsidedM1 ?? 0);
        y = r * Math.sin(phi);
      } else {
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
      }
      z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.024;
      const uPareto = randF32(seed, STREAM_PHOTO_KNOTS, id, 7);
      size = (0.012 + 0.030 * Math.pow(uPareto, 2.1)) * (1.0 + 0.75 * vdi);
      weight = (0.35 + 2.8 * Math.pow(uPareto, 2.8)) * (1.0 + 1.4 * vdi);
      tang = phi + Math.PI * 0.5;
      logZ = (p.bulge < 0.08 && p.arms === 0) ? -0.95 : -0.15;
    }

    weight = Math.max(weight, 1e-4);
    const age = 6.16 + 0.34 * randF32(seed, STREAM_PHOTO_KNOTS, id, 8);
    const pdrTau = p.dust > 0.05 ? 0.045 * p.dust : 0.0;
    rawRecords.push({ x, y, z, size, weight, age, logZ, pdrTau, tang, id });
    wSum += weight;
  }

  if (wSum <= 1e-9) return;
  for (const r of rawRecords) {
    const lum = (totalNebLum1e6LsunR * r.weight) / wSum;
    const q = quatFromTangentAndNormal(Math.cos(r.tang), Math.sin(r.tang), 0);
    writer.emit({
      x: r.x,
      y: r.y,
      z: r.z,
      sx: r.size * 1.22,
      sy: r.size * 0.92,
      sz: r.size * 0.76,
      qx: q[0],
      qy: q[1],
      qz: q[2],
      qw: q[3],
      lum1e6Lsun: lum,
      u0: r.age,
      u1: r.logZ,
      tauV0: r.pdrTau,
      microDetail: 1.15,
      dustOrNeb: 0.96,
      clsId: 2,
      component: SplatComponent.CLUMP,
      archetype: SplatArchetype.HII_NEBULA,
      isDustExtinction: r.pdrTau > 0.01,
      seedId: 50000 + r.id,
    });
  }
}
