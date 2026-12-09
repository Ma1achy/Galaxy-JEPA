import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_DUST } from '../../rosse-core/streams';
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
 * Subsystem 4: 3DGRT Anisotropic Curdled/Filamentary Molecular Dust Clouds (`ARCHETYPE_FRACTAL_DUST`).
 * Simultaneously provides wavelength-dependent 3D optical/UV extinction & differential reddening
 * (`IS_DUST_EXTINCTION`, `tau_v0 > 0`) AND energy-balanced Draine & Li (2007) PAH/FIR thermal
 * re-emission (`IS_DUST_EMISSION`) in JWST MIRI / WISE / Herschel bands.
 */
export function emitFractalDustSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nBudget: number,
  absorbedBolLum1e6Lsun: number,
): void {
  const p = ctx.params;
  if (nBudget <= 0 || p.dust <= 1e-3) return;
  const seed = p.seed >>> 0;
  const dustStr = Math.min(Math.max(p.dust, 0), 1.5);
  const hzDust = Math.max(p.thick * 0.3, 0.018);
  const densScale = Math.pow(Math.max(nBudget, 128) / 4000, -0.22);
  // Scale per-splat optical depth inversely with overlapping splat multiplicity so face-on & edge-on tau_V stay physical across tiers
  const tauScale = Math.pow(Math.max(nBudget, 128) / 4000, -0.56);

  interface DustRec {
    x: number;
    y: number;
    z: number;
    sx: number;
    sy: number;
    sz: number;
    qx: number;
    qy: number;
    qz: number;
    qw: number;
    tauV0: number;
    irWeight: number;
    qPah: number;
    logUmin: number;
    gammaPdr: number;
    detail: number;
    id: number;
  }

  const recs: DustRec[] = [];
  let irWSum = 0;

  for (let i = 0; i < nBudget; i++) {
    const id = i;
    const uRole = randF32(seed, STREAM_PHOTO_DUST, id, 0);
    const u1 = randF32(seed, STREAM_PHOTO_DUST, id, 1);
    const u2 = randF32(seed, STREAM_PHOTO_DUST, id, 2);
    const g1 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_DUST, id, 3),
      randF32(seed, STREAM_PHOTO_DUST, id, 4),
    );
    const g2 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_DUST, id, 5),
      randF32(seed, STREAM_PHOTO_DUST, id, 6),
    );
    const u3 = randF32(seed, STREAM_PHOTO_DUST, id, 7);

    let x = 0;
    let y = 0;
    let z = 0;
    let sx = 0.16;
    let sy = 0.055;
    let sz = hzDust;
    let q: [number, number, number, number] = [0, 0, 0, 1];
    let tauV0 = 0.45 * dustStr;
    let logUmin = 0.2;
    let gammaPdr = 0.08;
    let detail = 1.25;

    const hasBarShocks = p.bar > 0.32 && p.bulge < 0.8;
    const barFrac = hasBarShocks ? 0.19 * p.bar : 0.0;
    const mergerFrac = (p.mergerSep ?? 0) > 0.15 ? 0.26 : 0.0;
    const polarFrac = (p.polarRing ?? 0) > 0.15 ? 0.38 * (p.polarRing ?? 0) : 0.0;
    const ramFrac = (p.ramPressure ?? 0) > 0.15 ? 0.22 * (p.ramPressure ?? 0) : 0.0;

    if (polarFrac > 0 && uRole < polarFrac) {
      // Orthogonal polar-ring dark dust lane cutting across the early-type host!
      const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
      const phi = 2 * Math.PI * u1;
      const r = 1.48 + 0.85 * u2 + g1 * 0.04;
      const ly = r * Math.sin(phi);
      const lz = g2 * 0.024;
      x = r * Math.cos(phi);
      y = Math.cos(tilt) * ly - Math.sin(tilt) * lz;
      z = Math.sin(tilt) * ly + Math.cos(tilt) * lz;
      q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(tilt) * Math.cos(phi), Math.sin(tilt) * Math.cos(phi), 0, -Math.sin(tilt), Math.cos(tilt));
      sx = 0.16 * densScale;
      sy = 0.032 * densScale;
      sz = 0.022;
      tauV0 = (0.28 + 0.32 * u3) * dustStr * tauScale;
      logUmin = 0.25;
    } else if (mergerFrac > 0 && uRole < polarFrac + mergerFrac) {
      // Chaotic high-extinction dust bridge & overlap lanes in Antennae merger!
      const sep = p.mergerSep ?? 1.9;
      const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
      const cx = sep * Math.cos(mAng);
      const cy = sep * Math.sin(mAng);
      const cz = sep * 0.16 * Math.sin(mAng * 1.5);
      const t = 0.15 + 0.85 * u1;
      const lat = g1 * 0.22;
      x = t * cx - Math.sin(mAng) * lat;
      y = t * cy + Math.cos(mAng) * lat;
      z = t * cz + g2 * 0.065;
      const ang = mAng + (u2 - 0.5) * 0.85;
      q = quatFromTangentAndNormal(Math.cos(ang), Math.sin(ang), 0.18 * g2);
      sx = (0.12 + 0.11 * u3) * densScale;
      sy = (0.026 + 0.024 * u2) * densScale;
      sz = 0.034;
      tauV0 = (0.34 + 0.44 * u3) * dustStr * tauScale;
      logUmin = 0.85;
      gammaPdr = 0.28;
      detail = 1.35;
    } else if (ramFrac > 0 && uRole < polarFrac + mergerFrac + ramFrac) {
      // Stripped dusty molecular clouds in downwind Jellyfish tentacles!
      const cRam = Math.cos(ctx.ramAngleRad);
      const sRam = Math.sin(ctx.ramAngleRad);
      const tentId = i % 6;
      const latBase = ((tentId - 2.5) / 2.5) * 0.9;
      const dist = 0.5 + 3.1 * Math.pow(u1, 0.85);
      const lat = latBase * (1 + 0.12 * dist) + 0.1 * Math.sin(dist * 2.6 + tentId * 1.7) + g1 * 0.04;
      x = cRam * dist - sRam * lat;
      y = sRam * dist + cRam * lat;
      z = -0.14 * dist + g2 * 0.028;
      q = quatFromTangentAndNormal(cRam, sRam, -0.14);
      sx = 0.14 * densScale;
      sy = 0.028 * densScale;
      sz = 0.026;
      tauV0 = (0.24 + 0.30 * (1 - dist / 3.8)) * dustStr * tauScale;
      logUmin = 0.45;
    } else if (hasBarShocks && uRole < polarFrac + mergerFrac + ramFrac + barFrac) {
      // Straight Athanassoula (1992) bar-leading offset dust shock lanes + circumnuclear dust ring (NGC 1300)!
      const bLen = Math.max(p.barLen, 0.55);
      const cB = Math.cos(ctx.barAngleRad);
      const sB = Math.sin(ctx.barAngleRad);
      if (u1 < 0.28) {
        // Tight circumnuclear dust spiral/ring at R ~ 0.19 h_R
        const phi = 2 * Math.PI * u2;
        const rNuc = 0.19 + g1 * 0.018;
        x = rNuc * Math.cos(phi);
        y = rNuc * Math.sin(phi);
        z = g2 * hzDust * 0.55;
        q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
        sx = 0.068 * densScale;
        sy = 0.020 * densScale;
        sz = hzDust * 0.65;
        tauV0 = (0.36 + 0.34 * u3) * dustStr * tauScale;
        logUmin = 0.95;
        gammaPdr = 0.26;
      } else {
        // Two straight offset leading shock lanes along +/- bar arms curving inward near nucleus!
        const armSign = i % 2 === 0 ? 1 : -1;
        const sFrac = 0.16 + 0.78 * u2; // along bar from nuclear ring to bar tip
        const lx = armSign * sFrac * bLen;
        // Offset to leading side of rotating bar; curves smoothly toward nuclear ring at small sFrac
        const leadOff = 0.118 * bLen * (0.45 + 0.55 * Math.tanh(sFrac * 3.2));
        const ly = armSign * leadOff + g1 * 0.014 * bLen;
        x = cB * lx - sB * ly;
        y = sB * lx + cB * ly;
        z = g2 * hzDust * 0.55;
        q = quatFromTangentAndNormal(cB, sB, 0);
        sx = 0.125 * bLen * densScale;
        sy = 0.019 * bLen * densScale;
        sz = hzDust * 0.62;
        tauV0 = (0.36 + 0.38 * u3) * dustStr * tauScale;
        logUmin = 0.65;
        gammaPdr = 0.18;
      }
    } else if (ctx.armsEff > 0 && p.armStrength > 0.12 && uRole < 0.85) {
      // Concave Spiral-Shock Dust Backbones + Hundreds of Sheared Inter-Arm Spurs/Feathers (M51 / NGC 628)!
      const isSpur = uRole > 0.50 && ctx.spurs.length > 0;
      if (isSpur) {
        const sp = ctx.spurs[i % ctx.spurs.length]!;
        const rSp = sp.r0 + u1 * sp.length;
        const phi0 = spiralArmAngleAtR(ctx, sp.armIdx, sp.r0, -0.095 + sp.phaseOffset);
        const phi =
          phi0 +
          Math.log(Math.max(rSp, 0.12) / Math.max(sp.r0, 0.12)) /
            Math.max(ctx.tanPitch * sp.pitchMult, 0.12) +
          g1 * 0.020;
        x = rSp * Math.cos(phi);
        y = rSp * Math.sin(phi);
        z = evalDiscWarpZ(ctx, rSp, phi) + g2 * hzDust * 0.65;
        const pitchSpur = Math.atan(ctx.tanPitch * sp.pitchMult);
        const tang = phi + Math.PI * 0.5 - pitchSpur;
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        sx = (0.10 + 0.065 * u2) * densScale;
        sy = (0.014 + 0.011 * u3) * densScale;
        sz = hzDust * 0.68;
        tauV0 = (0.22 + 0.30 * (1 - u1 * 0.45) * u3) * dustStr * tauScale * Math.exp(-0.20 * rSp);
        logUmin = 0.35 - 0.15 * rSp;
        detail = 1.32;
      } else {
        const rMin = p.bar > 0.35 ? p.barLen * 0.8 : 0.2;
        const r = rMin + (3.35 - Math.min(rMin, 2.5)) * Math.pow(u1, 0.82);
        const armK = i % ctx.armsEff;
        // Upstream concave dust shock (-0.115 rad ahead of stellar ridge so blue stars & pink H II shine unobstructed!)
        const phiArm = spiralArmAngleAtR(ctx, armK, r, -0.115);
        const scatter = (0.018 + 0.048 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1);
        const phi = phiArm + g1 * scatter;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * hzDust * 0.6;
        const pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
        const tang = phi + Math.PI * 0.5 - pitchLoc;
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        sx = (0.125 + 0.08 * u2) * densScale;
        sy = (0.016 + 0.014 * u3) * densScale;
        sz = hzDust * 0.66;
        tauV0 = (0.26 + 0.36 * u3) * dustStr * tauScale * Math.exp(-0.21 * r);
        logUmin = 0.55 - 0.18 * r;
        gammaPdr = 0.16;
        detail = 1.3;
      }
    } else {
      // Corrugated Midplane Molecular Sheet + Vertical Extraplanar Blow-Out Chimneys (NGC 891 / Cen A)!
      const r = Math.min(-(Math.log(Math.max(u1, 1e-5)) + Math.log(Math.max(u2, 1e-5))) * 0.62, 4.2);
      const phi = 2 * Math.PI * u3;
      const isChimney = i % 7 === 0 && r < 2.9;
      // Slight m=2/m=3 vertical corrugation along midplane + optional Cen-A elliptical warp
      const corrZ = 0.016 * Math.sin(3 * phi + r * 2.4);
      x = r * Math.cos(phi);
      y = r * Math.sin(phi);
      const baseZ = evalDiscWarpZ(ctx, r, phi) + corrZ;

      if (isChimney) {
        // Vertical supernova blow-out dust pillar/chimney (NGC 891 extraplanar filaments!)
        const signZ = g2 >= 0 ? 1 : -1;
        const hPillar = (0.055 + 0.21 * Math.abs(g2) * 0.6) * (1 + 0.3 * p.knots);
        z = baseZ + signZ * hPillar;
        q = quatFromTangentAndNormal(0.18 * g1, 0.18 * g2, signZ, 1, 0, 0);
        sx = (0.085 + 0.075 * u2) * densScale;
        sy = 0.024 * densScale;
        sz = 0.024 * densScale;
        tauV0 = (0.20 + 0.24 * u1) * dustStr * tauScale * Math.exp(-0.26 * r);
      } else {
        z = baseZ + g2 * hzDust * 0.72;
        const tang = phi + Math.PI * 0.5;
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        sx = (0.17 + 0.09 * r * 0.3) * densScale;
        sy = (0.085 + 0.055 * r * 0.3) * densScale;
        sz = hzDust * 0.78;
        // Optically thin face-on (tau_V ~ 0.18), optically thick edge-on at 16x grazing chord (tau_V ~ 4.5)!
        tauV0 = (0.075 + 0.095 * u1) * dustStr * tauScale * Math.exp(-0.26 * r);
      }
      logUmin = 0.15 - 0.18 * r;
      gammaPdr = 0.06;
      detail = 1.24;
    }

    const rSph = Math.hypot(x, y, z);
    const qPah = Math.min(Math.max(0.036 - 0.005 * rSph + (u3 - 0.5) * 0.012, 0.006), 0.045);
    const irWeight = tauV0 * sx * sy * Math.exp(-0.32 * rSph) * (1.0 + 0.6 * Math.max(logUmin, 0));
    irWSum += irWeight;

    recs.push({
      x,
      y,
      z,
      sx,
      sy,
      sz,
      qx: q[0],
      qy: q[1],
      qz: q[2],
      qw: q[3],
      tauV0,
      irWeight,
      qPah,
      logUmin: Math.min(Math.max(logUmin, -0.85), 1.35),
      gammaPdr,
      detail,
      id,
    });
  }

  for (const r of recs) {
    const irLum = irWSum > 1e-12 ? (absorbedBolLum1e6Lsun * r.irWeight) / irWSum : 0;
    writer.emit({
      x: r.x,
      y: r.y,
      z: r.z,
      sx: r.sx,
      sy: r.sy,
      sz: r.sz,
      qx: r.qx,
      qy: r.qy,
      qz: r.qz,
      qw: r.qw,
      lum1e6Lsun: irLum,
      u0: r.qPah,
      u1: r.logUmin,
      tauV0: r.tauV0,
      microDetail: r.detail,
      dustOrNeb: r.gammaPdr,
      clsId: 3,
      component: SplatComponent.DUST_EMISSION,
      archetype: SplatArchetype.FRACTAL_DUST,
      isDustEmission: true,
      isDustExtinction: true,
      seedId: 120000 + r.id,
    });
  }
}
