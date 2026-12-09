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
 * Subsystem 3: King/Plummer Young OB Associations, High-z VDI Super-Star Clusters,
 * Halo / cD Globular Cluster Swarms (`ARCHETYPE_STAR_CLUSTER`), and Optional AGN
 * Nuclear Source + Bipolar Ionization Outflow Cones (`ARCHETYPE_AGN_OUTFLOW`).
 */
export function emitStarClustersSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nBudget: number,
  totalClusterLum1e6LsunR: number,
): void {
  if (nBudget <= 0 || totalClusterLum1e6LsunR <= 0) return;
  const p = ctx.params;
  const seed = p.seed >>> 0;

  // Optional AGN nuclear point source + bipolar ionization bicone (TNG50 Seyfert / Quasar / Quenched S0)
  const agnStr = p.agnStrength ?? 0;
  let remLum = totalClusterLum1e6LsunR;
  let remCount = nBudget;

  if (agnStr > 0.02 && remCount >= 16) {
    const nAgn = Math.min(Math.max(20, Math.round(nBudget * 0.06)), Math.floor(remCount * 0.35));
    const agnLum = totalClusterLum1e6LsunR * Math.min(0.32 * agnStr, 0.38);
    remLum -= agnLum;
    remCount -= nAgn;

    // Brilliant ultra-compact blue-white AGN continuum nucleus
    writer.emit({
      x: 0,
      y: 0,
      z: 0,
      sx: 0.012,
      sy: 0.012,
      sz: 0.012,
      qx: 0,
      qy: 0,
      qz: 0,
      qw: 1,
      lum1e6Lsun: agnLum * 0.58,
      u0: 6.3,
      u1: 0.15,
      tauV0: 0,
      microDetail: 0,
      dustOrNeb: 0.35,
      clsId: 2,
      component: SplatComponent.BULGE,
      archetype: SplatArchetype.POINT_STAR,
      seedId: 99000,
    });

    // Bipolar [O III]/H-alpha ionization outflow cones along +/-Z axis
    const halfConeRad = (Math.min(Math.max(p.agnConeDeg ?? 32, 12), 68) * Math.PI) / 180;
    const nCone = nAgn - 1;
    const coneEach = (agnLum * 0.42) / Math.max(nCone, 1);
    for (let k = 0; k < nCone; k++) {
      const id = 20000 + k;
      const signZ = k % 2 === 0 ? 1 : -1;
      const h = 0.08 + 1.35 * Math.pow(randF32(seed, STREAM_PHOTO_KNOTS, id, 0), 0.85);
      const rCone = h * Math.tan(halfConeRad) * Math.sqrt(randF32(seed, STREAM_PHOTO_KNOTS, id, 1));
      const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 2);
      const cx = rCone * Math.cos(phi);
      const cy = rCone * Math.sin(phi);
      const cz = signZ * h;
      const q = quatFromTangentAndNormal(cx, cy, cz, 1, 0, 0);

      writer.emit({
        x: cx,
        y: cy,
        z: cz,
        sx: 0.14 + 0.08 * h,
        sy: 0.055 + 0.04 * h,
        sz: 0.055 + 0.04 * h,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: coneEach * Math.exp(-0.55 * h),
        u0: 6.38,
        u1: 0.1,
        tauV0: 0,
        microDetail: 1.15,
        dustOrNeb: 0.88,
        clsId: 2,
        component: SplatComponent.HALO,
        archetype: SplatArchetype.AGN_OUTFLOW,
        seedId: 99100 + k,
      });
    }
  }

  if (remCount <= 0 || remLum <= 0) return;

  const gcStr = Math.max(p.gcSwarm ?? 0, p.bulge > 0.65 ? 0.55 : 0.12);
  const hasYoungSf = p.knots > 0.04 || (p.collisionalRing ?? 0) > 0.1 || (p.ramPressure ?? 0) > 0.1 || (p.mergerSep ?? 0) > 0.1;
  const fGc = hasYoungSf ? Math.min(0.12 + 0.45 * gcStr, 0.75) : 1.0;
  const nGc = Math.round(remCount * fGc);
  const nOb = Math.max(0, remCount - nGc);

  // 1. Ancient Metal-Poor 3D Halo Globular Cluster Swarm (M87 / cD BCG & Milky Way GCs!)
  if (nGc > 0) {
    const gcLumTot = remLum * (hasYoungSf ? Math.min(0.18 + 0.35 * gcStr, 0.55) : 1.0);
    const gcEach = gcLumTot / nGc;
    for (let i = 0; i < nGc; i++) {
      const id = 30000 + i;
      const uR = randF32(seed, STREAM_PHOTO_KNOTS, id, 0);
      const uCos = 2 * randF32(seed, STREAM_PHOTO_KNOTS, id, 1) - 1;
      const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 2);
      const uMass = randF32(seed, STREAM_PHOTO_KNOTS, id, 3);
      const r3 = (0.35 + 3.6 * Math.pow(uR, 0.82)) * (1 + 0.35 * (p.gcSwarm ?? 0));
      const sinTh = Math.sqrt(Math.max(1 - uCos * uCos, 0));
      // Bimodal red (metal-rich bulge) and blue-gold (metal-poor halo) GC subpopulations!
      const isRedGc = uMass > 0.62 && r3 < 1.8;
      const sz = 0.011 + 0.014 * Math.pow(uMass, 2);

      writer.emit({
        x: r3 * sinTh * Math.cos(phi),
        y: r3 * sinTh * Math.sin(phi) * 0.9,
        z: r3 * uCos * 0.78,
        sx: sz,
        sy: sz,
        sz,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: gcEach * (0.55 + 1.15 * uMass),
        u0: 10.05,
        u1: isRedGc ? -0.35 : -1.32,
        tauV0: 0,
        microDetail: 0.75,
        dustOrNeb: 0,
        clsId: 0,
        component: SplatComponent.HALO,
        archetype: SplatArchetype.STAR_CLUSTER,
        seedId: 70000 + i,
      });
    }
    remLum = Math.max(remLum - gcLumTot, 0);
  }

  // 2. Young Sapphire-Blue OB Associations & Super-Star Clusters
  if (nOb > 0 && remLum > 0) {
    const qRad = p.quenchRadius ?? 0;
    const vdi = p.clumpVdi ?? 0;
    const coll = p.collisionalRing ?? 0;
    const ram = p.ramPressure ?? 0;
    const sep = p.mergerSep ?? 0;

    const recs: { x: number; y: number; z: number; sz: number; w: number; age: number; logZ: number; id: number }[] = [];
    let wSum = 0;

    for (let i = 0; i < nOb; i++) {
      const id = 40000 + i;
      const u0 = randF32(seed, STREAM_PHOTO_KNOTS, id, 0);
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
      let sz = 0.018;
      let w = 1.0;
      let age = 6.65 + 0.95 * u0;
      let logZ = 0.0;

      if (coll > 0.2 && u0 < 0.65 * coll) {
        const phi = 2 * Math.PI * u1;
        const r = 2.36 + g1 * 0.07;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g2 * 0.022;
        sz = 0.018 + 0.024 * u2;
        w = 1.75;
        age = 6.55 + 0.6 * u2;
      } else if (ram > 0.15 && u0 < 0.45 * ram) {
        const cRam = Math.cos(ctx.ramAngleRad);
        const sRam = Math.sin(ctx.ramAngleRad);
        const tentId = i % 6;
        const latBase = ((tentId - 2.5) / 2.5) * 0.92;
        const dist = 0.6 + 3.7 * Math.pow(u1, 0.9);
        const lat = latBase * (1 + 0.14 * dist) + 0.11 * Math.sin(dist * 2.6 + tentId * 1.7) + g1 * 0.05;
        x = cRam * dist - sRam * lat;
        y = sRam * dist + cRam * lat;
        z = -0.14 * dist + g2 * 0.035;
        sz = 0.016 + 0.018 * u2;
        w = 1.25;
        age = 6.6 + 0.75 * (dist / 4.3);
      } else if (sep > 0.15 && u0 < 0.44) {
        const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
        const cx = sep * Math.cos(mAng);
        const cy = sep * Math.sin(mAng);
        const cz = sep * 0.16 * Math.sin(mAng * 1.5);
        const t = u1 < 0.6 ? 0.25 + 0.5 * u2 : 0.85 + 0.3 * u2;
        x = t * cx + g1 * 0.26;
        y = t * cy + g2 * 0.26;
        z = t * cz + g1 * 0.08;
        sz = 0.02 + 0.028 * Math.pow(u2, 2);
        w = 1.95;
        age = 6.55 + 0.65 * u1;
      } else if (ctx.armsEff > 0 && p.armStrength > 0.12) {
        const rMin = Math.max(qRad * 0.9, p.bar > 0.35 ? p.barLen * 0.8 : 0.25);
        const r = rMin + (3.25 - Math.min(rMin, 2.5)) * Math.pow(u1, 0.8);
        const armK = i % ctx.armsEff;
        // OB clusters trail slightly further downstream (+0.08..+0.19 rad) as they age (Egusa+09 drift inspiration)!
        const drift = 0.08 + 0.12 * u2;
        const phi = spiralArmAngleAtR(ctx, armK, r, drift) + g1 * (0.06 + 0.14 * p.flocc);
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.026;
        const qGate = qRad > 0.02 ? 1.0 / (1.0 + Math.exp(-(r - qRad) / 0.16)) : 1.0;
        sz = (0.015 + 0.026 * Math.pow(u0, 2.2)) * (1 + 0.7 * vdi);
        w = (0.45 + 2.4 * Math.pow(u0, 2.6)) * qGate * Math.exp(-0.26 * r);
        age = 6.55 + 1.15 * u2;
        logZ = Math.min(Math.max(0.08 - 0.11 * r, -1.3), 0.22);
      } else {
        const r = Math.max(qRad, 0.15) + 2.4 * Math.sqrt(u1);
        const phi = 2 * Math.PI * u2;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.035;
        sz = (0.016 + 0.032 * Math.pow(u0, 2)) * (1 + 0.9 * vdi);
        w = 0.5 + 2.2 * Math.pow(u0, 2.4);
        age = 6.6 + 1.1 * u0;
        logZ = p.bulge < 0.08 && p.arms === 0 ? -0.95 : -0.15;
      }

      w = Math.max(w, 1e-4);
      recs.push({ x, y, z, sz, w, age, logZ, id });
      wSum += w;
    }

    if (wSum > 1e-9) {
      for (const r of recs) {
        writer.emit({
          x: r.x,
          y: r.y,
          z: r.z,
          sx: r.sz,
          sy: r.sz,
          sz: r.sz * 0.85,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: (remLum * r.w) / wSum,
          u0: r.age,
          u1: r.logZ,
          tauV0: 0,
          microDetail: 0.85,
          dustOrNeb: r.age < 6.8 ? 0.18 : 0.0,
          clsId: 1,
          component: SplatComponent.CLUMP,
          archetype: SplatArchetype.STAR_CLUSTER,
          seedId: 80000 + r.id,
        });
      }
    }
  }
}
