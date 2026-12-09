import { randF32 } from '../rosse-core/rng';
import { PhotoStream } from '../rosse-core/streams';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SplatComponent,
  SplatProvenance,
  packHalf2x16AsF32,
  packPopulationWord,
  u32BitsAsF32,
  type ProceduralGalaxyParams,
} from './types';

export interface GeneratedSplatBuffers {
  splats: Float32Array; // N * 16 floats (64 bytes per RadiativeSplat3D)
  residuals: Float32Array; // N * 16 zeros (64 bytes per SplatResidual ML hook)
  count: number;
}

export const GALAXY_PRESETS: Record<string, { label: string; params: Partial<ProceduralGalaxyParams> }> = {
  grand_design: {
    label: 'Grand-Design Spiral',
    params: { bulge: 0.25, bulgeSize: 0.34, sersicN: 2.2, arms: 2, pitchDeg: 18, armStrength: 0.5, dust: 0.42, knots: 0.45, bar: 0, ring: 0 },
  },
  barred_ringed: {
    label: 'Barred Ringed Spiral',
    params: { bulge: 0.24, bulgeSize: 0.30, sersicN: 2.4, arms: 2, pitchDeg: 16, armStrength: 0.45, bar: 0.85, barLen: 1.05, ring: 0.75, ringR: 1.15, dust: 0.45, knots: 0.4 },
  },
  edge_on_dust: {
    label: 'Edge-On Dusty Spiral',
    params: { bulge: 0.30, bulgeSize: 0.36, bulgeFlat: 0.68, sersicN: 2.8, thick: 0.12, arms: 2, pitchDeg: 15, armStrength: 0.4, dust: 0.78, knots: 0.3 },
  },
  giant_elliptical: {
    label: 'Giant Elliptical (n=4)',
    params: { bulge: 0.94, bulgeSize: 0.62, bulgeFlat: 0.78, sersicN: 4.0, halo: 0.06, arms: 0, armStrength: 0, bar: 0, ring: 0, dust: 0.02, knots: 0 },
  },
  flocculent: {
    label: 'Flocculent Multi-Arm',
    params: { bulge: 0.14, bulgeSize: 0.24, sersicN: 1.4, arms: 5, pitchDeg: 24, armStrength: 0.35, flocc: 0.65, dust: 0.48, knots: 0.65 },
  },
  extreme_12_arms: {
    label: 'Extreme: 12 Arms + 3 Rings',
    params: { bulge: 0.22, bulgeSize: 0.32, arms: 12, pitchDeg: 20, armStrength: 0.55, ring: 0.75, ringR: 0.85, nRings: 3, dust: 0.45, knots: 0.6, unrestricted: true },
  },
  extreme_mega_bar: {
    label: 'Extreme: Over-Extended Bar',
    params: { bulge: 0.18, bar: 1.0, barLen: 2.8, arms: 2, pitchDeg: 12, armStrength: 0.5, dust: 0.5, unrestricted: true },
  },
};

export function defaultParams(overrides: Partial<ProceduralGalaxyParams> = {}): ProceduralGalaxyParams {
  return {
    seed: 7,
    nStellar: 6000,
    nDustEmit: 1800,
    bulge: 0.25,
    bulgeSize: 0.34,
    bulgeFlat: 0.72,
    sersicN: 2.2,
    thick: 0.13,
    halo: 0.06,
    arms: 2,
    pitchDeg: 18,
    armStrength: 0.48,
    armWidth: 0.32,
    flocc: 0.2,
    bar: 0.0,
    barLen: 0.9,
    barAngleDeg: 25,
    ring: 0.0,
    ringR: 1.05,
    nRings: 1,
    dust: 0.42,
    knots: 0.42,
    totalFluxNmgy: 1400,
    photometricLit: true,
    scaffoldOnly: false,
    unrestricted: false,
    ...overrides,
  };
}

function invSoftplus(y: number): number {
  const ys = Math.max(y, 1e-6);
  return ys > 20 ? ys : Math.log(Math.expm1(ys));
}

function deprojectedSersicR(u: number, sersicN: number, rE: number): number {
  const nEff = Math.max(sersicN, 0.5);
  const bN = 2 * nEff - 1 / 3 + 4 / (405 * nEff);
  const uc = Math.min(Math.max(u, 1e-5), 0.9995);
  const x = (-Math.log1p(-uc)) ** nEff;
  const r = rE * (x / Math.max(bN ** nEff, 1e-6)) ** (1 / Math.max(1 + 0.35 * (nEff - 1), 0.7));
  return Math.min(Math.max(r, 0.015 * rE), 6 * rE);
}

/**
 * Exact raw-only GZ2 vote -> photometric params mapping (mirrors Python from_votes_photometric).
 * Rejects any `_debiased` or `_flag` key cleanly.
 */
export function fromVotesPhotometric(row: Record<string, number>, seed = 7): ProceduralGalaxyParams {
  for (const k of Object.keys(row)) {
    if (k.includes('_debiased') || k.includes('_flag')) {
      throw new Error(`Disqualified GZ2 vote variant '${k}': raw '_fraction' columns only.`);
    }
  }
  const f = (k: string, d = 0): number => {
    const v = row[k];
    return typeof v === 'number' && Number.isFinite(v) ? Math.min(Math.max(v, 0), 1) : d;
  };
  const fSmooth = f('t01_smooth_or_features_a01_smooth_fraction', 0.2);
  if (fSmooth > 0.75) {
    const fRound = f('t07_rounded_a16_completely_round_fraction', 0.4);
    const fCigar = f('t07_rounded_a18_cigar_shaped_fraction', 0.1);
    return defaultParams({
      seed,
      bulge: 0.92,
      bulgeSize: 0.62,
      bulgeFlat: Math.min(Math.max(0.95 - 0.55 * fCigar, 0.35), 0.95),
      sersicN: 3.2 + 1.2 * fRound,
      arms: 0,
      armStrength: 0,
      dust: 0.02,
      knots: 0,
    });
  }
  const fBar = f('t03_bar_a06_bar_fraction', 0);
  const fSpiral = f('t04_spiral_a08_spiral_fraction', 0.6);
  const bNo = f('t05_bulge_prominence_a10_no_bulge_fraction', 0);
  const bJn = f('t05_bulge_prominence_a11_just_noticeable_fraction', 0.4);
  const bOb = f('t05_bulge_prominence_a12_obvious_fraction', 0.4);
  const bDom = f('t05_bulge_prominence_a13_dominant_fraction', 0.2);
  const bulgeBt = Math.min(Math.max(0.04 * bNo + 0.16 * bJn + 0.34 * bOb + 0.58 * bDom, 0.05), 0.68);
  const barLen = fBar > 0.2 ? Math.min(Math.max(0.55 + 0.75 * fBar, 0.55), 1.45) : 0;
  return defaultParams({
    seed,
    bulge: bulgeBt,
    bulgeSize: Math.min(Math.max(0.18 + 0.3 * bulgeBt, 0.18), 0.48),
    sersicN: Math.min(Math.max(1 + 3.8 * bulgeBt, 1), 4.2),
    arms: fSpiral > 0.25 ? 2 : 0,
    armStrength: Math.min(0.5 * fSpiral, 0.5),
    bar: fBar,
    barLen,
    ring: f('t08_odd_feature_a19_ring_fraction', 0),
    ringR: barLen > 0.2 ? 1.1 * barLen : 1.05,
    dust: Math.min(Math.max(0.32 + 0.55 * f('t08_odd_feature_a38_dust_lane_fraction', 0), 0.15), 0.95),
    knots: Math.min(Math.max(0.45 * fSpiral, 0.05), 0.6),
  });
}

/** Deterministic 3D photometric splat generator (bit-compatible with Python procedural.py). */
export function generateProceduralSplats(params: ProceduralGalaxyParams): GeneratedSplatBuffers {
  const p = params;
  const arms = Math.max(0, p.unrestricted ? Math.round(p.arms) : Math.min(Math.round(p.arms), 6));
  const sersicN = Math.max(0.5, p.unrestricted ? p.sersicN : Math.min(p.sersicN, 6));
  const nRings = Math.max(1, p.unrestricted ? Math.round(p.nRings) : 1);

  const wb0 = Math.max(0, p.bulge);
  const wh0 = Math.max(0, p.halo);
  const wbar0 = p.bar > 0.05 ? 0.18 * p.bar : 0;
  const wring0 = p.ring > 0.05 ? 0.14 * p.ring : 0;
  const wd0 = p.bulge < 0.88 ? Math.max(0, 1 - Math.min(0.95, wb0 + wh0)) : 0.02;
  const wSum = Math.max(wb0 + wh0 + wbar0 + wring0 + wd0, 1e-6);
  const wb = wb0 / wSum;
  const wh = wh0 / wSum;
  const wbar = wbar0 / wSum;
  const wring = wring0 / wSum;
  const wd = wd0 / wSum;

  const nTot = Math.max(64, Math.round(p.nStellar));
  const nKnots = p.scaffoldOnly || arms === 0 ? 0 : Math.round(nTot * 0.08 * Math.min(Math.max(p.knots, 0), 1));
  const nMain = nTot - nKnots;
  const nBulge = Math.round(nMain * wb);
  const nHalo = Math.round(nMain * wh);
  const nBar = Math.round(nMain * wbar);
  const nRing = Math.round(nMain * wring);
  const nDisc = Math.max(0, nMain - nBulge - nHalo - nBar - nRing);
  const nDustEmit = p.dust > 0.02 ? Math.max(0, Math.round(p.nDustEmit)) : 0;

  const totalCount = nBulge + nHalo + nBar + nRing + nDisc + nKnots + nDustEmit;
  const splats = new Float32Array(totalCount * RADIATIVE_SPLAT_3D_FLOATS);
  const residuals = new Float32Array(totalCount * RADIATIVE_SPLAT_3D_FLOATS); // zero-init ML hook

  let cursor = 0;
  const writeSplat = (
    x: number,
    y: number,
    z: number,
    sx: number,
    sy: number,
    sz: number,
    angleZ: number,
    fluxLinear: number,
    u0: number,
    u1: number,
    u2: number,
    u3: number,
    dustOrNeb: number,
    clsId: number,
    comp: number,
    flags: number,
  ): void => {
    const o = cursor * RADIATIVE_SPLAT_3D_FLOATS;
    const pop = packPopulationWord(clsId, comp, SplatProvenance.PROCEDURAL_SCAFFOLD, flags);
    splats[o + 0] = x;
    splats[o + 1] = y;
    splats[o + 2] = z;
    splats[o + 3] = u32BitsAsF32(pop);
    splats[o + 4] = sx;
    splats[o + 5] = sy;
    splats[o + 6] = sz;
    splats[o + 7] = dustOrNeb;
    splats[o + 8] = 0;
    splats[o + 9] = 0;
    splats[o + 10] = Math.sin(0.5 * angleZ);
    splats[o + 11] = Math.cos(0.5 * angleZ);
    splats[o + 12] = invSoftplus(fluxLinear);
    splats[o + 13] = packHalf2x16AsF32(u0, u1);
    splats[o + 14] = packHalf2x16AsF32(u2, u3);
    splats[o + 15] = u32BitsAsF32(cursor);
    cursor++;
  };

  const barAng = (p.barAngleDeg * Math.PI) / 180;
  const cb = Math.cos(barAng);
  const sb = Math.sin(barAng);
  const cotP = 1 / Math.tan((Math.min(Math.max(p.pitchDeg, 4), 65) * Math.PI) / 180);

  // 1. Always-3D deprojected Sersic bulge (+ boxy-peanut thickening when barred)
  if (nBulge > 0) {
    const flat = Math.min(Math.max(p.bulgeFlat, 0.3), 1.0);
    const rArr = new Float32Array(nBulge);
    let wTot = 0;
    for (let i = 0; i < nBulge; i++) {
      const r = deprojectedSersicR(randF32(p.seed, PhotoStream.stellar, i, 0), sersicN, Math.max(p.bulgeSize, 0.08));
      rArr[i] = r;
      wTot += 1 / (0.04 + r * r);
    }
    for (let i = 0; i < nBulge; i++) {
      const r = rArr[i] ?? 0.2;
      const cosTh = 2 * randF32(p.seed, PhotoStream.stellar, i, 1) - 1;
      const sinTh = Math.sqrt(Math.max(0, 1 - cosTh * cosTh));
      const phi = 2 * Math.PI * randF32(p.seed, PhotoStream.stellar, i, 2);
      const x = r * sinTh * Math.cos(phi);
      const y = r * sinTh * Math.sin(phi);
      let z = r * cosTh * flat;
      if (p.bar > 0.3) {
        const xb = x * cb + y * sb;
        z *= 1 + 0.35 * p.bar * Math.exp(-0.5 * ((Math.abs(xb) - 0.35 * p.bulgeSize) / Math.max(0.25 * p.bulgeSize, 0.05)) ** 2);
      }
      const sc = 0.045 + 0.22 * r;
      const fl = (p.totalFluxNmgy * wb * (1 / (0.04 + r * r))) / Math.max(wTot, 1e-12);
      const u0 = Math.min(Math.max(-0.75 + 0.14 * Math.log10(Math.max(r / Math.max(p.bulgeSize, 0.05), 0.1)), -1.2), 0.6);
      writeSplat(x, y, z, sc, sc, sc * Math.max(flat, 0.4), phi, fl, u0, 0.25, 0, 0, 0, 0, SplatComponent.BULGE, 0);
    }
  }

  // 2. Halo
  for (let i = 0; i < nHalo; i++) {
    const id = 100000 + i;
    const r = 0.6 + 3.2 * randF32(p.seed, PhotoStream.stellar, id, 0) ** 0.7;
    const cosTh = 2 * randF32(p.seed, PhotoStream.stellar, id, 1) - 1;
    const sinTh = Math.sqrt(Math.max(0, 1 - cosTh * cosTh));
    const phi = 2 * Math.PI * randF32(p.seed, PhotoStream.stellar, id, 2);
    const sc = 0.35 + 0.25 * r;
    writeSplat(
      r * sinTh * Math.cos(phi),
      r * sinTh * Math.sin(phi),
      0.75 * r * cosTh,
      sc,
      sc,
      0.85 * sc,
      phi,
      (p.totalFluxNmgy * wh) / nHalo,
      -0.55,
      0.15,
      0,
      0,
      0,
      0,
      SplatComponent.HALO,
      0,
    );
  }

  // 3. Bar
  for (let i = 0; i < nBar; i++) {
    const id = 200000 + i;
    const xb = (2 * randF32(p.seed, PhotoStream.stellar, id, 0) - 1) * p.barLen;
    const frac = xb / Math.max(p.barLen, 0.1);
    const yb = (randF32(p.seed, PhotoStream.stellar, id, 1) - 0.5) * 0.34 * p.barLen * Math.sqrt(Math.max(0.15, 1 - 0.7 * frac * frac));
    const zb = (randF32(p.seed, PhotoStream.stellar, id, 2) - 0.5) * 0.44 * p.thick;
    const scBase = Math.max(p.barLen, 0.4);
    writeSplat(
      xb * cb - yb * sb,
      xb * sb + yb * cb,
      zb,
      0.16 * scBase,
      0.08 * scBase,
      Math.max(0.04, 0.5 * p.thick),
      barAng,
      (p.totalFluxNmgy * wbar) / nBar,
      -0.45,
      0.15,
      0,
      0,
      0,
      0,
      SplatComponent.BAR,
      0,
    );
  }

  // 4. Rings
  for (let i = 0; i < nRing; i++) {
    const id = 300000 + i;
    const rIdx = i % nRings;
    const r0 = p.ringR * (1 + 0.65 * rIdx);
    const phi = 2 * Math.PI * randF32(p.seed, PhotoStream.stellar, id, 0);
    const r = r0 + (randF32(p.seed, PhotoStream.stellar, id, 1) - 0.5) * 0.22 * r0;
    const z = (randF32(p.seed, PhotoStream.stellar, id, 2) - 0.5) * 0.8 * p.thick;
    writeSplat(
      r * Math.cos(phi),
      r * Math.sin(phi),
      z,
      0.08,
      0.14 + 0.06 * r,
      Math.max(0.03, 0.4 * p.thick),
      phi,
      (p.totalFluxNmgy * wring) / nRing,
      0.45,
      -0.2,
      0,
      0,
      0.08,
      1,
      SplatComponent.RING,
      0,
    );
  }

  // 5. Thin (85%) + Thick (15%) flared spiral disc
  if (nDisc > 0) {
    const boosts = new Float32Array(nDisc);
    const rVals = new Float32Array(nDisc);
    const phiVals = new Float32Array(nDisc);
    const isYoung = new Uint8Array(nDisc);
    let bSum = 0;
    for (let i = 0; i < nDisc; i++) {
      const id = 400000 + i;
      const u0 = randF32(p.seed, PhotoStream.stellar, id, 0);
      const u1 = randF32(p.seed, PhotoStream.stellar, id, 1);
      const u2 = randF32(p.seed, PhotoStream.stellar, id, 2);
      const u3 = randF32(p.seed, PhotoStream.stellar, id, 3);
      const r = Math.min(Math.max(-Math.log(Math.max(u0 * u1, 1e-6)), 0.05), 4.2);
      const phi = 2 * Math.PI * u2;
      rVals[i] = r;
      phiVals[i] = phi;
      let boost = 1.0;
      if (arms > 0 && p.armStrength > 0) {
        const wave = 0.5 * (1 + Math.cos(arms * (phi - cotP * Math.log(Math.max(r, 0.25)))));
        boost = 1 - 0.45 * p.armStrength + 1.45 * p.armStrength * wave * wave;
        if (wave > 0.72 && u3 < 0.65) isYoung[i] = 1;
      }
      boosts[i] = boost;
      bSum += boost;
    }
    for (let i = 0; i < nDisc; i++) {
      const id = 400000 + i;
      const r = rVals[i] ?? 1.0;
      const phi = phiVals[i] ?? 0.0;
      const u3 = randF32(p.seed, PhotoStream.stellar, id, 3);
      const u4 = randF32(p.seed, PhotoStream.stellar, id, 4);
      const hzLocal = (u4 > 0.85 ? 2.3 * p.thick : p.thick) * (1 + 0.12 * r);
      const zSign = u3 >= 0.5 ? 1 : -1;
      const zU = Math.min(Math.max(2 * Math.abs(u3 - 0.5), 1e-4), 0.999);
      const z = Math.min(Math.max(zSign * -Math.log1p(-zU) * 0.55 * hzLocal, -0.55), 0.55);
      const young = (isYoung[i] ?? 0) === 1;
      const fl = (p.totalFluxNmgy * wd * (boosts[i] ?? 1)) / Math.max(bSum, 1e-12);
      const u0 = Math.min(Math.max(-0.2 + 0.22 * r + (young ? 0.55 : 0), -0.9), 1.1);
      writeSplat(
        r * Math.cos(phi),
        r * Math.sin(phi),
        z,
        0.09 + 0.08 * r,
        0.14 + 0.14 * r,
        Math.min(Math.max(0.55 * hzLocal, 0.025), 0.18),
        phi,
        fl,
        u0,
        young ? -0.35 : 0.1,
        0,
        0,
        young ? 0.06 : 0,
        young ? 1 : 0,
        SplatComponent.DISC,
        0,
      );
    }
  }

  // 6. Physical power-law H II knots (disabled in scaffoldOnly mode)
  if (nKnots > 0 && arms > 0) {
    const lArr = new Float32Array(nKnots);
    let lSum = 0;
    let lMax = 1;
    for (let i = 0; i < nKnots; i++) {
      const u3 = randF32(p.seed, PhotoStream.knots, i, 3);
      const lk = Math.min(Math.max(1 - 0.96 * u3, 0.04), 1.0) ** -1.1;
      lArr[i] = lk;
      lSum += lk;
      if (lk > lMax) lMax = lk;
    }
    for (let i = 0; i < nKnots; i++) {
      const u0 = randF32(p.seed, PhotoStream.knots, i, 0);
      const u1 = randF32(p.seed, PhotoStream.knots, i, 1);
      const u2 = randF32(p.seed, PhotoStream.knots, i, 2);
      const r = 0.35 + 2.75 * u0 ** 0.75;
      const armK = i % arms;
      const phi = (2 * Math.PI * armK) / arms + cotP * Math.log(Math.max(r, 0.25)) + 0.08 + (u1 - 0.5) * 0.28;
      const z = (u2 - 0.5) * 0.4 * p.thick;
      const lk = lArr[i] ?? 1;
      const sc = 0.03 + 0.04 * Math.sqrt(lk / lMax);
      const fl = (p.totalFluxNmgy * 0.08 * Math.max(p.knots, 0.1) * lk) / Math.max(lSum, 1e-12);
      writeSplat(r * Math.cos(phi), r * Math.sin(phi), z, sc, sc, 0.6 * sc, phi, fl, 0.95, -0.6, 0, 0, 0.32, 2, SplatComponent.CLUMP, 0);
    }
  }

  // 7. G_dust emission splats (JWST MIRI PAH web + Herschel FIR)
  if (nDustEmit > 0) {
    const hzD = 0.45 * p.thick;
    const flEach = (p.totalFluxNmgy * 0.85 * p.dust) / nDustEmit;
    for (let i = 0; i < nDustEmit; i++) {
      const u0 = randF32(p.seed, PhotoStream.dust, i, 0);
      const u1 = randF32(p.seed, PhotoStream.dust, i, 1);
      const u2 = randF32(p.seed, PhotoStream.dust, i, 2);
      const u3 = randF32(p.seed, PhotoStream.dust, i, 3);
      const r = Math.min(Math.max(-1.2 * Math.log(Math.max(u0 * u1, 1e-5)), 0.15), 3.8);
      const onLane = arms > 0 && p.armStrength > 0 && u3 < 0.65;
      const phi = onLane
        ? (2 * Math.PI * (i % arms)) / arms + cotP * Math.log(Math.max(r, 0.25)) - 0.18 + (u2 - 0.5) * 0.22
        : 2 * Math.PI * u2;
      const z = (u3 - 0.5) * 2 * hzD;
      writeSplat(
        r * Math.cos(phi),
        r * Math.sin(phi),
        z,
        onLane ? 0.08 + 0.04 * r : 0.22 + 0.12 * r,
        onLane ? 0.2 + 0.1 * r : 0.26 + 0.14 * r,
        Math.max(0.025, 0.6 * hzD),
        phi,
        flEach,
        onLane ? 1.4 : 0.2,
        onLane ? 0.7 : -0.4,
        r < 1.5 ? 0.6 : -0.2,
        onLane ? -0.2 : 1.3,
        p.dust,
        3,
        SplatComponent.DUST_EMISSION,
        1, // bit 0 = is_dust_emission
      );
    }
  }

  return { splats, residuals, count: cursor };
}
