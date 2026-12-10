import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_KNOTS } from '../../rosse-core/streams';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled } from '../sim/merger-sim';
import { SplatArchetype, SplatComponent } from '../types';
import {
  barHook,
  barTipRadius,
  boxMullerF32,
  evalDiscWarpZ,
  evalFlocculentResponse,
  evalSpiralKinematics,
  evalSpurPoint,
  quatFromTangentAndNormal,
  smoothstep01,
  spiralArmAngleAtR,
  type GalaxyStructureContext,
} from './galaxy-field';
import type { SplatBufferWriter } from './writer';

function wrapAnglePi(a: number): number {
  return ((((a + Math.PI) % (2.0 * Math.PI)) + 2.0 * Math.PI) % (2.0 * Math.PI)) - Math.PI;
}

let hiiScratchCap = 0;
let hiiF32 = new Float32Array(0);
const HII_STRIDE = 13;

function ensureHiiScratch(n: number): Float32Array {
  if (n > hiiScratchCap) {
    hiiScratchCap = Math.max(n, 2048);
    hiiF32 = new Float32Array(hiiScratchCap * HII_STRIDE);
  }
  return hiiF32;
}

/**
 * Subsystem 2: 3DGRT Stratified Wind-Blown Stromgren H II Nebulae (`ARCHETYPE_HII_NEBULA`).
 * - Smooth rank-gated emergence from `sfActivity = 0.00` (eliminates the `knots = 0.14` deadzone & cliff!).
 * - Roberts (1969) / Egusa+09 downstream drift from the concave dust shock + bimodal feather rollup-tip beading.
 * - Orthogonal x2 ILR nuclear starburst ring with Kenney+92 twin-peaks inflow hotspots.
 * - Registers Giant H II anchors (`kind = 2`) in `ctx.anchors` for `16x..4096x` sub-nebula & OB trapezia resolution!
 */
export function emitHiiNebulaeSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nMaxPool: number,
  totalNebLum1e6LsunR: number,
  sfActivity = 1.0,
  exactBudgetMode = false,
): void {
  if (nMaxPool <= 0 || totalNebLum1e6LsunR <= 1e-9) return;
  const p = ctx.params;
  if (p.subjectMode === 'star' || p.subjectMode === 'artefact') return;

  const sfClamped = Math.min(Math.max(sfActivity, 0.0), 1.0);
  const gActivate = exactBudgetMode ? 1.0 : Math.pow(sfClamped, 0.72);
  const nEff = gActivate * nMaxPool;
  const nActive = exactBudgetMode ? nMaxPool : Math.min(nMaxPool, Math.ceil(nEff));
  if (nActive <= 0) return;

  const seed = p.seed >>> 0;
  const chi = ctx.winding;
  const qRad = p.quenchRadius ?? 0;
  const qAct = smoothstep01(0.0, 0.22, qRad);
  const evalQuench = (rCur: number): number => {
    const sig = 1.0 / (1.0 + Math.exp(-(rCur - qRad) / 0.16));
    return 1.0 - qAct * (1.0 - sig);
  };

  const ram = Math.min(Math.max(p.ramPressure ?? 0, 0), 1.0);
  const coll = Math.min(Math.max(p.collisionalRing ?? 0, 0), 1.0);
  const polar = Math.min(Math.max(p.polarRing ?? 0, 0), 1.0);
  const sep = p.mergerSep ?? 0;
  const sepStr = smoothstep01(0.0, 0.45, sep);
  const vdi = p.clumpVdi ?? 0;
  const dynMerger = isDynamicalMergerEnabled(p) ? evaluateDynamicalMerger(p) : null;
  const wEllDusty = dynMerger ? 0.0 : ctx.wEllip * smoothstep01(0.25, 0.65, p.dust) * (1.0 - smoothstep01(0.0, 0.35, polar));

  const scratch = ensureHiiScratch(nMaxPool);
  let wMaxSum = 0.0;

  for (let i = 0; i < nMaxPool; i++) {
    const id = 10000 + i;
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
    const g3 = boxMullerF32(
      randF32(seed, STREAM_PHOTO_KNOTS, id, 7),
      randF32(seed, STREAM_PHOTO_KNOTS, id, 8),
    );
    const uPareto = randF32(seed, STREAM_PHOTO_KNOTS, id, 9);
    const age = 6.12 + 0.42 * randF32(seed, STREAM_PHOTO_KNOTS, id, 10);
    const tHiiDyn = Math.pow(10.0, age - 6.0) * 0.05; // 1 unit time ~ 20 Myr

    let x = 0;
    let y = 0;
    let z = 0;
    let size = 0.032;
    let weight = 1.0;
    let q: [number, number, number, number] = [0, 0, 0, 1];
    let logZ = 0.02;
    let pdrMult = 1.0;

    if (dynMerger) {
      const sc = dynMerger.scaleFactor;
      const ovShare = 0.42 * smoothstep01(0.0, 0.85, dynMerger.overlapStrength);
      if (uMode < ovShare) {
        // Intense bowed overlap shock starburst firestorm (Antennae NGC 4038/39 overlap zone!)
        const dx = dynMerger.core1[0] - dynMerger.core0[0];
        const dy = dynMerger.core1[1] - dynMerger.core0[1];
        const sepCur = Math.max(Math.hypot(dx, dy), 0.25);
        const px = -dy / sepCur;
        const py = dx / sepCur;
        const sArc = (u1 * 2.0 - 1.0) * 0.65;
        const bow = 0.16 * (1.0 - sArc * sArc);
        x = dynMerger.overlapCentre[0] + px * sArc + (dx / sepCur) * (bow + g1 * 0.075);
        y = dynMerger.overlapCentre[1] + py * sArc + (dy / sepCur) * (bow + g2 * 0.075);
        z = dynMerger.overlapCentre[2] + g3 * 0.055 * sc;
        size = (0.024 + 0.048 * Math.pow(u2, 2.2)) * sc;
        weight = 2.95;
        pdrMult = 1.65;
        q = quatFromTangentAndNormal(px, py, 0);
      } else {
        const pool = dynMerger.gasTracers.length > 0 ? dynMerger.gasTracers : dynMerger.tracers;
        const tr = pool[(i * 13 + 5) % Math.max(pool.length, 1)]!;
        const G = dynMerger.gals[tr.gal];
        x = tr.x + g1 * 0.024 * sc;
        y = tr.y + g2 * 0.024 * sc;
        z = tr.z + g3 * 0.016 * sc;
        size = (0.015 + 0.030 * Math.pow(u2, 2.1)) * sc;
        // Aged outer tails have sparse SF EXCEPT at compact tail-tip Tidal Dwarf Galaxies (stretch > 2.2)!
        const tailAtten = tr.tidalStretch > 2.2 ? 2.1 : tr.tidalStretch > 1.45 ? 0.32 : 1.35;
        weight = tailAtten;
        q = quatFromTangentAndNormal(tr.tx, tr.ty, tr.tz, G.n[0], G.n[1], G.n[2]);
        logZ = tr.gal === 0 ? 0.0 : -0.22;
      }
    } else if (wEllDusty > 1e-3 && uMode < wEllDusty) {
      // Centaurus A (NGC 5128) Warped Minor-Axis Gas Disc H II Strings!
      const rEff = Math.max(p.bulgeSize * (1.0 + 0.42 * ctx.wEllip), 0.08);
      const r = rEff * (0.35 + 1.15 * Math.pow(u1, 0.78));
      const phi = 2.0 * Math.PI * u2;
      const wAmp = 0.18 + 0.42 * (p.warpStrength ?? 0.35);
      const warpTilt = wAmp * Math.pow(r / rEff, 1.38) * Math.sin(phi - 0.42);
      const lx = r * Math.cos(phi);
      const ly = r * Math.sin(phi);
      const lz = warpTilt * rEff + g2 * 0.020 * rEff;
      const laneTilt = p.prolate ? 1.34 : 1.24 + 0.18 * Math.min(p.warpStrength ?? 0.35, 1.0);
      const ct = Math.cos(laneTilt);
      const st = Math.sin(laneTilt);
      x = lx;
      y = ct * ly - st * lz;
      z = st * ly + ct * lz;
      q = quatFromTangentAndNormal(-Math.sin(phi), ct * Math.cos(phi), st * Math.cos(phi), 0, -st, ct);
      size = (0.012 + 0.022 * Math.pow(uPareto, 2.2)) * rEff;
      weight = (0.45 + 1.8 * Math.pow(uPareto, 2.6)) * evalQuench(r);
      logZ = -0.10;
    } else {
      const collShare = 0.72 * coll;
      const ramShare = 0.48 * ram;
      const sepShare = 0.42 * sepStr;
      // Route 85% of H II into the tilted polar ring when host is an armless S0/E (fixes face-on disc leak!)
      const polarMult = ctx.armsEff === 0 ? 0.86 : 0.48;
      const polarShare = polarMult * polar;
      const barShare = 0.24 * Math.min(Math.max(p.bar, 0), 1.0) * (1.0 - ctx.wEllip);

      let cursor = collShare;
      if (collShare > 1e-4 && uMode < cursor) {
        const nRimComplexes = 42;
        const cIdx = i % nRimComplexes;
        const basePhi = (2 * Math.PI * cIdx) / nRimComplexes + 0.08 * Math.sin(cIdx * 3.7);
        const phi = basePhi + g2 * 0.018;
        const r = 2.38 + g1 * 0.032;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g3 * 0.018;
        size = 0.016 + 0.028 * Math.pow(u2, 2.4);
        weight = (1.4 + 2.4 * Math.pow(u2, 2.0)) * evalQuench(r);
        q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
        logZ = -0.25;
      } else if (ramShare > 1e-4 && uMode < (cursor += ramShare)) {
        const cRam = Math.cos(ctx.ramAngleRad);
        const sRam = Math.sin(ctx.ramAngleRad);
        if (u1 < 0.30) {
          const phi = ctx.ramAngleRad + Math.PI + (u2 - 0.5) * 1.65;
          const r = 1.06 + g1 * 0.055;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = g2 * 0.024;
          size = 0.038 + 0.036 * u2;
          weight = 1.95;
          q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
        } else {
          const tentId = i % 6;
          const latBase = ((tentId - 2.5) / 2.5) * 0.92;
          const dist = 0.65 + 3.55 * Math.pow(u2, 0.88);
          const wiggle = 0.11 * Math.sin(dist * 2.6 + tentId * 1.7);
          const lat = latBase * (1 + 0.14 * dist) + wiggle + g1 * 0.045;
          x = cRam * dist - sRam * lat;
          y = sRam * dist + cRam * lat;
          z = -0.14 * dist + g2 * 0.038;
          size = 0.026 + 0.036 * (1 - 0.4 * (dist / 4.3));
          weight = 1.35 * Math.exp(-0.22 * dist);
          q = quatFromTangentAndNormal(cRam, sRam, -0.14);
        }
      } else if (sepShare > 1e-4 && uMode < (cursor += sepShare)) {
        const sepSafe = Math.max(sep, 0.35);
        const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
        const cx = sepSafe * Math.cos(mAng);
        const cy = sepSafe * Math.sin(mAng);
        const cz = sepSafe * 0.16 * Math.sin(mAng * 1.5);
        if (u1 < 0.62) {
          const t = 0.28 + 0.44 * u2;
          const bow = 0.2 * sepSafe * Math.sin(Math.PI * t);
          const perpX = -Math.sin(mAng);
          const perpY = Math.cos(mAng);
          x = t * cx + perpX * (bow + g1 * 0.16);
          y = t * cy + perpY * (bow + g1 * 0.16);
          z = t * cz + g2 * 0.07;
          size = 0.032 + 0.052 * Math.pow(u2, 2.0);
          weight = 2.4;
          q = quatFromTangentAndNormal(Math.cos(mAng), Math.sin(mAng), 0);
        } else {
          const compScale =
            Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
          const r = (0.25 + 1.45 * u2) * compScale;
          const armK = i % 2;
          const phi =
            armK * Math.PI + 2.6 * Math.log(r / Math.max(0.2 * compScale, 0.05) + 0.4) + g1 * 0.14;
          const tiltC = 0.58;
          const ct = Math.cos(tiltC);
          const st = Math.sin(tiltC);
          const ly = r * Math.sin(phi);
          const lz = g2 * 0.025;
          x = cx + r * Math.cos(phi);
          y = cy + ct * ly - st * lz;
          z = cz + st * ly + ct * lz;
          size = 0.030 * compScale + 0.028 * Math.pow(u1, 2);
          weight = 1.3;
          q = quatFromTangentAndNormal(-Math.sin(phi), ct * Math.cos(phi), st * Math.cos(phi), 0, -st, ct);
        }
      } else if (polarShare > 1e-4 && uMode < (cursor += polarShare)) {
        const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
        const ct = Math.cos(tilt);
        const st = Math.sin(tilt);
        const r = 1.48 + 0.84 * u2 + g1 * 0.045;
        const armP = (i % 2) * Math.PI + 3.2 * Math.log(Math.max(r / 1.5, 0.2));
        const phi = u1 < 0.70 ? armP + g2 * 0.18 : 2 * Math.PI * u1;
        const ly = r * Math.sin(phi);
        const lz = 0.06 * (r - 1.5) * Math.sin(phi) + g3 * 0.024;
        x = r * Math.cos(phi);
        y = ct * ly - st * lz;
        z = st * ly + ct * lz;
        size = 0.030 + 0.028 * u2;
        weight = 1.25;
        q = quatFromTangentAndNormal(-Math.sin(phi), ct * Math.cos(phi), st * Math.cos(phi), 0, -st, ct);
        logZ = -0.35;
      } else if (barShare > 1e-4 && uMode < (cursor += barShare)) {
        // Orthogonal x2 ILR Nuclear Starburst Ring (with Kenney+92 Twin-Peaks Hotspots) + Bar-Tip Ansae!
        // Note: High-shear mid-bar shaft suppresses SF (Reynaud & Downes 1998)!
        const bLen = Math.max(p.barLen, 0.25);
        const cB = Math.cos(ctx.barAngleRad);
        const sB = Math.sin(ctx.barAngleRad);
        const aX2 = 0.17 * bLen;
        const bX2 = 0.76 * aX2;
        if (u1 < 0.62) {
          const th = 2.0 * Math.PI * u2;
          const lx = (bX2 + g1 * 0.015 * bLen) * Math.cos(th);
          const ly = (aX2 + g2 * 0.015 * bLen) * Math.sin(th);
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g3 * 0.015;
          const twinPeaks = 1.0 + 0.95 * Math.pow(Math.cos(th - (Math.PI * 0.5 - 0.35 * chi)), 2);
          size = 0.020 + 0.020 * uPareto;
          weight = 1.85 * twinPeaks * evalQuench(Math.hypot(x, y));
          pdrMult = 2.2;
          q = quatFromTangentAndNormal(
            cB * (-bX2 * Math.sin(th) * chi) - sB * (aX2 * Math.cos(th) * chi),
            sB * (-bX2 * Math.sin(th) * chi) + cB * (aX2 * Math.cos(th) * chi),
            0,
          );
        } else {
          const tipSign = i % 2 === 0 ? 1 : -1;
          const uTip = 0.90 + 0.10 * u2;
          const lx = tipSign * bLen * uTip + g1 * 0.048;
          const ly = chi * tipSign * barHook(uTip) * bLen + g2 * 0.048;
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g3 * 0.018;
          size = 0.032 + 0.028 * uPareto;
          weight = 1.80 * evalQuench(Math.hypot(x, y));
          pdrMult = 1.45;
          q = quatFromTangentAndNormal(-sB * chi, cB * chi, 0);
        }
      } else if (ctx.armsEff > 0 && (p.irregularMode ?? 0) < 0.35) {
        // Roberts (1969) / Egusa+09 Downstream H II Complexes + Bimodal Feather Rollup-Tip Beads + Flocculent Fleece!
        const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0.0), 1.0), 0.72);
        const rMin = 0.14 + ctx.wBar * (barTipRadius(ctx) - 0.14);
        // Keep radial position r INVARIANT to quenchRadius (quench fades weight in-place, never pushing a fake ring!)
        const rDraw = rMin + (3.18 - Math.min(rMin, 2.4)) * Math.pow(u1, 0.78);
        let tang = 0;
        let shockMod = 1.0;

        if (ctx.wFlocc > 0.15 && u2 < 0.72 * ctx.wFlocc && ctx.flocWavelets.length > 0) {
          const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;
          const dPhi = (u1 * 2.0 - 1.0) * fw.dPhiHalf * 1.15;
          const phi = fw.phi0 + dPhi;
          // H II sits on outer convex downstream edge (+0.016 h_R) of sheared flocculent wavelet
          const rFl = Math.max(
            0.16,
            fw.r0 * Math.exp(chi * dPhi * fw.tanPitchLocal) + 0.016 + g1 * fw.sigR * 0.45,
          );
          x = rFl * Math.cos(phi);
          y = rFl * Math.sin(phi);
          z = evalDiscWarpZ(ctx, rFl, phi) + g2 * 0.020;
          tang = evalFlocculentResponse(ctx, rFl, phi, 0.016).tangentAngle;
        } else if (u2 < 0.24 * aBlend && ctx.spurs.length > 0) {
          // Bimodal feather placement: 40% near arm-feather junction, 60% at KH rollup tips!
          const sIdx = i % ctx.spurs.length;
          const sBimodal = uPareto < 0.4 ? 0.06 + 0.22 * u1 : 0.56 + 0.40 * u1;
          const pt = evalSpurPoint(ctx, sIdx, sBimodal, -chi * 0.022);
          const phiDisc = 2.0 * Math.PI * u1;
          const phi = phiDisc + aBlend * wrapAnglePi(pt.phi + g1 * 0.028 - phiDisc);
          x = pt.r * Math.cos(phi);
          y = pt.r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, pt.r, phi) + g2 * 0.020;
          tang = pt.tangentAngle;
        } else {
          const armK = i % ctx.armsEff;
          const kin = evalSpiralKinematics(ctx, rDraw);
          // Drift downstream from dust shock by t_coll (0.24 ~ 4.8 Myr) + t_HII!
          const phaseHii = kin.dustPhaseRad + kin.driftPerUnitTime * (0.24 + tHiiDyn);
          const phiTarget = spiralArmAngleAtR(ctx, armK, rDraw, phaseHii);
          const scatterPhi =
            ((0.032 + 0.085 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1)) * (2.2 - 1.2 * aBlend);
          const phiDisc = 2.0 * Math.PI * u2;
          const phi = phiDisc + aBlend * wrapAnglePi(phiTarget + g1 * scatterPhi - phiDisc);
          x = rDraw * Math.cos(phi);
          y = rDraw * Math.sin(phi);
          z = evalDiscWarpZ(ctx, rDraw, phi) + g2 * 0.022;
          const pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
          tang = phi + chi * (Math.PI * 0.5 - pitchLoc);
          shockMod = 1.0 - aBlend + aBlend * (0.28 + 0.85 * kin.shockGate);
        }
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        const rCur = Math.hypot(x, y);
        const massDraw = 0.28 + 3.4 * Math.pow(uPareto, 3.2) * (1.0 + 1.3 * vdi);
        size = (0.012 + 0.026 * Math.pow(uPareto, 2.2)) * (1.0 + 0.55 * vdi);
        weight = massDraw * shockMod * evalQuench(rCur) * Math.exp(-0.27 * rCur);
        logZ = Math.min(Math.max(0.1 - 0.11 * rCur, -1.35), 0.22);
      } else {
        const r = 0.12 + 2.25 * Math.sqrt(u1);
        const phi = 2.0 * Math.PI * u2;
        x = r * Math.cos(phi) + 0.32 * (p.lopsidedM1 ?? 0);
        y = r * Math.sin(phi);
        z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.024;
        const irrBoost = Math.max(vdi, p.irregularMode ?? 0);
        size = (0.012 + 0.030 * Math.pow(uPareto, 2.1)) * (1.0 + 0.75 * irrBoost);
        weight = (0.35 + 2.8 * Math.pow(uPareto, 2.8)) * (1.0 + 1.4 * irrBoost) * evalQuench(r);
        q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
        logZ = -0.15 - 0.80 * (1.0 - smoothstep01(0.02, 0.18, p.bulge)) * (ctx.armsEff === 0 ? 1 : 0);
      }
    }

    weight = Math.max(weight, 1e-5);
    wMaxSum += weight;

    if (i < nActive) {
      const o = i * HII_STRIDE;
      scratch[o + 0] = x;
      scratch[o + 1] = y;
      scratch[o + 2] = z;
      scratch[o + 3] = size;
      scratch[o + 4] = weight;
      scratch[o + 5] = age;
      scratch[o + 6] = logZ;
      scratch[o + 7] = 0.052 * Math.max(p.dust, 0.0) * pdrMult;
      scratch[o + 8] = q[0];
      scratch[o + 9] = q[1];
      scratch[o + 10] = q[2];
      scratch[o + 11] = q[3];
      scratch[o + 12] = i;
    }
  }

  const denom = Math.max(wMaxSum, 1e-12);
  for (let i = 0; i < nActive; i++) {
    const o = i * HII_STRIDE;
    const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
    const weight = scratch[o + 4] ?? 0;
    const lum = entrance * ((totalNebLum1e6LsunR * weight) / denom);
    if (lum <= 1e-9) continue;

    const rx = scratch[o + 0] ?? 0;
    const ry = scratch[o + 1] ?? 0;
    const rz = scratch[o + 2] ?? 0;
    const rSize = scratch[o + 3] ?? 0.025;
    const rAge = scratch[o + 5] ?? 6.25;
    const rLogZ = scratch[o + 6] ?? 0.0;
    const pdrTau = entrance * (scratch[o + 7] ?? 0);

    // Register bright Giant H II anchors (`kind = 2`) for deep-zoom ionizing OB trapezia & pillars!
    if (ctx.anchors.length < 1600 && rSize >= 0.018 && entrance > 0.35) {
      ctx.anchors.push({
        x: rx,
        y: ry,
        z: rz,
        radius: rSize * 1.45,
        lum1e6Lsun: lum,
        logAge: rAge,
        logZ: rLogZ,
        kind: 2,
      });
    }

    writer.emit({
      x: rx,
      y: ry,
      z: rz,
      sx: rSize * 1.22,
      sy: rSize * 0.92,
      sz: rSize * 0.76,
      qx: scratch[o + 8] ?? 0,
      qy: scratch[o + 9] ?? 0,
      qz: scratch[o + 10] ?? 0,
      qw: scratch[o + 11] ?? 1,
      lum1e6Lsun: lum,
      u0: rAge,
      u1: rLogZ,
      tauV0: pdrTau,
      microDetail: 1.2,
      dustOrNeb: 0.96,
      clsId: 2,
      component: SplatComponent.CLUMP,
      archetype: SplatArchetype.HII_NEBULA,
      isDustExtinction: pdrTau > 1e-5,
      seedId: 50000 + (scratch[o + 12] ?? i),
    });
  }
}
