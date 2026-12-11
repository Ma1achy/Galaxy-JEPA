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
  sampleSfComplexHub,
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
const HII_STRIDE = 14;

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

  // Precompute normalized CDF over collisional gas shock filaments & self-gravitating TDG knots!
  let mergerHiiCdf: Float64Array | null = null;
  if (dynMerger && dynMerger.gasTracers.length > 0) {
    const gt = dynMerger.gasTracers;
    mergerHiiCdf = new Float64Array(gt.length);
    let acc = 0.0;
    for (let k = 0; k < gt.length; k++) {
      const tr = gt[k]!;
      const outerFade = tr.tidalStretch > 1.50 && !tr.isTdg && tr.shock < 0.08 ? 0.04 : 1.0;
      const wG =
        (0.14 + 4.10 * tr.shock + (tr.isTdg ? 3.20 : 0.0) + (tr.inNuclearInflow ? 2.10 : 0.0)) *
        Math.min(Math.max(tr.gasDens * 0.55, 0.32), 2.8) *
        outerFade;
      acc += Math.max(wG, 1e-5);
      mergerHiiCdf[k] = acc;
    }
    const inv = 1.0 / Math.max(acc, 1e-9);
    for (let k = 0; k < gt.length; k++) mergerHiiCdf[k] = mergerHiiCdf[k]! * inv;
  }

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

    if (dynMerger) {
      // KDK Collisional Sticky-Gas Shock Starbursts + Self-Gravitating TDG Blisters (zero hardcoded 2D parabola!):
      const sc = dynMerger.scaleFactor;
      if (mergerHiiCdf && dynMerger.gasTracers.length > 0) {
        let lo = 0;
        let hi = mergerHiiCdf.length - 1;
        while (lo < hi) {
          const mid = (lo + hi) >> 1;
          if (mergerHiiCdf[mid]! < uMode) lo = mid + 1;
          else hi = mid;
        }
        const tr = dynMerger.gasTracers[lo]!;
        const segOk = tr.segLen <= 0.36 * sc;
        const uSeg = segOk ? u1 : 0.0;
        const bx = segOk ? tr.x + uSeg * (tr.nextX - tr.x) : tr.x;
        const by = segOk ? tr.y + uSeg * (tr.nextY - tr.y) : tr.y;
        const bz = segOk ? tr.z + uSeg * (tr.nextZ - tr.z) : tr.z;
        const spread = (tr.isTdg ? 0.016 : tr.shock > 0.25 ? 0.020 : 0.018) * sc;
        x = bx + g1 * spread;
        y = by + g2 * spread;
        z = bz + g3 * spread * 0.65;
        const shockSizeBoost = tr.shock > 0.30 || tr.isTdg ? 1.22 : 1.0;
        size = (0.013 + 0.026 * Math.pow(u2, 2.2)) * shockSizeBoost * sc;
        weight =
          (0.55 + 2.85 * Math.min(tr.shock, 1.5) + (tr.isTdg ? 2.4 : 0.0) + (tr.inNuclearInflow ? 1.45 : 0.0)) *
          (0.65 + 1.45 * Math.pow(uPareto, 2.2));
        q = quatFromTangentAndNormal(tr.tx, tr.ty, tr.tz, tr.nx, tr.ny, tr.nz);
        logZ = tr.gal === 0 ? 0.02 : -0.22;
      } else {
        const pool = dynMerger.tracers;
        const tr = pool[(i * 13 + 5) % Math.max(pool.length, 1)]!;
        x = tr.x + g1 * 0.020 * sc;
        y = tr.y + g2 * 0.020 * sc;
        z = tr.z + g3 * 0.014 * sc;
        size = (0.013 + 0.024 * Math.pow(u2, 2.1)) * sc;
        weight = tr.tidalStretch > 1.5 ? 0.12 : 0.95;
        q = quatFromTangentAndNormal(tr.tx, tr.ty, tr.tz, tr.nx, tr.ny, tr.nz);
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
      // Gate nuclear ILR rings & bar-tip ansae strictly to genuinely barred discs (bar > 0.45),
      // eliminating the twin glowing nuclear eyes on unbarred/weakly-barred spirals!
      const barShare = 0.18 * smoothstep01(0.45, 0.85, p.bar) * (1.0 - ctx.wEllip);

      let cursor = collShare;
      if (collShare > 1e-4 && uMode < cursor) {
        // Off-centre eccentric 18-bead Cartwheel starburst rim (`cxRim = +0.24, cyRim = -0.09, qRim = 0.85, paRim = 0.34`)!
        const cxRim = 0.24;
        const cyRim = -0.09;
        const rRimBase = 2.34;
        const qRim = 0.85;
        const paRim = 0.34;
        const cPa = Math.cos(paRim);
        const sPa = Math.sin(paRim);
        const beadIdx = i % 18;
        const beadCenter = ((beadIdx + 0.5) / 18.0) * 2.0 * Math.PI + 0.09 * Math.sin(beadIdx * 2.7 + seed);
        const phi = u1 < 0.80 ? beadCenter + g2 * 0.052 : 2.0 * Math.PI * u1;
        const rLoc = rRimBase + g1 * 0.022 + 0.04 * Math.sin(3.0 * phi + 1.1);
        const lx = rLoc * Math.cos(phi);
        const ly = rLoc * qRim * Math.sin(phi);
        x = cxRim + cPa * lx - sPa * ly;
        y = cyRim + sPa * lx + cPa * ly;
        z = g3 * 0.016;
        size = 0.015 + 0.026 * Math.pow(u2, 2.4);
        const crescent = 1.0 + 0.38 * Math.cos(phi - 0.55);
        weight = (1.35 + 2.45 * Math.pow(u2, 2.0)) * crescent * evalQuench(rLoc);
        const dxT = -Math.sin(phi);
        const dyT = qRim * Math.cos(phi);
        q = quatFromTangentAndNormal(cPa * dxT - sPa * dyT, sPa * dxT + cPa * dyT, 0);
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
        // Clumpy x2 ILR Nuclear Ring (35%), Offset Leading Bar-Shock SF (25%), and Dispersed Bar-Tip Ansae (40%)!
        const bLen = Math.max(p.barLen, 0.25);
        const cB = Math.cos(ctx.barAngleRad);
        const sB = Math.sin(ctx.barAngleRad);
        const aX2 = 0.22 * bLen;
        const bX2 = 0.80 * aX2;
        if (u1 < 0.35) {
          const th = 2.0 * Math.PI * u2;
          const lx = (bX2 + g1 * 0.032 * bLen) * Math.cos(th);
          const ly = (aX2 + g2 * 0.032 * bLen) * Math.sin(th);
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g3 * 0.018;
          const ringClump = 0.65 + 0.55 * Math.pow(0.5 + 0.5 * Math.cos(3.0 * th + 1.1), 2);
          size = 0.024 + 0.024 * uPareto;
          weight = 1.15 * ringClump * evalQuench(Math.hypot(x, y));
          q = quatFromTangentAndNormal(
            cB * (-bX2 * Math.sin(th) * chi) - sB * (aX2 * Math.cos(th) * chi),
            sB * (-bX2 * Math.sin(th) * chi) + cB * (aX2 * Math.cos(th) * chi),
            0,
          );
        } else if (u1 < 0.60) {
          // Subdued star formation along offset leading bar dust-lane shocks (fills inner bar naturally in UV!)
          const sideSign = i % 2 === 0 ? 1 : -1;
          const uBar = 0.24 + 0.64 * u2;
          const lx = sideSign * bLen * uBar + g1 * 0.055;
          const ly = chi * sideSign * (0.085 * bLen + barHook(uBar) * bLen * 0.65) + g2 * 0.052;
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g3 * 0.018;
          size = 0.020 + 0.022 * uPareto;
          weight = 0.62 * evalQuench(Math.hypot(x, y));
          q = quatFromTangentAndNormal(cB * sideSign, sB * sideSign, 0);
        } else {
          const tipSign = i % 2 === 0 ? 1 : -1;
          const uTip = 0.78 + 0.24 * u2;
          const lx = tipSign * bLen * uTip + g1 * 0.072;
          const ly = chi * tipSign * barHook(Math.min(uTip, 1.0)) * bLen + g2 * 0.072;
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g3 * 0.022;
          size = 0.036 + 0.032 * uPareto;
          weight = 1.25 * evalQuench(Math.hypot(x, y));
          q = quatFromTangentAndNormal(-sB * chi, cB * chi, 0);
        }
      } else if (ctx.armsEff > 0 && (p.irregularMode ?? 0) < 0.35) {
        // Soneira-Peebles 3-Tier Hierarchical H II Complexes (xi(r) ~ r^-0.80) + Tenorio-Tagle Champagne Blisters!
        const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0.0), 1.0), 0.72);
        const aPos = smoothstep01(0.0, 0.38, Math.max(p.armStrength, 0.0));
        const bTip = barTipRadius(ctx);
        const rMin = 0.11;
        const rDraw = rMin + (2.95 - rMin) * Math.pow(u1, 0.82);
        let tang = 0;
        let shockMod = 1.0;

        if (ctx.wFlocc > 0.15 && u2 < 0.72 * ctx.wFlocc && ctx.flocWavelets.length > 0) {
          const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;
          const dPhi = (u1 * 2.0 - 1.0) * fw.dPhiHalf * 1.15;
          const phi = fw.phi0 + dPhi;
          const rFl = Math.max(
            0.14,
            fw.r0 * Math.exp(chi * dPhi * fw.tanPitchLocal) + 0.016 + g1 * fw.sigR * 0.45,
          );
          x = rFl * Math.cos(phi);
          y = rFl * Math.sin(phi);
          z = evalDiscWarpZ(ctx, rFl, phi) + g2 * 0.018;
          tang = evalFlocculentResponse(ctx, rFl, phi, 0.016).tangentAngle + (uPareto - 0.5) * 0.85;
        } else if (u2 < 0.84 * aBlend && ctx.sfComplexes.length > 0) {
          // 84% drawn from shared Soneira-Peebles Tier-3 GMA Proto-Cluster Hubs with EFF power-law sub-clustering!
          const hub = sampleSfComplexHub(ctx, u1)!;
          const kin = evalSpiralKinematics(ctx, hub.rShock);
          const phiHub = hub.phiShock + kin.driftPerUnitTime * (0.20 + tHiiDyn);
          const hx = hub.rShock * Math.cos(phiHub);
          const hy = hub.rShock * Math.sin(phiHub);
          const uEff = Math.max(randF32(seed, STREAM_PHOTO_KNOTS, id, 11), 0.13);
          const rLoc = Math.min(
            0.42 * hub.radius * Math.sqrt(Math.max(Math.pow(uEff, -1.15) - 1.0, 0.0)),
            2.35 * hub.radius,
          );
          const thLoc = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 12);
          const ctH = Math.cos(hub.tangentAngle);
          const stH = Math.sin(hub.tangentAngle);
          const dPar = rLoc * Math.cos(thLoc) * 1.48 + g1 * hub.radius * 0.22;
          const dPerp = rLoc * Math.sin(thLoc) * 0.64 + g3 * hub.radius * 0.16;
          const tx = hx + ctH * dPar - stH * dPerp;
          const ty = hy + stH * dPar + ctH * dPerp;
          const rHubPt = Math.max(Math.hypot(tx, ty), 0.08);
          const phiHubPt = Math.atan2(ty, tx);
          const phiDisc = 2.0 * Math.PI * u2;
          const phiBlend = phiDisc + aPos * wrapAnglePi(phiHubPt - phiDisc);
          x = rHubPt * Math.cos(phiBlend);
          y = rHubPt * Math.sin(phiBlend);
          z = evalDiscWarpZ(ctx, rHubPt, phiBlend) + g2 * 0.017;
          tang = hub.tangentAngle + (uPareto - 0.5) * 0.94;
          shockMod = 1.0 - aBlend + aBlend * (0.34 + 0.82 * kin.shockGate);
        } else if (u2 < (0.84 + 0.08) * aBlend && ctx.spurs.length > 0) {
          const sIdx = i % ctx.spurs.length;
          const sBimodal = uPareto < 0.4 ? 0.06 + 0.22 * u1 : 0.56 + 0.40 * u1;
          const pt = evalSpurPoint(ctx, sIdx, sBimodal, -chi * 0.022);
          const phiDisc = 2.0 * Math.PI * u1;
          const phi = phiDisc + aPos * wrapAnglePi(pt.phi + g1 * 0.028 - phiDisc);
          x = pt.r * Math.cos(phi);
          y = pt.r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, pt.r, phi) + g2 * 0.017;
          tang = pt.tangentAngle + (uPareto - 0.5) * 0.85;
        } else {
          const armK = i % ctx.armsEff;
          const kin = evalSpiralKinematics(ctx, rDraw);
          const phaseHii = kin.dustPhaseRad + kin.driftPerUnitTime * (0.22 + tHiiDyn);
          const phiTarget = spiralArmAngleAtR(ctx, armK, rDraw, phaseHii);
          const scatterPhi =
            ((0.028 + 0.080 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1)) *
            (2.0 - 1.0 * aBlend);
          const phiDisc = 2.0 * Math.PI * u2;
          const phi = phiDisc + aPos * wrapAnglePi(phiTarget + g1 * scatterPhi - phiDisc);
          x = rDraw * Math.cos(phi);
          y = rDraw * Math.sin(phi);
          z = evalDiscWarpZ(ctx, rDraw, phi) + g2 * 0.018;
          const pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
          tang = phi + chi * (Math.PI * 0.5 - pitchLoc) + (uPareto - 0.5) * 0.88;
          shockMod = 1.0 - aBlend + aBlend * (0.28 + 0.85 * kin.shockGate);
        }
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        const rCur = Math.hypot(x, y);
        const phiCur = Math.atan2(y, x);
        // Multi-scale lognormal turbulent clumping & gap modulation (eliminates even spacing along arms!)
        const jeans1 = 0.5 + 0.5 * Math.sin(rCur * 4.7 + 2.0 * phiCur + (seed % 97) * 0.13);
        const jeans2 = 0.5 + 0.5 * Math.cos(rCur * 9.3 - 3.0 * phiCur + (seed % 53) * 0.29);
        const clumpGapMod = Math.max(0.08, Math.pow(0.58 * jeans1 + 0.42 * jeans2, 1.85) * 1.95);
        // Soft mid-bar shear suppression instead of a hard rMin circular void!
        const barShearMod =
          1.0 -
          0.66 *
            ctx.wBar *
            smoothstep01(0.16, 0.34, rCur) *
            (1.0 - smoothstep01(0.72 * bTip, 1.04 * bTip, rCur));
        const outerFade = 1.0 - smoothstep01(2.35, 3.05, rCur);
        const massDraw = 0.16 + 4.2 * Math.pow(uPareto, 3.45) * (1.0 + 1.3 * vdi);
        size = (0.0068 + 0.027 * Math.pow(uPareto, 2.55)) * (1.0 + 0.50 * vdi);
        weight =
          massDraw *
          shockMod *
          clumpGapMod *
          barShearMod *
          outerFade *
          evalQuench(rCur) *
          Math.exp(-0.42 * rCur);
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

    if (i < nActive) {
      const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
      wMaxSum += entrance * weight;
      const o = i * HII_STRIDE;
      const aspectE = 1.28 + 1.18 * randF32(seed, STREAM_PHOTO_KNOTS, id, 13);
      scratch[o + 0] = x;
      scratch[o + 1] = y;
      scratch[o + 2] = z;
      scratch[o + 3] = size;
      scratch[o + 4] = weight;
      scratch[o + 5] = age;
      scratch[o + 6] = logZ;
      scratch[o + 7] = 0.0;
      scratch[o + 8] = q[0];
      scratch[o + 9] = q[1];
      scratch[o + 10] = q[2];
      scratch[o + 11] = q[3];
      scratch[o + 12] = i;
      scratch[o + 13] = aspectE;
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
    const aspectE = scratch[o + 13] ?? 1.65;

    // Register bright Giant H II anchors (`kind = 2`) for deep-zoom ionizing OB trapezia & pillars!
    if (ctx.anchors.length < 1600 && rSize >= 0.014 && entrance > 0.35) {
      ctx.anchors.push({
        x: rx,
        y: ry,
        z: rz,
        radius: rSize * 1.55,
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
      sx: rSize * aspectE,
      sy: rSize / Math.sqrt(aspectE),
      sz: Math.min(rSize * 0.72, 0.023),
      qx: scratch[o + 8] ?? 0,
      qy: scratch[o + 9] ?? 0,
      qz: scratch[o + 10] ?? 0,
      qw: scratch[o + 11] ?? 1,
      lum1e6Lsun: lum,
      u0: rAge,
      u1: rLogZ,
      // Keep dust extinction strictly in `ARCHETYPE_FRACTAL_DUST` so H II module toggling conserves 100.00% stellar luminosity!
      tauV0: 0,
      microDetail: 1.32,
      dustOrNeb: 0.96,
      clsId: 2,
      component: SplatComponent.CLUMP,
      archetype: SplatArchetype.HII_NEBULA,
      isDustExtinction: false,
      seedId: 50000 + (scratch[o + 12] ?? i),
    });
  }
}
