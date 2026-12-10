import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_DUST } from '../../rosse-core/streams';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled } from '../sim/merger-sim';
import { SplatArchetype, SplatComponent } from '../types';
import {
  barHook,
  barTipRadius,
  boxMullerF32,
  evalArmBranchAngleAtR,
  evalBarSweptGap,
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

// Reusable zero-allocation SoA scratch columns for 60+ FPS live slider scrubbing
let dustScratchCap = 0;
let dustF32 = new Float32Array(0);
const DUST_STRIDE = 17;

function ensureDustScratch(n: number): Float32Array {
  if (n > dustScratchCap) {
    dustScratchCap = Math.max(n, 8192);
    dustF32 = new Float32Array(dustScratchCap * DUST_STRIDE);
  }
  return dustF32;
}

/**
 * Subsystem 4: 3DGRT Anisotropic Curdled/Filamentary Molecular Dust Clouds (`ARCHETYPE_FRACTAL_DUST`).
 * - Smooth rank-gated emergence from `dust = 0.00` (zero deadzone, zero reshuffle!).
 * - Compact arm-hugging curved cloudlets (no straight tangential broomsticks sticking out of spiral arms!).
 * - Roberts (1969) Mach-gated inner-concave dust shock + Kim & Ostriker sheared feathers + Swing-Amplified flocculent dust.
 * - Athanassoula (1992) curved bar shocks wrapping tangentially onto the orthogonal x2 ILR starburst ring.
 * - Dedicated 28% cold razor-thin GMC midplane + smooth `knots`-scaled magnetized Parker arches & chimneys (NGC 891).
 * - Centaurus A orthogonal (~78 deg minor-axis) folded S-warped dust ring, Cartwheel MIRI spokes, & Jellyfish bow-shock/wake.
 */
export function emitFractalDustSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  nMaxPool: number,
  absorbedBolLum1e6Lsun: number,
  exactBudgetMode = false,
): void {
  const p = ctx.params;
  const dustStr = Math.min(Math.max(p.dust, 0.0), 1.6);
  if (nMaxPool <= 0 || dustStr <= 1e-4 || p.subjectMode === 'star' || p.subjectMode === 'artefact') {
    return;
  }

  const seed = p.seed >>> 0;
  const chi = ctx.winding;
  // Continuous active fraction: exactBudgetMode emits all nMaxPool (for small unit-test budgets);
  // interactive tiers rank-fade cloudlets in smoothly from dust = 0.00 -> 0.25 with permanent RNG IDs!
  const gActivate = exactBudgetMode ? 1.0 : Math.pow(Math.min(dustStr / 0.22, 1.0), 0.55);
  const nEff = gActivate * nMaxPool;
  const nActive = exactBudgetMode ? nMaxPool : Math.min(nMaxPool, Math.ceil(nEff));
  if (nActive <= 0) return;

  // Allow razor-thin edge-on cold GMC midplanes down to thick = 0.04 (zero [0.04..0.06] clamp deadzone!)
  const hzDust = Math.max(p.thick * 0.24, 0.009);
  const hzColdGmc = Math.max(p.thick * 0.14, 0.0075);
  const densScale = Math.pow(Math.max(nMaxPool, 128) / 4000, -0.22);
  const tauScale = Math.pow(Math.max(nMaxPool, 128) / 4000, -0.56);

  const dynMerger = isDynamicalMergerEnabled(p) ? evaluateDynamicalMerger(p) : null;
  const wEll = dynMerger ? 0.0 : ctx.wEllip * (1.0 - smoothstep01(0.0, 0.35, p.polarRing ?? 0));

  /**
   * C1 Athanassoula (1992) leading-edge bar shock spine wrapping tangentially onto
   * the orthogonal x2 ILR nuclear ring (a_x2 = 0.17 * bLen, q_x2 = 0.76) at s -> 0
   * and curling into the inner-concave spiral arm shock (+chi) at s -> 1!
   */
  const evalBarDustSpine = (armSign: number, sFrac: number, bLen: number): [number, number] => {
    const aX2 = 0.17 * bLen;
    const lx = armSign * bLen * (0.035 + 0.965 * sFrac);
    const leadInner =
      -chi * armSign * (aX2 * Math.pow(Math.max(1.0 - sFrac, 0.0), 2.15) + 0.115 * bLen * sFrac * (1.0 - 0.34 * sFrac));
    const tipBlend = Math.pow(Math.min(Math.max((sFrac - 0.66) / 0.34, 0.0), 1.0), 2.1);
    const tipTarget = chi * armSign * (barHook(sFrac) + 0.082) * bLen;
    return [lx, leadInner * (1.0 - tipBlend) + tipTarget * tipBlend];
  };

  const scratch = ensureDustScratch(nMaxPool);
  let irWMaxSum = 0.0;

  for (let i = 0; i < nMaxPool; i++) {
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
    let sx = 0.085;
    let sy = 0.035;
    let sz = hzDust;
    let q: [number, number, number, number] = [0, 0, 0, 1];
    let tauV0 = 0.48 * dustStr;
    let logUmin = 0.2;
    let gammaPdr = 0.08;
    let detail = 1.28;

    if (dynMerger) {
      // KDK Dynamical Two-Galaxy Merger Dust: Dissipative gas streams + Braided Bowed Overlap Shock Curtain!
      const sc = dynMerger.scaleFactor;
      const ovShare = 0.38 * smoothstep01(0.0, 0.85, dynMerger.overlapStrength);
      if (uRole < ovShare) {
        const dx = dynMerger.core1[0] - dynMerger.core0[0];
        const dy = dynMerger.core1[1] - dynMerger.core0[1];
        const dz = dynMerger.core1[2] - dynMerger.core0[2];
        const sep = Math.max(Math.hypot(dx, dy, dz), 0.25);
        const px = -dy / sep;
        const py = dx / sep;
        const braidIdx = (i % 3) - 1;
        const sArc = (u1 * 2.0 - 1.0) * Math.min(0.85, 0.42 * sep + 0.24);
        const bow = 0.17 * (1.0 - sArc * sArc) + 0.045 * braidIdx * Math.sin(sArc * 4.2 + braidIdx);
        x = dynMerger.overlapCentre[0] + px * sArc + (dx / sep) * (bow + g1 * 0.065);
        y = dynMerger.overlapCentre[1] + py * sArc + (dy / sep) * (bow + g1 * 0.065);
        z = dynMerger.overlapCentre[2] + (g2 * 0.055 + 0.025 * braidIdx) * sc;
        q = quatFromTangentAndNormal(px - (dx / sep) * 0.34 * sArc, py - (dy / sep) * 0.34 * sArc, 0.12 * g2);
        sx = (0.078 + 0.052 * u3) * densScale * sc;
        sy = (0.028 + 0.020 * u2) * densScale * sc;
        sz = 0.032 * sc;
        tauV0 = (0.72 + 0.78 * u3) * dustStr * tauScale;
        logUmin = 1.28;
        gammaPdr = 0.48;
        detail = 1.38;
      } else {
        const pool = dynMerger.gasTracers.length > 0 ? dynMerger.gasTracers : dynMerger.tracers;
        const tr = pool[(i * 11 + (seed & 15)) % Math.max(pool.length, 1)]!;
        const G = dynMerger.gals[tr.gal];
        const spread = (tr.tidalStretch > 1.45 ? 0.030 : 0.019) * sc;
        x = tr.x + g1 * spread;
        y = tr.y + g2 * spread;
        z = tr.z + (u2 - 0.5) * spread * 0.75;
        q = quatFromTangentAndNormal(tr.tx, tr.ty, tr.tz, G.n[0], G.n[1], G.n[2]);
        sx = (0.072 + 0.042 * u3) * densScale * sc;
        sy = (0.022 + 0.015 * u2) * densScale * sc;
        sz = 0.022 * sc;
        const stretchAtten = tr.tidalStretch > 1.6 ? 0.58 : 1.0;
        tauV0 = (0.34 + 0.44 * u3) * dustStr * tauScale * stretchAtten;
        logUmin = tr.tidalStretch > 1.5 ? 0.25 : 0.68;
        gammaPdr = 0.18;
        detail = 1.34;
      }
    } else if (uRole < wEll) {
      // Centaurus A (NGC 5128) Orthogonal (~78 deg Minor-Axis) Folded S-Warped Dust Ring/Disc!
      const rEff = Math.max(p.bulgeSize * (1.0 + 0.42 * wEll), 0.08);
      // Concentrated in folded warped ring R in [0.32 .. 1.48] R_e with 2-arm spiral density wave
      const r = rEff * (0.28 + 1.24 * Math.pow(u1, 0.78));
      const phiSpiral = 2.1 * Math.log(Math.max(r / rEff, 0.15));
      const phi = 2.0 * Math.PI * u2 + 0.24 * Math.sin(2.0 * (2.0 * Math.PI * u2 - phiSpiral));
      const wAmp = 0.18 + 0.42 * (p.warpStrength ?? 0.35);
      const warpTilt = wAmp * Math.pow(r / rEff, 1.38) * Math.sin(phi - 0.42);
      const corrZ = 0.026 * rEff * Math.sin(2.0 * phi + (r / rEff) * 3.4);
      const lx = r * Math.cos(phi);
      const ly = r * Math.sin(phi);
      const lz = warpTilt * rEff + corrZ + g2 * 0.018 * rEff;
      // Orthogonal minor-axis orientation (~78 deg = 1.36 rad across spheroid waist!)
      const laneTilt = p.prolate ? 1.34 : 1.24 + 0.18 * Math.min(p.warpStrength ?? 0.35, 1.0);
      const ct = Math.cos(laneTilt);
      const st = Math.sin(laneTilt);
      x = lx;
      y = ct * ly - st * lz;
      z = st * ly + ct * lz;
      const dzdPhi = wAmp * Math.pow(r / rEff, 1.38) * rEff * Math.cos(phi - 0.42);
      const ltx = -r * Math.sin(phi);
      const lty = r * Math.cos(phi);
      const ltz = dzdPhi;
      q = quatFromTangentAndNormal(ltx, ct * lty - st * ltz, st * lty + ct * ltz, 0, -st, ct);
      sx = (0.074 + 0.042 * u3) * rEff * densScale;
      sy = (0.025 + 0.016 * u2) * rEff * densScale;
      sz = 0.016 * rEff;
      const ringEnv = 0.55 + 0.75 * Math.exp(-Math.pow((r / rEff - 0.88) / 0.42, 2));
      tauV0 = (0.46 + 0.58 * u3) * dustStr * tauScale * ringEnv;
      logUmin = 0.54;
      gammaPdr = 0.18;
      detail = 1.36;
    } else {
      // Remap uRole smoothly inside [wEll, 1.0]
      const uSub = (uRole - wEll) / Math.max(1.0 - wEll, 1e-5);
      const polarStr = Math.min(Math.max(p.polarRing ?? 0, 0), 1.0);
      const collStr = Math.min(Math.max(p.collisionalRing ?? 0, 0), 1.0);
      const ramStr = Math.min(Math.max(p.ramPressure ?? 0, 0), 1.0);
      const sepStr = smoothstep01(0.0, 0.45, p.mergerSep ?? 0);
      const barStr = Math.min(Math.max(p.bar, 0), 1.0) * (1.0 - wEll);

      const polarFrac = 0.42 * polarStr;
      const collFrac = 0.38 * collStr;
      const mergerFrac = 0.26 * sepStr;
      const ramFrac = 0.24 * ramStr;
      const barFrac = 0.20 * barStr;
      // Dedicated 28% cold razor-thin GMC midplane + Parker-loop chimney budget (NGC 891) + 9% HST nuclear dust spiral!
      const remDisc = Math.max(0.0, 1.0 - (polarFrac + collFrac + mergerFrac + ramFrac + barFrac));
      const nuclearShare =
        remDisc * 0.09 * (1.0 - 0.62 * ctx.wBar) * smoothstep01(0.02, 0.25, dustStr);
      const armShare =
        (remDisc - nuclearShare) *
        0.74 *
        smoothstep01(0.0, 0.25, p.armStrength * Math.min(ctx.armsEff, 1));

      let cursor = polarFrac;
      if (polarFrac > 1e-4 && uSub < cursor) {
        // Polar-Ring 2-Arm Tightly-Wound Self-Gravitating Spiral Dust (NGC 4650A)
        const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
        const r = 1.42 + 0.92 * u2 + g1 * 0.04;
        const armP = (i % 2) * Math.PI + 3.2 * Math.log(Math.max(r / 1.5, 0.2));
        const phi = u1 < 0.65 ? armP + g2 * 0.22 : 2 * Math.PI * u1;
        const warpPol = 0.06 * (r - 1.5) * Math.sin(phi);
        const ly = r * Math.sin(phi);
        const lz = warpPol + g2 * 0.020;
        x = r * Math.cos(phi);
        y = Math.cos(tilt) * ly - Math.sin(tilt) * lz;
        z = Math.sin(tilt) * ly + Math.cos(tilt) * lz;
        q = quatFromTangentAndNormal(
          -Math.sin(phi),
          Math.cos(tilt) * Math.cos(phi),
          Math.sin(tilt) * Math.cos(phi),
          0,
          -Math.sin(tilt),
          Math.cos(tilt),
        );
        sx = 0.088 * densScale;
        sy = 0.026 * densScale;
        sz = 0.018;
        tauV0 = (0.34 + 0.38 * u3) * dustStr * tauScale;
        logUmin = 0.32;
      } else if (collFrac > 1e-4 && uSub < (cursor += collFrac)) {
        // Cartwheel Collisional Ring: JWST MIRI Wagon-Wheel Hydrocarbon Spokes + Inner/Outer Shock Rims!
        if (u1 < 0.48) {
          const nSpokes = 9;
          const spIdx = i % nSpokes;
          const tSp = u2;
          const r = 0.58 + 1.74 * tSp;
          const phi0 = (2.0 * Math.PI * spIdx) / nSpokes + 0.14 * Math.sin(spIdx * 2.3);
          const phi = phi0 + chi * 0.62 * Math.log(r / 0.58) + g1 * 0.026;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = g2 * hzDust * 0.65;
          const drDt = 1.74;
          const dphiDt = (chi * 0.62 * 1.74) / r;
          q = quatFromTangentAndNormal(
            drDt * Math.cos(phi) - r * dphiDt * Math.sin(phi),
            drDt * Math.sin(phi) + r * dphiDt * Math.cos(phi),
            0,
          );
          sx = 0.084 * densScale;
          sy = 0.022 * densScale;
          sz = hzDust * 0.65;
          tauV0 = (0.32 + 0.36 * u3) * dustStr * tauScale;
          logUmin = 0.62;
          gammaPdr = 0.22;
        } else if (u1 < 0.76) {
          // Inner nuclear dust ring (r ~ 0.58 h_R)
          const phi = 2.0 * Math.PI * u2;
          const r = 0.58 + g1 * 0.04;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = g2 * hzDust * 0.6;
          q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
          sx = 0.072 * densScale;
          sy = 0.024 * densScale;
          sz = hzDust * 0.62;
          tauV0 = (0.44 + 0.42 * u3) * dustStr * tauScale;
          logUmin = 0.78;
          gammaPdr = 0.24;
        } else {
          // Compressed inner edge of expanding outer starburst ring (r ~ 2.31 h_R)
          const phi = 2.0 * Math.PI * u2;
          const r = 2.31 + g1 * 0.035;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = g2 * hzDust * 0.65;
          q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
          sx = 0.088 * densScale;
          sy = 0.025 * densScale;
          sz = hzDust * 0.65;
          tauV0 = (0.38 + 0.42 * u3) * dustStr * tauScale;
          logUmin = 1.15;
          gammaPdr = 0.42;
        }
      } else if (mergerFrac > 1e-4 && uSub < (cursor += mergerFrac)) {
        const sep = Math.max(p.mergerSep ?? 0.5, 0.35);
        const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
        const cx = sep * Math.cos(mAng);
        const cy = sep * Math.sin(mAng);
        const cz = sep * 0.16 * Math.sin(mAng * 1.5);
        const t = 0.22 + 0.62 * u1;
        const bow = 0.22 * sep * Math.sin(Math.PI * t);
        const lat = bow + g1 * 0.14;
        x = t * cx - Math.sin(mAng) * lat;
        y = t * cy + Math.cos(mAng) * lat;
        z = t * cz + g2 * 0.055;
        const ang = mAng + Math.atan2(bow * Math.PI * Math.cos(Math.PI * t), sep) + (u2 - 0.5) * 0.28;
        q = quatFromTangentAndNormal(Math.cos(ang), Math.sin(ang), 0.14 * g2);
        sx = (0.075 + 0.055 * u3) * densScale;
        sy = (0.024 + 0.018 * u2) * densScale;
        sz = 0.030;
        tauV0 = (0.44 + 0.52 * u3) * dustStr * tauScale;
        logUmin = 0.96;
        gammaPdr = 0.32;
        detail = 1.36;
      } else if (ramFrac > 1e-4 && uSub < (cursor += ramFrac)) {
        // Jellyfish Ram-Pressure Stripping: Upstream Compressed Bow-Shock Dust Arc + Stripped Tentacles!
        const cRam = Math.cos(ctx.ramAngleRad);
        const sRam = Math.sin(ctx.ramAngleRad);
        if (u1 < 0.26) {
          const phi = ctx.ramAngleRad + Math.PI + (u2 - 0.5) * 1.55;
          const r = 1.02 + g1 * 0.045;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = g2 * hzDust * 0.7;
          q = quatFromTangentAndNormal(-Math.sin(phi), Math.cos(phi), 0);
          sx = 0.082 * densScale;
          sy = 0.024 * densScale;
          sz = hzDust * 0.72;
          tauV0 = (0.48 + 0.45 * u3) * dustStr * tauScale;
          logUmin = 0.92;
          gammaPdr = 0.30;
        } else {
          const tentId = i % 6;
          const latBase = ((tentId - 2.5) / 2.5) * 0.9;
          const dist = 0.45 + 3.15 * Math.pow(u2, 0.85);
          const lat =
            latBase * (1 + 0.12 * dist) + 0.1 * Math.sin(dist * 2.6 + tentId * 1.7) + g1 * 0.038;
          x = cRam * dist - sRam * lat;
          y = sRam * dist + cRam * lat;
          z = -0.14 * dist + g2 * 0.026;
          q = quatFromTangentAndNormal(cRam, sRam, -0.14);
          sx = 0.085 * densScale;
          sy = 0.024 * densScale;
          sz = 0.024;
          tauV0 = (0.28 + 0.34 * (1 - dist / 3.8)) * dustStr * tauScale;
          logUmin = 0.48;
        }
      } else if (barFrac > 1e-4 && uSub < (cursor += barFrac)) {
        // C1 Athanassoula Leading-Edge Bar Shocks Wrapping onto Orthogonal x2 ILR Starburst Ring!
        const bLen = Math.max(p.barLen, 0.25);
        const cB = Math.cos(ctx.barAngleRad);
        const sB = Math.sin(ctx.barAngleRad);
        const aX2 = 0.17 * bLen;
        const bX2 = 0.76 * aX2;
        if (u1 < 0.30) {
          // Orthogonal x2 ILR starburst ring (elongated along y_bar, blazing in MIRI PAH!)
          const th = 2.0 * Math.PI * u2;
          const lx = (bX2 + g1 * 0.012 * bLen) * Math.cos(th);
          const ly = (aX2 + g1 * 0.014 * bLen) * Math.sin(th);
          const ltx = -bX2 * Math.sin(th) * chi;
          const lty = aX2 * Math.cos(th) * chi;
          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g2 * hzColdGmc * 0.75;
          q = quatFromTangentAndNormal(cB * ltx - sB * lty, sB * ltx + cB * lty, 0);
          sx = 0.048 * Math.max(bLen, 0.5) * densScale;
          sy = 0.017 * Math.max(bLen, 0.5) * densScale;
          sz = hzColdGmc * 0.85;
          tauV0 = (0.58 + 0.48 * u3) * dustStr * tauScale;
          logUmin = 1.25;
          gammaPdr = 0.45;
        } else {
          const armSign = i % 2 === 0 ? 1 : -1;
          const sFrac = u2;
          const [lx0, ly0] = evalBarDustSpine(armSign, sFrac, bLen);
          const ds = 0.014;
          const [lxA, lyA] = evalBarDustSpine(armSign, Math.max(0.0, sFrac - ds), bLen);
          const [lxB, lyB] = evalBarDustSpine(armSign, Math.min(1.0, sFrac + ds), bLen);
          const dlx = lxB - lxA;
          const dly = lyB - lyA;
          const dn = Math.max(Math.hypot(dlx, dly), 1e-6);
          const nxL = -dly / dn;
          const nyL = dlx / dn;
          const lx = lx0 + nxL * g1 * 0.011 * bLen;
          const ly = ly0 + nyL * g1 * 0.011 * bLen;

          x = cB * lx - sB * ly;
          y = sB * lx + cB * ly;
          z = g2 * hzColdGmc * 0.8;
          q = quatFromTangentAndNormal(cB * dlx - sB * dly, sB * dlx + cB * dly, 0);
          sx = 0.068 * Math.max(bLen, 0.45) * densScale;
          sy = 0.017 * Math.max(bLen, 0.45) * densScale;
          sz = hzColdGmc * 0.85;
          tauV0 = (0.52 + 0.50 * u3) * dustStr * tauScale;
          logUmin = 0.62;
          gammaPdr = 0.18;
          detail = 1.35;
        }
      } else if (nuclearShare > 1e-4 && uSub < (cursor += nuclearShare)) {
        // HST/JWST Multi-Arm Inflowing Nuclear Dust Spiral (NGC 628 / M51 / NGC 1097 r = 0.024..0.30 h_R)!
        const r = 0.024 * Math.pow(0.30 / 0.024, u1);
        const mNuc = Math.max(3, ctx.armsEff || 3);
        const armNuc = i % mNuc;
        const wigNuc = 0.14 * Math.sin(3.8 * Math.log(r / 0.024) + armNuc * 2.1);
        const phi =
          ctx.barAngleRad +
          (2.0 * Math.PI * armNuc) / mNuc +
          chi * (Math.log(r / 0.024) / 0.29 + wigNuc) +
          g1 * 0.14;
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        z = g2 * Math.min(hzColdGmc * 0.62, Math.max(0.09 * r, 0.0028));
        const pitchNuc = Math.atan(0.29);
        const tang = phi + chi * (Math.PI * 0.5 - pitchNuc) + (u2 - 0.5) * 0.24;
        q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
        sx = Math.max(0.27 * r, 0.0082) * densScale;
        sy = Math.max(0.078 * r, 0.0028) * densScale;
        sz = Math.min(hzColdGmc * 0.68, Math.max(0.11 * r, 0.0032));
        const nucTurb = Math.min(Math.exp(0.36 * g2 - 0.065), 2.3);
        tauV0 = (0.74 + 0.92 * u3) * nucTurb * dustStr * tauScale * (1.0 - 0.35 * smoothstep01(0.22, 0.30, r));
        logUmin = 0.95 - 1.1 * r;
        gammaPdr = 0.30;
        detail = 1.50;
      } else if (armShare > 1e-4 && uSub < (cursor += armShare)) {
        // Roberts (1969) Mach-Gated Asymmetric Concave Dust Shocks + 30-55 deg Feathers + Outer Branches + Flocculent Wavelets!
        const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0.0), 1.0), 0.72);
        const aPos = smoothstep01(0.0, 0.38, Math.max(p.armStrength, 0.0));
        const uArmRole = (cursor - uSub) / Math.max(armShare, 1e-6);
        const isFloccWavelet = ctx.wFlocc > 0.15 && u3 < 0.75 * ctx.wFlocc && ctx.flocWavelets.length > 0;
        const isSpur = !isFloccWavelet && uArmRole < 0.36 && ctx.spurs.length > 0;
        const isBranch =
          !isFloccWavelet && !isSpur && uArmRole < 0.48 && ctx.armBranches.length > 0;

        if (isFloccWavelet) {
          const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;
          const dPhi = (u1 * 2.0 - 1.0) * fw.dPhiHalf * 1.35;
          const phi = fw.phi0 + dPhi;
          // Dust sits on inner concave edge (-0.022 h_R) of sheared flocculent wavelet
          const r = Math.max(
            0.16,
            fw.r0 * Math.exp(chi * dPhi * fw.tanPitchLocal) - 0.022 + g1 * fw.sigR * 0.48,
          );
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * hzDust * 0.62;
          const fl = evalFlocculentResponse(ctx, r, phi, -0.02);
          const tangFl = fl.tangentAngle + (u2 - 0.5) * 0.28;
          q = quatFromTangentAndNormal(Math.cos(tangFl), Math.sin(tangFl), 0);
          sx = (0.056 + 0.036 * u2) * densScale;
          sy = (0.015 + 0.011 * u3) * densScale;
          sz = hzDust * 0.65;
          tauV0 = (0.44 + 0.54 * u2) * dustStr * tauScale * Math.exp(-0.22 * r) * evalBarSweptGap(ctx, x, y);
          logUmin = 0.48 - 0.16 * r;
          gammaPdr = 0.16;
          detail = 1.44;
        } else if (isSpur) {
          const sIdx = i % ctx.spurs.length;
          const sp = ctx.spurs[sIdx]!;
          const pt = evalSpurPoint(ctx, sIdx, u1, 0.0);
          const phiDisc = 2.0 * Math.PI * u2;
          const phi = phiDisc + aPos * wrapAnglePi(pt.phi + g1 * 0.013 - phiDisc);
          const r = pt.r;
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * hzDust * 0.58;
          const tangSpur = pt.tangentAngle + (u3 - 0.5) * 0.18;
          q = quatFromTangentAndNormal(Math.cos(tangSpur), Math.sin(tangSpur), 0);
          sx = (0.048 + 0.032 * u2) * densScale;
          sy = (0.0082 + 0.0062 * u3) * densScale;
          sz = hzDust * 0.60;
          const cTurbSp = Math.min(Math.exp(0.38 * g2 - 0.072), 2.4);
          tauV0 =
            (0.32 + 0.38 * u3) *
            (1.0 - 0.48 * Math.pow(u1, 1.25)) *
            cTurbSp *
            sp.amp *
            dustStr *
            tauScale *
            Math.exp(-0.21 * r) *
            evalBarSweptGap(ctx, x, y);
          logUmin = 0.38 - 0.15 * r;
          gammaPdr = 0.14;
          detail = 1.48;
        } else if (isBranch) {
          const br = ctx.armBranches[i % ctx.armBranches.length]!;
          const r = br.rFork + Math.max(br.rMax - br.rFork, 0.25) * Math.pow(u1, 0.84);
          const kin = evalSpiralKinematics(ctx, r);
          const phiTarget = evalArmBranchAngleAtR(ctx, br, r, kin.dustPhaseRad);
          const scatter = (0.014 + 0.030 * p.flocc) * (1.7 - 0.7 * aBlend);
          const oneSided = -chi * Math.abs(g1) * scatter * 0.55 + g1 * scatter * 0.25;
          const phiDisc = 2.0 * Math.PI * u2;
          const phi = phiDisc + aPos * wrapAnglePi(phiTarget + oneSided - phiDisc);
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * hzColdGmc * 0.86;
          const pitchBr = Math.atan(br.tanPitchBranch);
          const tang = phi + chi * (Math.PI * 0.5 - pitchBr) + (u2 - 0.5) * 0.22;
          q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
          sx = (0.054 + 0.034 * u2) * densScale;
          sy = (0.010 + 0.008 * u3) * densScale;
          sz = hzColdGmc * 0.88;
          const forkEnv = smoothstep01(br.rFork, br.rFork + 0.18, r);
          tauV0 =
            (0.36 + 0.42 * u3) *
            br.amp *
            forkEnv *
            dustStr *
            tauScale *
            Math.exp(-0.22 * r) *
            evalBarSweptGap(ctx, x, y);
          logUmin = 0.44 - 0.16 * r;
          gammaPdr = 0.16;
          detail = 1.46;
        } else {
          // Asymmetric concave spiral shock spine (65% razor-sharp IRDC shock core + 35% sheared turbulent GMC envelope!)
          const rMin = 0.12 + ctx.wBar * (barTipRadius(ctx) - 0.12);
          const r = rMin + (3.32 - Math.min(rMin, 2.5)) * Math.pow(u1, 0.80);
          const armK = i % Math.max(1, ctx.armsEff);
          const kin = evalSpiralKinematics(ctx, r);
          const phiTarget = spiralArmAngleAtR(ctx, armK, r, kin.dustPhaseRad);
          const isRazorCore = (i % 20) < 13;
          const scatter = ((0.014 + 0.038 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1)) * (1.80 - 0.80 * aBlend);
          // Asymmetric shock profile: sharp upstream concave cut, extended downstream sheared tail!
          const dPhiShock = isRazorCore
            ? -chi * Math.abs(g1) * scatter * 0.36 + g1 * scatter * 0.22
            : -chi * Math.abs(g1) * scatter * 0.72 + g1 * scatter * 0.38;
          const phiDisc = 2.0 * Math.PI * u2;
          const phi = phiDisc + aPos * wrapAnglePi(phiTarget + dPhiShock - phiDisc);
          x = r * Math.cos(phi);
          y = r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * hzColdGmc * (isRazorCore ? 0.76 : 0.96);
          let pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
          if (ctx.wBar > 1e-3) {
            const uLog = Math.min(Math.max(Math.log(Math.max(r, rMin) / rMin), 0.0), 0.5);
            pitchLoc = (1.0 - 0.5 * ctx.wBar) * pitchLoc + ctx.wBar * pitchLoc * uLog;
          }
          const angleJitter = isRazorCore
            ? (u2 - 0.5) * 0.18
            : -chi * (0.18 + 0.30 * u2) + (u3 - 0.5) * 0.26;
          const tang = phi + chi * (Math.PI * 0.5 - pitchLoc) + angleJitter;
          q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
          sx = (isRazorCore ? 0.056 + 0.036 * u2 : 0.064 + 0.042 * u2) * densScale;
          sy =
            (isRazorCore ? 0.0084 + 0.0060 * u3 : 0.016 + 0.012 * u3) *
            densScale *
            (1.48 - 0.48 * aBlend);
          sz = hzColdGmc * (isRazorCore ? 0.84 : 0.96);
          const shockBoost = 0.42 + 0.82 * kin.shockGate * aBlend;
          // Lognormal supersonic ISM turbulence clumping factor (mean ~ 1.0) + broken filament gaps along arm
          const armSegTurb =
            0.72 + 0.48 * Math.sin(5.3 * Math.log(Math.max(r, 0.14)) + 2.0 * phiTarget + armK * 1.9);
          const cTurb = Math.min(Math.exp(0.42 * g2 - 0.088), 2.55) * Math.max(armSegTurb, 0.22);
          tauV0 =
            (isRazorCore ? 0.42 + 0.52 * u3 : 0.26 + 0.34 * u3) *
            cTurb *
            shockBoost *
            dustStr *
            tauScale *
            Math.exp(-0.21 * r) *
            evalBarSweptGap(ctx, x, y);
          logUmin = 0.62 - 0.18 * r;
          gammaPdr = isRazorCore ? 0.22 : 0.17;
          detail = isRazorCore ? 1.50 : 1.40;
        }
      } else {
        // Dedicated Cold GMC Midplane + Turbulent Sheared Inter-Arm PAH Web (r = 0.06..2.45 h_R) + Parker Chimneys (NGC 891)!
        const r = Math.min(
          0.05 - (Math.log(Math.max(u1, 1e-5)) + Math.log(Math.max(u2, 1e-5))) * 0.40,
          2.45,
        );
        const outerTaper = 1.0 - smoothstep01(1.78, 2.44, r);
        const phi = 2.0 * Math.PI * u3;
        const corrZ = 0.012 * Math.sin(3.0 * phi + r * 2.5);
        x = r * Math.cos(phi);
        y = r * Math.sin(phi);
        const baseZ = evalDiscWarpZ(ctx, r, phi) + corrZ;
        const gap = evalBarSweptGap(ctx, x, y);
        const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.2);
        const isChimneySlot = i % 7 === 0 && r < 2.25;

        if (isChimneySlot && knotsCont > 1e-3 && r > 0.34) {
          // Smoothly extrude magnetized Parker-instability arches outside the central bulge (NGC 891 superbubble regime!)
          const signZ = g2 >= 0 ? 1 : -1;
          const wChim = smoothstep01(0.0, 0.35, knotsCont) * smoothstep01(0.34, 0.72, r);
          const hPillar = wChim * (0.042 + 0.13 * Math.min(Math.abs(g2), 1.6) * 0.6) * (0.7 + 0.5 * knotsCont);
          z = baseZ + signZ * hPillar + (1.0 - wChim) * g2 * hzColdGmc * 0.8;
          const tang = phi + chi * (Math.PI * 0.5 - 0.45) + (u2 - 0.5) * 0.42;
          const tx = (1.0 - 0.55 * wChim) * Math.cos(tang) + 0.55 * wChim * (0.45 * Math.cos(tang) + 0.18 * g1);
          const ty = (1.0 - 0.55 * wChim) * Math.sin(tang) + 0.55 * wChim * (0.45 * Math.sin(tang) + 0.18 * g2);
          const tz = 0.62 * wChim * signZ;
          q = quatFromTangentAndNormal(tx, ty, tz, 1, 0, 0);
          sx = (0.068 + 0.042 * u2) * densScale;
          sy = (0.036 + 0.020 * (1.0 - 0.3 * wChim)) * densScale;
          sz = (hzColdGmc * 1.15 + wChim * 0.024) * densScale;
          tauV0 = (0.15 + 0.18 * u1) * dustStr * tauScale * Math.exp(-0.28 * r) * outerTaper * gap;
        } else {
          // Sheared oblique inter-arm cold PAH/dust filaments (25-48 deg pitch -> ZERO concentric circular striping!)
          z = baseZ + g2 * hzColdGmc * 0.82;
          const shearPitch = 0.44 + 0.42 * u2 + (u1 - 0.5) * 0.36;
          const tang = phi + chi * (Math.PI * 0.5 - shearPitch);
          q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);
          sx = (0.125 + 0.072 * Math.min(r, 2.0) * 0.45) * densScale;
          sy = (0.058 + 0.038 * Math.min(r, 2.0) * 0.45) * densScale;
          sz = hzColdGmc * 0.88;
          const cTurbIa = Math.min(Math.exp(0.36 * g1 - 0.065), 2.3);
          tauV0 = (0.14 + 0.17 * u1) * cTurbIa * dustStr * tauScale * Math.exp(-0.32 * r) * outerTaper * gap;
        }
        logUmin = 0.22 - 0.17 * r;
        gammaPdr = 0.07;
        detail = 1.38;
      }

      // PHANGS-JWST Superbubble Feedback Cavities (Lee+23 / Barnes+23): evacuate OB/SN-blown ISM voids & sweep dust onto ragged rims!
      const bubGate = smoothstep01(0.05, 0.35, Math.min(Math.max(p.knots, 0.0), 1.0));
      if (bubGate > 1e-3 && ctx.superbubbles.length > 0) {
        for (let b = 0; b < ctx.superbubbles.length; b++) {
          const bub = ctx.superbubbles[b]!;
          const dxB = x - bub.x;
          const dyB = y - bub.y;
          const maxBound = bub.radius * bub.aspect * 1.42;
          if (Math.abs(dxB) > maxBound || Math.abs(dyB) > maxBound) continue;
          const caB = Math.cos(bub.angleRad);
          const saB = Math.sin(bub.angleRad);
          const uxB = (dxB * caB + dyB * saB) / bub.aspect;
          const uyB = -dxB * saB + dyB * caB;
          const rEll = Math.hypot(uxB, uyB);
          const thB = Math.atan2(uyB, uxB);
          const rHarm =
            bub.radius *
            (1.0 + bub.harmA2 * Math.cos(2.0 * thB + bub.harmP2) + bub.harmA3 * Math.cos(3.0 * thB + bub.harmP3));
          if (rEll < rHarm && rHarm > 1e-4) {
            const dNorm = rEll / rHarm;
            if ((i % 10) < 7) {
              // Sweep 70% of interior dust onto the compressed ragged superbubble shell wall!
              const targetNorm = 0.96 + 0.20 * u3;
              const push = 1.0 + bubGate * (targetNorm / Math.max(dNorm, 0.10) - 1.0);
              x = bub.x + dxB * push;
              y = bub.y + dyB * push;
              const rimTang = Math.atan2(dyB, dxB) + Math.PI * 0.5 + (u2 - 0.5) * 0.25;
              q = quatFromTangentAndNormal(Math.cos(rimTang), Math.sin(rimTang), 0);
              sy *= 1.0 - 0.32 * bubGate;
              tauV0 *= 1.0 + 0.36 * bubGate;
              logUmin += 0.34 * bubGate;
              gammaPdr = Math.min(1.0, gammaPdr + 0.14 * bubGate);
              detail = Math.max(detail, 1.48);
            } else {
              // Evacuate remaining 30% inside the hot X-ray / H II cavity!
              const cavFade = 0.10 + 0.90 * smoothstep01(0.52, 0.98, dNorm);
              tauV0 *= 1.0 - bubGate * (1.0 - cavFade);
            }
            break;
          }
        }
      }
    }

    const rSph = Math.hypot(x, y, z);
    const qPah = Math.min(Math.max(0.036 - 0.005 * rSph + (u3 - 0.5) * 0.012, 0.006), 0.045);
    const logUClamped = Math.min(Math.max(logUmin, -0.85), 1.35);
    const irWeight = tauV0 * sx * sy * Math.exp(-0.30 * rSph) * (1.0 + 0.65 * Math.max(logUClamped, 0));

    if (i < nActive) {
      const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
      irWMaxSum += entrance * irWeight;
      const o = i * DUST_STRIDE;
      scratch[o + 0] = x;
      scratch[o + 1] = y;
      scratch[o + 2] = z;
      scratch[o + 3] = sx;
      scratch[o + 4] = sy;
      scratch[o + 5] = sz;
      scratch[o + 6] = q[0];
      scratch[o + 7] = q[1];
      scratch[o + 8] = q[2];
      scratch[o + 9] = q[3];
      scratch[o + 10] = tauV0;
      scratch[o + 11] = irWeight;
      scratch[o + 12] = qPah;
      scratch[o + 13] = logUClamped;
      scratch[o + 14] = Math.min(Math.max(gammaPdr, 0.0), 1.0);
      scratch[o + 15] = detail;
      scratch[o + 16] = id;
    }
  }

  const denom = Math.max(irWMaxSum, 1e-12);
  for (let i = 0; i < nActive; i++) {
    const o = i * DUST_STRIDE;
    const entrance = exactBudgetMode ? 1.0 : Math.min(Math.max(nEff - i, 0.0), 1.0);
    const irWeight = scratch[o + 11] ?? 0;
    const irBolLum = entrance * ((absorbedBolLum1e6Lsun * irWeight) / denom);
    const tauEff = entrance * (scratch[o + 10] ?? 0);
    writer.emit({
      x: scratch[o + 0] ?? 0,
      y: scratch[o + 1] ?? 0,
      z: scratch[o + 2] ?? 0,
      sx: scratch[o + 3] ?? 0.08,
      sy: scratch[o + 4] ?? 0.03,
      sz: scratch[o + 5] ?? 0.015,
      qx: scratch[o + 6] ?? 0,
      qy: scratch[o + 7] ?? 0,
      qz: scratch[o + 8] ?? 0,
      qw: scratch[o + 9] ?? 1,
      lum1e6Lsun: Math.max(irBolLum, 1e-7),
      u0: scratch[o + 12] ?? 0.03,
      u1: scratch[o + 13] ?? 0.2,
      tauV0: tauEff,
      microDetail: scratch[o + 15] ?? 1.28,
      dustOrNeb: scratch[o + 14] ?? 0.08,
      clsId: 0,
      component: SplatComponent.DUST_EMISSION,
      archetype: SplatArchetype.FRACTAL_DUST,
      isDustEmission: true,
      isDustExtinction: true,
      seedId: 100000 + (scratch[o + 16] ?? i),
    });
  }
}
