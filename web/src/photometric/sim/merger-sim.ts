import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_VARIATION } from '../../rosse-core/streams';
import { boxMullerF32 } from '../subsystems/galaxy-field';
import type { MergerGalaxyType, ProceduralGalaxyParams } from '../types';

const MERGER_DT = 0.012;
const MERGER_MAX_STEPS = 1200;
const MERGER_FUTURE_TIME = 8.4; // ~700 steps forward from chosen mStage
const CORE_SOFT2 = 0.02;
const MERGER_F0 = -2.2;
const MERGER_HALO_FLAT = 0.6;
const MERGER_HALO_RC2 = 0.5;
const MERGER_WARM_LIT = 0.15;
const MERGER_GAS_RELAX = 0.26;
const ORBIT_BOUND = 0.85;
const ORBIT_FRICTION = 0.3;
const FRICTION_V0SQ = 0.4;
const SAT_HALO_EXCESS = 10.0;
const MINOR_RATIO = 1.0 / 3.0;

/** Default mTime value corresponding to the preset's exact chosen `mStage`. */
export const MERGER_DEFAULT_MTIME = 10.0;
export const MERGER_MAX_MTIME = 24.0;

export interface MergerGalFrame {
  type: MergerGalaxyType;
  mass: number;
  soft: number;
  rd: number;
  rmax: number;
  arms: number;
  pitch: number;
  bar: boolean;
  halo: number;
  haloOut: number;
  haloRc2: number;
  n: [number, number, number];
  e1: [number, number, number];
  e2: [number, number, number];
}

export interface MergerTracerSample {
  /** World 3D position in h_R units (centred on pair barycentre/frame). */
  x: number;
  y: number;
  z: number;
  /** Local streamline tangent unit vector for anisotropic splat orientation. */
  tx: number;
  ty: number;
  tz: number;
  /** Parent galaxy (0 = primary, 1 = secondary). */
  gal: 0 | 1;
  /** Initial galactocentric radius R_0 / r_d. */
  r0Norm: number;
  /** Current distance from parent core / max(R_0, 0.15): >1.55 indicates tidal tail / bridge! */
  tidalStretch: number;
  /** 0 = bulge/elliptical, 1 = old disc, 2 = spiral arm / bar, 3 = dissipative gas/dust. */
  role: 0 | 1 | 2 | 3;
}

export interface EvaluatedMergerState {
  core0: [number, number, number];
  core1: [number, number, number];
  sep: number;
  scaleFactor: number;
  gals: [MergerGalFrame, MergerGalFrame];
  tracers: MergerTracerSample[];
  gasTracers: MergerTracerSample[];
  overlapCentre: [number, number, number];
  overlapStrength: number;
}

interface CachedMergerSim {
  nTracers: number;
  n0: number;
  nSnapsChosen: number;
  nSnapsFuture: number;
  /** Core positions per snapshot: (nSnapsTotal * 6) floats [c0x,c0y,c0z, c1x,c1y,c1z]. */
  coreSnaps: Float32Array;
  /** Tracer positions per snapshot: (nSnapsTotal * nTracers * 3) floats. */
  posSnaps: Float32Array;
  /** Tracer tangents per snapshot: (nSnapsTotal * nTracers * 3) floats. */
  tanSnaps: Float32Array;
  r0Arr: Float32Array;
  rInitArr: Float32Array;
  roleArr: Uint8Array;
  gals: [MergerGalFrame, MergerGalFrame];
  frameCentre: [number, number, number];
  frameScale: number;
}

const SIM_CACHE = new Map<string, CachedMergerSim>();
const MAX_CACHE = 4;

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(Math.max(x, lo), hi);
}

function discFrame(spinDeg: number, az: number): {
  n: [number, number, number];
  e1: [number, number, number];
  e2: [number, number, number];
} {
  const s = (spinDeg * Math.PI) / 180;
  const nx = Math.sin(s) * Math.cos(az);
  const ny = Math.sin(s) * Math.sin(az);
  const nz = Math.cos(s);
  let e1x = Math.abs(nz) < 0.9 ? ny : 0;
  let e1y = Math.abs(nz) < 0.9 ? -nx : nz;
  let e1z = Math.abs(nz) < 0.9 ? 0 : -ny;
  const l1 = Math.max(Math.hypot(e1x, e1y, e1z), 1e-8);
  e1x /= l1;
  e1y /= l1;
  e1z /= l1;
  const e2x = ny * e1z - nz * e1y;
  const e2y = nz * e1x - nx * e1z;
  const e2z = nx * e1y - ny * e1x;
  return {
    n: [nx, ny, nz],
    e1: [e1x, e1y, e1z],
    e2: [e2x, e2y, e2z],
  };
}

function circularSpeed(g: MergerGalFrame, r: number, haloShare = 1.0): number {
  const q = r * r + g.soft * g.soft;
  const rr = r * r;
  let v2 = (g.mass * 0.45 * rr) / (q * Math.sqrt(q));
  if (g.type === 'elliptical') {
    const t = r / (r + 0.45 * g.rd);
    v2 += (g.mass * 0.55 * t * t) / Math.max(r, 0.03);
  } else {
    const x = r / Math.max(g.rd, 0.05);
    const frac = 1.0 - (1.0 + x) * Math.exp(-x);
    v2 += (g.mass * 0.55 * 1.25 * frac) / Math.max(r, 0.03);
  }
  const hh = g.halo * g.mass * haloShare;
  if (hh > 0) {
    v2 += (hh * rr) / (rr + g.haloRc2);
  }
  return Math.sqrt(Math.max(v2, 1e-6));
}

export function isDynamicalMergerEnabled(p: ProceduralGalaxyParams): boolean {
  return Boolean(p.mergerActive);
}

function buildMergerSim(p: ProceduralGalaxyParams): CachedMergerSim {
  const seed = p.seed >>> 0;
  const q = clamp(p.mergerMassRatio ?? 0.75, 0.08, 1.0);
  const rp = clamp(p.mPeri ?? 0.95, 0.35, 3.2);
  const mStage = clamp(p.mStage ?? 2.4, -1.8, 6.5);
  const spin1 = p.mSpin1 ?? 25;
  const spin2 = p.mSpin2 ?? 55;
  const tiltDeg = p.mTilt ?? 22;
  const mEcc = clamp(p.mEcc ?? 1.0, 0.65, 1.45);
  const mFric = clamp(p.mFriction ?? 0.45, 0.0, 1.2);
  const ty1: MergerGalaxyType = p.mType1 ?? (p.bulge > 0.8 && p.arms === 0 ? 'elliptical' : 'spiral');
  const ty2: MergerGalaxyType = p.mType2 ?? ty1;
  const arms1 = Math.max(0, Math.round(p.mArms1 ?? (ty1 === 'spiral' ? Math.max(p.arms, 2) : 0)));
  const arms2 = Math.max(0, Math.round(p.mArms2 ?? (ty2 === 'spiral' ? 2 : 0)));
  const bar1 = (p.mBar1 ?? p.bar) > 0.35;
  const bar2 = (p.mBar2 ?? 0) > 0.35;

  const spiralBulgeFraction = Math.min(p.bulge * 0.45, 0.28);

  // Cache the inputs actually used by the simulation. Quantizing the key
  // alone can return a different trajectory depending on evaluation order.
  const cacheKey = JSON.stringify([
    seed,
    q,
    rp,
    mStage,
    spin1,
    spin2,
    tiltDeg,
    mEcc,
    mFric,
    ty1,
    ty2,
    arms1,
    arms2,
    bar1 ? 1 : 0,
    bar2 ? 1 : 0,
    spiralBulgeFraction,
  ]);
  const hit = SIM_CACHE.get(cacheKey);
  if (hit) {
    SIM_CACHE.delete(cacheKey);
    SIM_CACHE.set(cacheKey, hit);
    return hit;
  }

  // 1. Parabolic / bound Barker orbit initial conditions (ported from Rosse src/sim/merger.ts)
  const Mt = 1.0 + q;
  const rr0 = (2.0 * rp) / (1.0 + Math.cos(MERGER_F0));
  const hOrb = Math.sqrt(Mt * 2.0 * rp);
  const ox = rr0 * Math.cos(MERGER_F0);
  const oy = rr0 * Math.sin(MERGER_F0);
  const vr = (Mt / hOrb) * Math.sin(MERGER_F0);
  const vt = (Mt / hOrb) * (1.0 + Math.cos(MERGER_F0));
  const ovx = vr * Math.cos(MERGER_F0) - vt * Math.sin(MERGER_F0);
  const ovy = vr * Math.sin(MERGER_F0) + vt * Math.cos(MERGER_F0);
  const dh = Math.tan(MERGER_F0 * 0.5);
  const t0 = Math.sqrt((2.0 * rp * rp * rp) / Mt) * (dh + (dh * dh * dh) / 3.0);
  const ek = mEcc * (mEcc <= 1.05 ? ORBIT_BOUND : 1.0);

  const c0 = [(-q / Mt) * ox, (-q / Mt) * oy, 0, (-q / Mt) * ovx * ek, (-q / Mt) * ovy * ek, 0];
  const c1 = [ox / Mt, oy / Mt, 0, (ovx / Mt) * ek, (ovy / Mt) * ek, 0];
  const tl = (tiltDeg * Math.PI) / 180;
  const ctl = Math.cos(tl);
  const stl = Math.sin(tl);
  for (const c of [c0, c1]) {
    for (const o of [0, 3]) {
      const y = c[o + 1]!;
      const z = c[o + 2]!;
      c[o + 1] = y * ctl - z * stl;
      c[o + 2] = y * stl + z * ctl;
    }
  }
  const c0Init = c0.slice();
  const c1Init = c1.slice();

  const stepsChosen = clamp(Math.ceil((mStage - t0) / MERGER_DT), 12, MERGER_MAX_STEPS);
  const stepsFuture = Math.ceil(MERGER_FUTURE_TIME / MERGER_DT);
  const totalSteps = stepsChosen + stepsFuture;
  const fric = Math.max(mFric, ORBIT_FRICTION) * 0.35 * ((q * (1.0 + q)) / 0.96);

  const coreTrackPos = new Float32Array((totalSteps + 1) * 6);
  const satHaloShare = new Float32Array(totalSteps + 1);
  const writeCorePos = (k: number): void => {
    const o = k * 6;
    coreTrackPos[o + 0] = c0[0]!;
    coreTrackPos[o + 1] = c0[1]!;
    coreTrackPos[o + 2] = c0[2]!;
    coreTrackPos[o + 3] = c1[0]!;
    coreTrackPos[o + 4] = c1[1]!;
    coreTrackPos[o + 5] = c1[2]!;
  };

  const kickCores = (dtStep: number): void => {
    const dx = c1[0]! - c0[0]!;
    const dy = c1[1]! - c0[1]!;
    const dz = c1[2]! - c0[2]!;
    const d2 = dx * dx + dy * dy + dz * dz + CORE_SOFT2;
    const inv = 1.0 / (d2 * Math.sqrt(d2));
    let ax0 = dx * inv * q;
    let ay0 = dy * inv * q;
    let az0 = dz * inv * q;
    let ax1 = -dx * inv;
    let ay1 = -dy * inv;
    let az1 = -dz * inv;
    if (fric > 0) {
      const dvx = c1[3]! - c0[3]!;
      const dvy = c1[4]! - c0[4]!;
      const dvz = c1[5]! - c0[5]!;
      const v2 = dvx * dvx + dvy * dvy + dvz * dvz;
      const v02 = FRICTION_V0SQ * Mt;
      const w = fric * Math.exp(-Math.sqrt(d2) / 1.5) * ((2.0 * v02) / (v2 + v02));
      ax0 += (w * dvx * q) / Mt;
      ay0 += (w * dvy * q) / Mt;
      az0 += (w * dvz * q) / Mt;
      ax1 -= w * dvx * (1.0 / Mt);
      ay1 -= w * dvy * (1.0 / Mt);
      az1 -= w * dvz * (1.0 / Mt);
    }
    c0[3]! += ax0 * dtStep;
    c0[4]! += ay0 * dtStep;
    c0[5]! += az0 * dtStep;
    c1[3]! += ax1 * dtStep;
    c1[4]! += ay1 * dtStep;
    c1[5]! += az1 * dtStep;
  };

  writeCorePos(0);
  kickCores(MERGER_DT * 0.5);
  for (let st = 0; st < totalSteps; st++) {
    c0[0]! += c0[3]! * MERGER_DT;
    c0[1]! += c0[4]! * MERGER_DT;
    c0[2]! += c0[5]! * MERGER_DT;
    c1[0]! += c1[3]! * MERGER_DT;
    c1[1]! += c1[4]! * MERGER_DT;
    c1[2]! += c1[5]! * MERGER_DT;
    writeCorePos(st + 1);
    kickCores(st === totalSteps - 1 ? MERGER_DT * 0.5 : MERGER_DT);
  }

  // Penarrubia+08 stepwise satellite dark-halo stripping at each pericentre passage
  let nPeri = 0;
  const sepAt = (k: number): number => {
    const o = k * 6;
    return Math.hypot(
      coreTrackPos[o + 3]! - coreTrackPos[o + 0]!,
      coreTrackPos[o + 4]! - coreTrackPos[o + 1]!,
      coreTrackPos[o + 5]! - coreTrackPos[o + 2]!,
    );
  };
  for (let k = 0; k <= totalSteps; k++) {
    if (k >= 2 && sepAt(k - 1) < sepAt(k - 2) && sepAt(k - 1) <= sepAt(k)) {
      nPeri++;
    }
    satHaloShare[k] = q < MINOR_RATIO
      ? (1.0 + SAT_HALO_EXCESS * Math.pow(0.5, nPeri)) / (1.0 + SAT_HALO_EXCESS)
      : 1.0;
  }

  // 2. Build Galaxy Initial Conditions frames
  const makeGalFrame = (gIdx: 0 | 1): MergerGalFrame => {
    const M = gIdx === 0 ? 1.0 : q;
    const az = randF32(seed, STREAM_PHOTO_VARIATION, 900 + gIdx, 0) * Math.PI * 2.0;
    const pitch = -(0.28 + 0.34 * randF32(seed, STREAM_PHOTO_VARIATION, 900 + gIdx, 1));
    const fr = discFrame(gIdx === 0 ? spin1 : spin2, az);
    const excess = gIdx === 1 && q < MINOR_RATIO ? 1.0 + SAT_HALO_EXCESS : 1.0;
    const litScale = (1.0 / Math.sqrt(Math.max(M, 1e-3))) * excess;
    return {
      type: gIdx === 0 ? ty1 : ty2,
      mass: M,
      soft: Math.max(0.22 * Math.sqrt(M), 0.52 * Math.sqrt(M)),
      rd: 0.37 * Math.sqrt(M),
      rmax: 2.25 * Math.sqrt(M),
      arms: gIdx === 0 ? arms1 : arms2,
      pitch,
      bar: gIdx === 0 ? bar1 : bar2,
      halo: MERGER_HALO_FLAT * litScale,
      haloOut: MERGER_HALO_FLAT,
      haloRc2: MERGER_HALO_RC2 * Math.max(M, 1e-3),
      n: fr.n,
      e1: fr.e1,
      e2: fr.e2,
    };
  };
  const gals: [MergerGalFrame, MergerGalFrame] = [makeGalFrame(0), makeGalFrame(1)];

  // 3. Initialise KDK test tracers (stars + dissipative gas/dust)
  const nTracers = 3600;
  const n0 = Math.round(nTracers / (1.0 + Math.sqrt(q)));
  const xs = new Float32Array(nTracers * 3);
  const vs = new Float32Array(nTracers * 3);
  const r0Arr = new Float32Array(nTracers);
  const rInitArr = new Float32Array(nTracers);
  const roleArr = new Uint8Array(nTracers);

  for (let i = 0; i < nTracers; i++) {
    const gIdx: 0 | 1 = i < n0 ? 0 : 1;
    const G = gals[gIdx];
    const cInit = gIdx === 0 ? c0Init : c1Init;
    const u = (ch: number): number => randF32(seed, STREAM_PHOTO_VARIATION, 2000 + i, ch);
    const o = i * 3;

    if (G.type === 'elliptical' || u(0) < (G.type === 'lenticular' ? 0.42 : spiralBulgeFraction)) {
      // Spheroid / bulge star
      const u0 = Math.sqrt(Math.min(u(1), 0.965));
      const rSph = Math.min(G.rmax * 0.78, (0.42 * G.rd * u0) / Math.max(1.0 - u0, 0.02) + 0.02);
      const uz = 2.0 * u(2) - 1.0;
      const ph = u(3) * Math.PI * 2.0;
      const sq = Math.sqrt(Math.max(1.0 - uz * uz, 0.0));
      const vc = circularSpeed(G, rSph);
      const gvx = boxMullerF32(u(4), u(5));
      const gvy = boxMullerF32(u(6), u(7));
      const gvz = boxMullerF32(u(8), u(9));
      xs[o + 0] = cInit[0]! + rSph * sq * Math.cos(ph);
      xs[o + 1] = cInit[1]! + rSph * sq * Math.sin(ph);
      xs[o + 2] = cInit[2]! + rSph * uz * 0.78;
      vs[o + 0] = cInit[3]! + gvx * vc * 0.52;
      vs[o + 1] = cInit[4]! + gvy * vc * 0.52;
      vs[o + 2] = cInit[5]! + gvz * vc * 0.48;
      r0Arr[i] = rSph / Math.max(G.rd, 0.05);
      rInitArr[i] = Math.max(rSph, 0.12);
      roleArr[i] = 0;
      continue;
    }

    // Exponential disc + crisp spiral arms / bar + gas fraction
    const uR1 = Math.max(u(1), 1e-6);
    const uR2 = Math.max(u(2), 1e-6);
    let R = clamp(-G.rd * Math.log(uR1 * uR2) * 0.58, 0.04, G.rmax);
    let th = u(3) * Math.PI * 2.0;
    const isGas = G.type === 'spiral' && u(12) < 0.28;
    let isArm = false;

    if (G.type === 'spiral' && G.arms > 0 && (isGas || u(4) < 0.72)) {
      const armK = Math.floor(u(5) * G.arms);
      const gScat = boxMullerF32(u(6), u(7));
      th =
        Math.log(Math.max(R, 0.08) / 0.1) / G.pitch +
        (2.0 * Math.PI * armK) / G.arms +
        gScat * (isGas ? 0.11 : 0.17);
      isArm = true;
    }
    if (G.bar && R < G.rd * 1.55 && u(8) < 0.34) {
      const bx = (u(9) * 2.0 - 1.0) * G.rd * 1.45;
      R = Math.max(0.04, Math.abs(bx));
      th = (bx < 0 ? Math.PI : 0) + boxMullerF32(u(10), u(11)) * 0.11;
      isArm = true;
    }

    const vc = circularSpeed(G, R);
    const ct = Math.cos(th);
    const st = Math.sin(th);
    const thick = (G.type === 'lenticular' ? 0.065 : isGas ? 0.022 : 0.045) * Math.sqrt(G.mass);
    const zz = boxMullerF32(u(13), u(14)) * thick;
    const warm = isGas ? 0.06 : MERGER_WARM_LIT;
    const wr = warm * vc * boxMullerF32(u(15), u(16));
    const wt = warm * 0.7 * vc * boxMullerF32(u(17), u(18));

    for (let a = 0; a < 3; a++) {
      const e1 = G.e1[a]!;
      const e2 = G.e2[a]!;
      const nn = G.n[a]!;
      const radDir = ct * e1 + st * e2;
      const tanDir = -st * e1 + ct * e2;
      xs[o + a] = cInit[a]! + R * radDir + zz * nn;
      vs[o + a] = cInit[3 + a]! + (vc + wt) * tanDir + wr * radDir;
    }
    r0Arr[i] = R / Math.max(G.rd, 0.05);
    rInitArr[i] = Math.max(R, 0.12);
    roleArr[i] = isGas ? 3 : isArm ? 2 : 1;
  }

  // 4. Snapshot schedule (~48 chosen + ~36 future snapshots => ~1.9 MB per cached merger!)
  const everyChosen = Math.max(1, Math.floor(stepsChosen / 44));
  const everyFuture = Math.max(1, Math.floor(stepsFuture / 34));
  const snapSteps: number[] = [0];
  for (let st = 1; st < stepsChosen; st++) {
    if (st % everyChosen === 0) snapSteps.push(st);
  }
  snapSteps.push(stepsChosen);
  const nSnapsChosen = snapSteps.length;
  for (let st = stepsChosen + 1; st < totalSteps; st++) {
    if ((st - stepsChosen) % everyFuture === 0) snapSteps.push(st);
  }
  snapSteps.push(totalSteps);
  const nSnapsTotal = snapSteps.length;
  const nSnapsFuture = nSnapsTotal - nSnapsChosen;

  const coreSnaps = new Float32Array(nSnapsTotal * 6);
  const posSnaps = new Float32Array(nSnapsTotal * nTracers * 3);
  const tanSnaps = new Float32Array(nSnapsTotal * nTracers * 3);

  const a0sq = gals[0].soft * gals[0].soft;
  const a1sq = gals[1].soft * gals[1].soft;
  const m0Core = gals[0].mass;
  const m1Core = gals[1].mass;
  const h0 = gals[0].halo * gals[0].mass;
  const h1Self = gals[1].halo * gals[1].mass;
  const h1Out = gals[1].haloOut * gals[1].mass;
  const hrc2a = gals[0].haloRc2;
  const hrc2b = gals[1].haloRc2;

  const recordSnap = (snapIdx: number, stepK: number): void => {
    const co = stepK * 6;
    coreSnaps.set(coreTrackPos.subarray(co, co + 6), snapIdx * 6);
    const c0x = coreTrackPos[co + 0]!;
    const c0y = coreTrackPos[co + 1]!;
    const c0z = coreTrackPos[co + 2]!;
    const c1x = coreTrackPos[co + 3]!;
    const c1y = coreTrackPos[co + 4]!;
    const c1z = coreTrackPos[co + 5]!;
    const cPrevK = Math.max(0, stepK - 1) * 6;
    const invDt = stepK > 0 ? 1.0 / MERGER_DT : 0.0;
    const vc0x = (c0x - coreTrackPos[cPrevK + 0]!) * invDt;
    const vc0y = (c0y - coreTrackPos[cPrevK + 1]!) * invDt;
    const vc0z = (c0z - coreTrackPos[cPrevK + 2]!) * invDt;
    const vc1x = (c1x - coreTrackPos[cPrevK + 3]!) * invDt;
    const vc1y = (c1y - coreTrackPos[cPrevK + 4]!) * invDt;
    const vc1z = (c1z - coreTrackPos[cPrevK + 5]!) * invDt;

    const po = snapIdx * nTracers * 3;
    posSnaps.set(xs, po);
    for (let i = 0; i < nTracers; i++) {
      const o = i * 3;
      const isG1 = i >= n0;
      const dvx = vs[o + 0]! - (isG1 ? vc1x : vc0x);
      const dvy = vs[o + 1]! - (isG1 ? vc1y : vc0y);
      const dvz = vs[o + 2]! - (isG1 ? vc1z : vc0z);
      const vn = Math.max(Math.hypot(dvx, dvy, dvz), 1e-6);
      tanSnaps[po + o + 0] = dvx / vn;
      tanSnaps[po + o + 1] = dvy / vn;
      tanSnaps[po + o + 2] = dvz / vn;
    }
  };

  const kickTracers = (stepK: number, hStep: number): void => {
    const co = stepK * 6;
    const c0x = coreTrackPos[co + 0]!;
    const c0y = coreTrackPos[co + 1]!;
    const c0z = coreTrackPos[co + 2]!;
    const c1x = coreTrackPos[co + 3]!;
    const c1y = coreTrackPos[co + 4]!;
    const c1z = coreTrackPos[co + 5]!;
    const wSat = satHaloShare[stepK]!;

    const prevCo = Math.max(0, stepK - 1) * 6;
    const invDt = stepK > 0 ? 1.0 / MERGER_DT : 0.0;

    for (let i = 0; i < nTracers; i++) {
      const o = i * 3;
      const x = xs[o + 0]!;
      const y = xs[o + 1]!;
      const z = xs[o + 2]!;

      const d0x = c0x - x;
      const d0y = c0y - y;
      const d0z = c0z - z;
      const r02 = d0x * d0x + d0y * d0y + d0z * d0z;
      const q0 = r02 + a0sq;
      const i0 = m0Core / (q0 * Math.sqrt(q0)) + h0 / (r02 + hrc2a);

      const d1x = c1x - x;
      const d1y = c1y - y;
      const d1z = c1z - z;
      const r12 = d1x * d1x + d1y * d1y + d1z * d1z;
      const q1 = r12 + a1sq;
      const own1 = i >= n0;
      const h1Eff = (own1 ? h1Self : h1Out) * wSat;
      const i1 = m1Core / (q1 * Math.sqrt(q1)) + h1Eff / (r12 + (own1 ? hrc2b : hrc2a));

      let vx = vs[o + 0]! + (d0x * i0 + d1x * i1) * hStep;
      let vy = vs[o + 1]! + (d0y * i0 + d1y * i1) * hStep;
      let vz = vs[o + 2]! + (d0z * i0 + d1z * i1) * hStep;

      // Dissipative ISM gas relaxation (Rosse ADR 0098) drives shock dust lanes & nuclear inflows!
      if (roleArr[i] === 3 && stepK > 0) {
        const nearer1 = r12 < r02;
        const G = nearer1 ? gals[1] : gals[0];
        const cx = nearer1 ? c1x : c0x;
        const cy = nearer1 ? c1y : c0y;
        const cz = nearer1 ? c1z : c0z;
        const pcx = coreTrackPos[prevCo + (nearer1 ? 3 : 0)]!;
        const pcy = coreTrackPos[prevCo + (nearer1 ? 4 : 1)]!;
        const pcz = coreTrackPos[prevCo + (nearer1 ? 5 : 2)]!;
        const dx = x - cx;
        const dy = y - cy;
        const dz = z - cz;
        const dn = dx * G.n[0] + dy * G.n[1] + dz * G.n[2];
        const px = dx - dn * G.n[0];
        const py = dy - dn * G.n[1];
        const pz = dz - dn * G.n[2];
        const rInPlane = Math.hypot(px, py, pz);
        if (rInPlane > 0.025 && rInPlane < G.rmax * 1.55) {
          const tFade = clamp((rInPlane - G.rmax) / (0.6 * G.rmax), 0.0, 1.0);
          const wRelax = 1.0 - tFade * tFade * (3.0 - 2.0 * tFade);
          const vc = circularSpeed(G, rInPlane, nearer1 ? wSat : 1.0);
          const ux = px / rInPlane;
          const uy = py / rInPlane;
          const uz = pz / rInPlane;
          const tx = G.n[1] * uz - G.n[2] * uy;
          const ty = G.n[2] * ux - G.n[0] * uz;
          const tz = G.n[0] * uy - G.n[1] * ux;
          const aRelax = hStep * ((MERGER_GAS_RELAX * wRelax * vc) / rInPlane);
          const invDen = 1.0 / (1.0 + aRelax);
          const vtx = (cx - pcx) * invDt + vc * tx;
          const vty = (cy - pcy) * invDt + vc * ty;
          const vtz = (cz - pcz) * invDt + vc * tz;
          vx = (vx + aRelax * vtx) * invDen;
          vy = (vy + aRelax * vty) * invDen;
          vz = (vz + aRelax * vtz) * invDen;
        }
      }

      vs[o + 0] = vx;
      vs[o + 1] = vy;
      vs[o + 2] = vz;
    }
  };

  let snapPtr = 0;
  if (snapSteps[snapPtr] === 0) {
    recordSnap(snapPtr++, 0);
  }
  kickTracers(0, MERGER_DT * 0.5);
  for (let st = 0; st < totalSteps; st++) {
    for (let j = 0; j < nTracers * 3; j++) {
      xs[j] = xs[j]! + vs[j]! * MERGER_DT;
    }
    const nextSt = st + 1;
    kickTracers(nextSt, nextSt === totalSteps ? MERGER_DT * 0.5 : MERGER_DT);
    if (snapPtr < snapSteps.length && snapSteps[snapPtr] === nextSt) {
      recordSnap(snapPtr++, nextSt);
    }
  }

  // Compute stable framing centre and scale at the chosen moment so the pair fits cleanly in h_R units
  const chosenSnap = nSnapsChosen - 1;
  const coChosen = chosenSnap * 6;
  const midX = 0.5 * (coreSnaps[coChosen + 0]! + coreSnaps[coChosen + 3]!);
  const midY = 0.5 * (coreSnaps[coChosen + 1]! + coreSnaps[coChosen + 4]!);
  const midZ = 0.5 * (coreSnaps[coChosen + 2]! + coreSnaps[coChosen + 5]!);
  const chosenSep = Math.hypot(
    coreSnaps[coChosen + 3]! - coreSnaps[coChosen + 0]!,
    coreSnaps[coChosen + 4]! - coreSnaps[coChosen + 1]!,
    coreSnaps[coChosen + 5]! - coreSnaps[coChosen + 2]!,
  );
  // Scale Rosse simulation units (rd = 0.37) to galaxy h_R units (~1.65x) while keeping wide pairs framed
  const frameScale = clamp(1.85 / Math.max(1.0, 0.32 * chosenSep + 0.65), 0.72, 1.85);

  const sim: CachedMergerSim = {
    nTracers,
    n0,
    nSnapsChosen,
    nSnapsFuture,
    coreSnaps,
    posSnaps,
    tanSnaps,
    r0Arr,
    rInitArr,
    roleArr,
    gals,
    frameCentre: [midX, midY, midZ],
    frameScale,
  };
  if (SIM_CACHE.size >= MAX_CACHE) {
    const oldest = SIM_CACHE.keys().next().value;
    if (oldest !== undefined) SIM_CACHE.delete(oldest);
  }
  SIM_CACHE.set(cacheKey, sim);
  return sim;
}

/**
 * Evaluate the cached KDK dynamical two-galaxy merger at timeline coordinate `params.mTime`
 * (`mTime = 10.0` or `undefined` => preset's exact chosen `mStage`; `0..10` => infall; `10..24` => future coalescence).
 */
export function evaluateDynamicalMerger(p: ProceduralGalaxyParams): EvaluatedMergerState {
  const sim = buildMergerSim(p);
  const mTime = p.mTime ?? MERGER_DEFAULT_MTIME;
  const n1 = sim.nSnapsChosen;
  const n2 = sim.nSnapsFuture;

  let s0 = n1 - 1;
  let s1 = n1 - 1;
  let alpha = 0.0;
  if (mTime < MERGER_DEFAULT_MTIME - 1e-3 && n1 > 1) {
    const f = clamp(mTime / MERGER_DEFAULT_MTIME, 0.0, 1.0) * (n1 - 1);
    s0 = Math.floor(f);
    s1 = Math.min(n1 - 1, s0 + 1);
    alpha = f - s0;
  } else if (mTime > MERGER_DEFAULT_MTIME + 1e-3 && n2 > 0) {
    const f =
      clamp((mTime - MERGER_DEFAULT_MTIME) / (MERGER_MAX_MTIME - MERGER_DEFAULT_MTIME), 0.0, 1.0) *
      n2;
    const base = n1 - 1 + Math.floor(f);
    s0 = Math.min(n1 + n2 - 1, base);
    s1 = Math.min(n1 + n2 - 1, s0 + 1);
    alpha = f - Math.floor(f);
  }

  const b0 = 1.0 - alpha;
  const sc = sim.frameScale;
  const fcx = sim.frameCentre[0];
  const fcy = sim.frameCentre[1];
  const fcz = sim.frameCentre[2];

  const co0 = s0 * 6;
  const co1 = s1 * 6;
  const c0: [number, number, number] = [
    ((sim.coreSnaps[co0 + 0]! * b0 + sim.coreSnaps[co1 + 0]! * alpha) - fcx) * sc,
    ((sim.coreSnaps[co0 + 1]! * b0 + sim.coreSnaps[co1 + 1]! * alpha) - fcy) * sc,
    ((sim.coreSnaps[co0 + 2]! * b0 + sim.coreSnaps[co1 + 2]! * alpha) - fcz) * sc,
  ];
  const c1: [number, number, number] = [
    ((sim.coreSnaps[co0 + 3]! * b0 + sim.coreSnaps[co1 + 3]! * alpha) - fcx) * sc,
    ((sim.coreSnaps[co0 + 4]! * b0 + sim.coreSnaps[co1 + 4]! * alpha) - fcy) * sc,
    ((sim.coreSnaps[co0 + 5]! * b0 + sim.coreSnaps[co1 + 5]! * alpha) - fcz) * sc,
  ];
  const sep = Math.hypot(c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]);

  const tracers: MergerTracerSample[] = [];
  const gasTracers: MergerTracerSample[] = [];
  const po0 = s0 * sim.nTracers * 3;
  const po1 = s1 * sim.nTracers * 3;

  for (let i = 0; i < sim.nTracers; i++) {
    const o = i * 3;
    const x = ((sim.posSnaps[po0 + o + 0]! * b0 + sim.posSnaps[po1 + o + 0]! * alpha) - fcx) * sc;
    const y = ((sim.posSnaps[po0 + o + 1]! * b0 + sim.posSnaps[po1 + o + 1]! * alpha) - fcy) * sc;
    const z = ((sim.posSnaps[po0 + o + 2]! * b0 + sim.posSnaps[po1 + o + 2]! * alpha) - fcz) * sc;
    let tx = sim.tanSnaps[po0 + o + 0]! * b0 + sim.tanSnaps[po1 + o + 0]! * alpha;
    let ty = sim.tanSnaps[po0 + o + 1]! * b0 + sim.tanSnaps[po1 + o + 1]! * alpha;
    let tz = sim.tanSnaps[po0 + o + 2]! * b0 + sim.tanSnaps[po1 + o + 2]! * alpha;
    const tn = Math.max(Math.hypot(tx, ty, tz), 1e-6);
    tx /= tn;
    ty /= tn;
    tz /= tn;

    const gal: 0 | 1 = i < sim.n0 ? 0 : 1;
    const core = gal === 0 ? c0 : c1;
    const rCur = Math.hypot(x - core[0], y - core[1], z - core[2]) / Math.max(sc, 1e-4);
    const tidalStretch = rCur / Math.max(sim.rInitArr[i]!, 0.12);
    const role = (sim.roleArr[i] ?? 1) as 0 | 1 | 2 | 3;

    const sample: MergerTracerSample = {
      x,
      y,
      z,
      tx,
      ty,
      tz,
      gal,
      r0Norm: sim.r0Arr[i]!,
      tidalStretch,
      role,
    };
    if (role === 3) {
      gasTracers.push(sample);
    } else {
      tracers.push(sample);
    }
  }

  // Bowed overlap shock curtain centre between colliding gas discs (NGC 4038/4039 overlap zone!)
  const qMass = sim.gals[1].mass;
  const wOverlap = 1.0 / (1.0 + Math.sqrt(qMass));
  const overlapCentre: [number, number, number] = [
    c0[0] * (1.0 - wOverlap) + c1[0] * wOverlap,
    c0[1] * (1.0 - wOverlap) + c1[1] * wOverlap,
    c0[2] * (1.0 - wOverlap) + c1[2] * wOverlap,
  ];
  const hasTwoGasDiscs = sim.gals[0].type !== 'elliptical' && sim.gals[1].type !== 'elliptical';
  const overlapStrength = hasTwoGasDiscs ? Math.exp(-Math.pow(Math.max(sep - 0.55, 0.0) / 1.45, 2)) : 0.0;

  return {
    core0: c0,
    core1: c1,
    sep,
    scaleFactor: sc,
    gals: sim.gals,
    tracers,
    gasTracers,
    overlapCentre,
    overlapStrength,
  };
}
