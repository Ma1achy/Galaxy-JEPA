import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_VARIATION } from '../../rosse-core/streams';
import { boxMullerF32 } from '../subsystems/galaxy-field';
import type { MergerGalaxyType, ProceduralGalaxyParams } from '../types';

const MERGER_DT = 0.028;
const MERGER_MAX_STEPS = 1200;
const MERGER_FUTURE_TIME = 7.8;
const MERGER_F0 = -2.18;
const SAT_HALO_EXCESS = 4.0;
const MINOR_RATIO = 0.34;

/** Structured 2D polar Lagrangian stellar phase-sheet dimensions per disc galaxy. */
const SHEET_NR = 26;
const SHEET_NPHI = 72;
/** Structured collisional dissipative gas rings per gas-bearing disc galaxy. */
const GAS_NR = 10;
const GAS_NPHI = 40;
const GAS_COLL_EVERY = 2;
const HASH_GRID_N = 28;
const HASH_GRID_SPAN = 9.0;

/** Default mTime value corresponding to the preset's exact chosen `mStage`. */
export const MERGER_DEFAULT_MTIME = 10.0;
export const MERGER_MAX_MTIME = 24.0;

export interface MergerGalFrame {
  type: MergerGalaxyType;
  mass: number;
  bulgeFrac: number;
  aBulge: number;
  aDisc: number;
  bDisc: number;
  mHalo: number;
  aHalo: number;
  soft: number;
  rd: number;
  rmax: number;
  arms: number;
  pitch: number;
  bar: boolean;
  spinDeg: number;
  nodeDeg: number;
  cosSpinOrbit: number;
  n: [number, number, number];
  e1: [number, number, number];
  e2: [number, number, number];
}

export interface MergerTracerSample {
  /** World 3D position in h_R units (centred on pair framing centre). */
  x: number;
  y: number;
  z: number;
  /** Local streamline tangent unit vector. */
  tx: number;
  ty: number;
  tz: number;
  /** Local warped 3D sheet normal unit vector. */
  nx: number;
  ny: number;
  nz: number;
  /** Parent galaxy (0 = primary, 1 = secondary). */
  gal: 0 | 1;
  /** Initial galactocentric radius R_0 / r_d. */
  r0Norm: number;
  /** Current distance from parent core / max(R_0, 0.12). */
  tidalStretch: number;
  /** Current distance from parent core / Jacobi tidal radius r_J. */
  jacobiRatio: number;
  /** 0 = bulge/elliptical, 1 = old disc, 2 = spiral arm / bar, 3 = dissipative gas/dust. */
  role: 0 | 1 | 2 | 3;
  /** Local shock compression rate (for gas tracers). */
  shock: number;
  /** Local gas overdensity (for gas tracers / TDG detection). */
  gasDens: number;
  /** True only inside self-gravitating high-gas-density outer Tidal Dwarf Galaxy condensations. */
  isTdg: boolean;
}

export interface MergerGasSample extends MergerTracerSample {
  /** World-space chord length to azimuthal gas-ring neighbour (for filamentary splat stretching). */
  segLen: number;
  /** Next azimuthal neighbour position along gas ring (valid when `segLen <= 0.38 * scaleFactor`). */
  nextX: number;
  nextY: number;
  nextZ: number;
  /** True when bar-torqued dissipation has driven gas into circum-nuclear inflow (`r < 0.24 h_R`). */
  inNuclearInflow: boolean;
}

export interface MergerLagrangianSheet {
  gal: 0 | 1;
  nR: number;
  nPhi: number;
  /** Framed 3D vertex positions `(nR * nPhi * 3)`. */
  pos: Float32Array;
  /** Framed streamline unit tangents `(nR * nPhi * 3)`. */
  tan: Float32Array;
  /** Initial normalized radius `R_0 / r_d` `(nR * nPhi)`. */
  r0Norm: Float32Array;
  /** Initial spiral-arm / bar structural enhancement `[0..1]` `(nR * nPhi)`. */
  armWeight: Float32Array;
  /** Relative surface-mass/luminosity weight per quad `(nR * nPhi)`. */
  quadLumWeight: Float32Array;
  /** Cumulative normalized CDF over `(nR - 1) * nPhi` quads for importance sampling. */
  quadCdf: Float32Array;
  /** Per-vertex tidal stretch `r_cur / R_0` `(nR * nPhi)`. */
  tidalStretch: Float32Array;
  /** Initial reference quad area `(nR - 1) * nPhi` for caustic compression detection. */
  initQuadArea: Float32Array;
}

export interface SampledSheetPoint {
  x: number;
  y: number;
  z: number;
  tx: number;
  ty: number;
  tz: number;
  nx: number;
  ny: number;
  nz: number;
  lenAlong: number;
  lenAcross: number;
  r0Norm: number;
  armWeight: number;
  tidalStretch: number;
  causticBoost: number;
  torn: boolean;
}

export interface EvaluatedMergerState {
  core0: [number, number, number];
  core1: [number, number, number];
  /** Exact unframed centre-of-mass `(M0*c0 + M1*c1)/(M0 + M1)` in simulation coordinates. */
  unframedBarycentre: [number, number, number];
  /** Unit orbital angular momentum vector `L_orb`. */
  orbitNormal: [number, number, number];
  sep: number;
  unframedSep: number;
  scaleFactor: number;
  gals: [MergerGalFrame, MergerGalFrame];
  sheets: MergerLagrangianSheet[];
  tracers: MergerTracerSample[];
  gasTracers: MergerGasSample[];
  overlapCentre: [number, number, number];
  overlapStrength: number;
  /** Physical collisional shock-starburst multiplier (`~1.0` pre-pericentre infall, `3.5..9x` during active collision). */
  shockSfrMultiplier: number;
  periRadii: number[];
  apoRadii: number[];
}

interface GalSheetMeta {
  gal: 0 | 1;
  offset: number;
  nR: number;
  nPhi: number;
  r0Norm: Float32Array;
  rInit: Float32Array;
  armWeight: Float32Array;
  quadLumWeight: Float32Array;
  quadCdf: Float32Array;
  initQuadArea: Float32Array;
}

interface GalGasMeta {
  gal: 0 | 1;
  offset: number;
  nR: number;
  nPhi: number;
  r0Norm: Float32Array;
  rInit: Float32Array;
}

interface CachedMergerSim {
  nTracers: number;
  nStellar: number;
  n0Stellar: number;
  sheetsMeta: GalSheetMeta[];
  gasMeta: GalGasMeta[];
  nSnapsChosen: number;
  nSnapsFuture: number;
  coreSnaps: Float32Array;
  posSnaps: Float32Array;
  tanSnaps: Float32Array;
  gasShockSnaps: Float32Array;
  gasDensSnaps: Float32Array;
  shockMultSnaps: Float32Array;
  r0Arr: Float32Array;
  rInitArr: Float32Array;
  galArr: Uint8Array;
  roleArr: Uint8Array;
  gals: [MergerGalFrame, MergerGalFrame];
  orbitNormal: [number, number, number];
  frameCentre: [number, number, number];
  frameScale: number;
  periRadii: number[];
  apoRadii: number[];
}

const SIM_CACHE = new Map<string, CachedMergerSim>();
const MAX_CACHE = 8;

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(Math.max(x, lo), hi);
}

/**
 * Construct galaxy disc basis `(e1, e2, n)` directly inside the orbital angular-momentum frame
 * `(i_orb, j_orb, L_orb)` so `dot(n, L_orb) === cos(spinDeg)` deterministically across ALL seeds!
 */
function discFrameInOrbitBasis(
  spinDeg: number,
  nodeDeg: number,
  iOrb: [number, number, number],
  jOrb: [number, number, number],
  lOrb: [number, number, number],
): {
  n: [number, number, number];
  e1: [number, number, number];
  e2: [number, number, number];
} {
  const s = (spinDeg * Math.PI) / 180;
  const om = (nodeDeg * Math.PI) / 180;
  const cs = Math.cos(s);
  const ss = Math.sin(s);
  const co = Math.cos(om);
  const so = Math.sin(om);

  // Line of nodes unit vector `e1` in the orbital plane:
  const e1: [number, number, number] = [
    co * iOrb[0] + so * jOrb[0],
    co * iOrb[1] + so * jOrb[1],
    co * iOrb[2] + so * jOrb[2],
  ];
  // Perpendicular vector `p_orb = L_orb x e1` in the orbital plane:
  const px = -so * iOrb[0] + co * jOrb[0];
  const py = -so * iOrb[1] + co * jOrb[1];
  const pz = -so * iOrb[2] + co * jOrb[2];

  // Tilt spin axis `n` away from `L_orb` by `spinDeg` around `e1`:
  let nx = cs * lOrb[0] + ss * px;
  let ny = cs * lOrb[1] + ss * py;
  let nz = cs * lOrb[2] + ss * pz;
  const nl = Math.max(Math.hypot(nx, ny, nz), 1e-8);
  nx /= nl;
  ny /= nl;
  nz /= nl;

  // Right-handed in-disc axis `e2 = n x e1` (so prograde `spinDeg = 0` rotates in the same sense as orbit!):
  let e2x = ny * e1[2] - nz * e1[1];
  let e2y = nz * e1[0] - nx * e1[2];
  let e2z = nx * e1[1] - ny * e1[0];
  const l2 = Math.max(Math.hypot(e2x, e2y, e2z), 1e-8);
  e2x /= l2;
  e2y /= l2;
  e2z /= l2;

  return {
    n: [nx, ny, nz],
    e1,
    e2: [e2x, e2y, e2z],
  };
}

/**
 * Evaluate exact 3-component analytical gravitational acceleration `-grad Phi_g(x - c_g)`
 * (Plummer-Hernquist bulge + 3D flattened Miyamoto-Nagai disc + truncated finite-mass Hernquist DM halo).
 */
function accelFromGalaxy3D(
  g: MergerGalFrame,
  dx: number,
  dy: number,
  dz: number,
  haloShare: number,
  out: [number, number, number],
): void {
  const r2 = dx * dx + dy * dy + dz * dz;
  // 1. Bulge / spheroid component
  const mBulge = g.mass * g.bulgeFrac;
  const qb = r2 + g.aBulge * g.aBulge;
  const invQb = mBulge / (qb * Math.sqrt(qb));
  let ax = -dx * invQb;
  let ay = -dy * invQb;
  let az = -dz * invQb;

  // 2. Flattened 3D Miyamoto-Nagai (1975) disc component (exact vertical restoring force `-dPhi/dz'`)
  const mDisc = g.mass * (1.0 - g.bulgeFrac);
  if (mDisc > 1e-5) {
    const zPrime = dx * g.n[0] + dy * g.n[1] + dz * g.n[2];
    const rx = dx - zPrime * g.n[0];
    const ry = dy - zPrime * g.n[1];
    const rz = dz - zPrime * g.n[2];
    const R2 = rx * rx + ry * ry + rz * rz;
    const zeta = Math.sqrt(zPrime * zPrime + g.bDisc * g.bDisc);
    const bigA = g.aDisc + zeta;
    const denom = R2 + bigA * bigA;
    const invD = mDisc / (denom * Math.sqrt(denom));
    const zFac = (bigA / Math.max(zeta, 1e-5)) * zPrime;
    ax -= invD * (rx + zFac * g.n[0]);
    ay -= invD * (ry + zFac * g.n[1]);
    az -= invD * (rz + zFac * g.n[2]);
  }

  // 3. Finite-mass Hernquist (1990) dark-matter halo: `Phi_h = -M_h / (r + a_h)` -> `F ~ -M_h / r^2` at large r
  const mHaloEff = g.mHalo * haloShare;
  if (mHaloEff > 1e-5) {
    const rEff = Math.sqrt(r2 + g.soft * g.soft * 0.25);
    const rPlusA = rEff + g.aHalo;
    const invH = mHaloEff / (rEff * rPlusA * rPlusA);
    ax -= dx * invH;
    ay -= dy * invH;
    az -= dz * invH;
  }

  out[0] = ax;
  out[1] = ay;
  out[2] = az;
}

/** Exact midplane circular speed `v_c(R) = sqrt(R * |a_R(R, z'=0)|)` matching `accelFromGalaxy3D` to machine precision. */
function circularSpeed3D(g: MergerGalFrame, r: number, haloShare = 1.0): number {
  const rSafe = Math.max(r, 0.015);
  const dx = rSafe * g.e1[0];
  const dy = rSafe * g.e1[1];
  const dz = rSafe * g.e1[2];
  const acc: [number, number, number] = [0, 0, 0];
  accelFromGalaxy3D(g, dx, dy, dz, haloShare, acc);
  const aRad = -(acc[0] * g.e1[0] + acc[1] * g.e1[1] + acc[2] * g.e1[2]);
  return Math.sqrt(Math.max(rSafe * aRad, 1e-6));
}

/** Local Hernquist dark-halo + baryon density `rho(r)` for Chandrasekhar (1943) dynamical friction. */
function localHaloBaryonDensity(g: MergerGalFrame, r: number, haloShare: number): number {
  const rs = Math.sqrt(r * r + g.soft * g.soft);
  const ah = g.aHalo;
  const ab = Math.max(g.aDisc, g.aBulge);
  const rhoHalo = ((g.mHalo * haloShare) * ah) / (2.0 * Math.PI * rs * Math.pow(rs + ah, 3));
  const rhoBar = (g.mass * ab) / (2.0 * Math.PI * rs * Math.pow(rs + ab, 3));
  return rhoHalo + rhoBar;
}

function erfApprox(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1.0 / (1.0 + 0.3275911 * ax);
  const y =
    1.0 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return s * y;
}

export function isDynamicalMergerEnabled(p: ProceduralGalaxyParams): boolean {
  return Boolean(p.mergerActive);
}

/**
 * Sample a continuous point `(u, v) in [0, 1)^2` on quad `(ir, iphi)` of a deformed 2D polar Lagrangian
 * stellar phase sheet, returning exact warped 3D sheet position, tangents, surface normal, caustic compression,
 * and automatic streamline-ribbon fallback if a quad tears across an orbital bifurcation!
 */
export function sampleMergerLagrangianSheet(
  sheet: MergerLagrangianSheet,
  quadIdx: number,
  u: number,
  v: number,
  scaleFactor: number,
): SampledSheetPoint {
  const nR = sheet.nR;
  const nPhi = sheet.nPhi;
  const nQuadsR = Math.max(1, nR - 1);
  const qSafe = ((quadIdx % (nQuadsR * nPhi)) + nQuadsR * nPhi) % (nQuadsR * nPhi);
  const ir = Math.floor(qSafe / nPhi);
  const ip = qSafe - ir * nPhi;
  const ipNext = (ip + 1) % nPhi;

  const i00 = ir * nPhi + ip;
  const i10 = (ir + 1) * nPhi + ip;
  const i01 = ir * nPhi + ipNext;
  const i11 = (ir + 1) * nPhi + ipNext;

  const p = sheet.pos;
  const o00 = i00 * 3;
  const o10 = i10 * 3;
  const o01 = i01 * 3;
  const o11 = i11 * 3;

  const x00 = p[o00]!, y00 = p[o00 + 1]!, z00 = p[o00 + 2]!;
  const x10 = p[o10]!, y10 = p[o10 + 1]!, z10 = p[o10 + 2]!;
  const x01 = p[o01]!, y01 = p[o01 + 1]!, z01 = p[o01 + 2]!;
  const x11 = p[o11]!, y11 = p[o11 + 1]!, z11 = p[o11 + 2]!;

  // Edge lengths along radial (`u`) and azimuthal (`v`) mesh directions
  const dRx = x10 - x00, dRy = y10 - y00, dRz = z10 - z00;
  const dPx = x01 - x00, dPy = y01 - y00, dPz = z01 - z00;
  const dDiagX = x11 - x00, dDiagY = y11 - y00, dDiagZ = z11 - z00;
  const lenR = Math.hypot(dRx, dRy, dRz);
  const lenP = Math.hypot(dPx, dPy, dPz);
  const lenDiag = Math.hypot(dDiagX, dDiagY, dDiagZ);

  // Stretched outer tidal sheets naturally expand 3-5x from initial vertex spacing without tearing;
  // only true orbital-bifurcation core-crossing jumps (`> 1.95 * scaleFactor`) count as a sheet tear!
  const tearLimit = 1.95 * scaleFactor;
  const azimOnlyOk = lenP <= tearLimit * 1.25;
  const fullQuadOk = lenR <= tearLimit && lenP <= tearLimit && lenDiag <= tearLimit * 1.48;

  const b00 = (1.0 - u) * (1.0 - v);
  const b10 = u * (1.0 - v);
  const b01 = (1.0 - u) * v;
  const b11 = u * v;

  const r0Norm =
    sheet.r0Norm[i00]! * b00 +
    sheet.r0Norm[i10]! * b10 +
    sheet.r0Norm[i01]! * b01 +
    sheet.r0Norm[i11]! * b11;
  const armWeight =
    sheet.armWeight[i00]! * b00 +
    sheet.armWeight[i10]! * b10 +
    sheet.armWeight[i01]! * b01 +
    sheet.armWeight[i11]! * b11;
  const stretch =
    sheet.tidalStretch[i00]! * b00 +
    sheet.tidalStretch[i10]! * b10 +
    sheet.tidalStretch[i01]! * b01 +
    sheet.tidalStretch[i11]! * b11;

  if (fullQuadOk) {
    const x = x00 * b00 + x10 * b10 + x01 * b01 + x11 * b11;
    const y = y00 * b00 + y10 * b10 + y01 * b01 + y11 * b11;
    const z = z00 * b00 + z10 * b10 + z01 * b01 + z11 * b11;

    // Local bilinear Jacobian vectors `e_u = dx/du` (radial), `e_v = dx/dv` (azimuthal streamline)
    const eux = (1.0 - v) * (x10 - x00) + v * (x11 - x01);
    const euy = (1.0 - v) * (y10 - y00) + v * (y11 - y01);
    const euz = (1.0 - v) * (z10 - z00) + v * (z11 - z01);

    const evx = (1.0 - u) * (x01 - x00) + u * (x11 - x10);
    const evy = (1.0 - u) * (y01 - y00) + u * (y11 - y10);
    const evz = (1.0 - u) * (z01 - z00) + u * (z11 - z10);

    const lU = Math.hypot(eux, euy, euz);
    const lV = Math.hypot(evx, evy, evz);

    // Cross product `e_u x e_v` -> true warped 3D Lagrangian sheet normal + instantaneous area Jacobian!
    let cnx = euy * evz - euz * evy;
    let cny = euz * evx - eux * evz;
    let cnz = eux * evy - euy * evx;
    const areaCur = Math.hypot(cnx, cny, cnz);
    if (areaCur > 1e-6) {
      cnx /= areaCur;
      cny /= areaCur;
      cnz /= areaCur;
    } else {
      cnx = 0;
      cny = 0;
      cnz = 1;
    }

    // Align major axis `t` along the longer stretched principal edge of the quad
    const alongV = lV >= lU;
    let tx = alongV ? evx : eux;
    let ty = alongV ? evy : euy;
    let tz = alongV ? evz : euz;
    const tl = Math.max(Math.hypot(tx, ty, tz), 1e-6);
    tx /= tl;
    ty /= tl;
    tz /= tl;

    const a0 = Math.max(sheet.initQuadArea[qSafe]! * scaleFactor * scaleFactor, 1e-5);
    // Turning-point phase-wrap caustic compression (`areaCur < a0` at shell/loop folds!)
    const causticBoost = clamp(Math.pow(a0 / Math.max(areaCur, a0 * 0.20), 0.32), 0.88, 1.75);

    return {
      x,
      y,
      z,
      tx,
      ty,
      tz,
      nx: cnx,
      ny: cny,
      nz: cnz,
      lenAlong: Math.max(lV, lU),
      lenAcross: Math.min(lV, lU),
      r0Norm,
      armWeight,
      tidalStretch: stretch,
      causticBoost,
      torn: false,
    };
  }

  if (azimOnlyOk) {
    // Radial ring sheared across bifurcation, but azimuthal ring ribbon `(i00 -> i01)` is intact!
    const x = x00 + v * dPx;
    const y = y00 + v * dPy;
    const z = z00 + v * dPz;
    const invP = 1.0 / Math.max(lenP, 1e-6);
    const tx = dPx * invP;
    const ty = dPy * invP;
    const tz = dPz * invP;
    return {
      x,
      y,
      z,
      tx,
      ty,
      tz,
      nx: -ty,
      ny: tx,
      nz: 0.25,
      lenAlong: lenP,
      lenAcross: Math.max(0.28 * lenP, 0.095 * scaleFactor),
      r0Norm: sheet.r0Norm[i00]!,
      armWeight: sheet.armWeight[i00]!,
      tidalStretch: sheet.tidalStretch[i00]!,
      causticBoost: 0.92,
      torn: false,
    };
  }

  // Fully torn outlier quad: anchor thin streamline ribbon on nearest corner (never a wide floating potato blob!)
  const pick = u < 0.5 ? (v < 0.5 ? i00 : i01) : v < 0.5 ? i10 : i11;
  const po = pick * 3;
  const tx = sheet.tan[po]!;
  const ty = sheet.tan[po + 1]!;
  const tz = sheet.tan[po + 2]!;
  const seg = 0.075 * scaleFactor;
  const sAlong = (v - 0.5) * seg;
  return {
    x: p[po]! + tx * sAlong,
    y: p[po + 1]! + ty * sAlong,
    z: p[po + 2]! + tz * sAlong,
    tx,
    ty,
    tz,
    nx: -ty,
    ny: tx,
    nz: 0.25,
    lenAlong: seg,
    lenAcross: 0.018 * scaleFactor,
    r0Norm: sheet.r0Norm[pick]!,
    armWeight: sheet.armWeight[pick]!,
    tidalStretch: sheet.tidalStretch[pick]!,
    causticBoost: 0.55,
    torn: true,
  };
}

function buildMergerSim(p: ProceduralGalaxyParams): CachedMergerSim {
  const seed = p.seed >>> 0;
  const q = clamp(p.mergerMassRatio ?? 0.75, 0.08, 1.0);
  const rp = clamp(p.mPeri ?? 0.95, 0.32, 3.2);
  const mStage = clamp(p.mStage ?? 2.4, -2.5, 16.0);
  const spin1 = p.mSpin1 ?? 25;
  const spin2 = p.mSpin2 ?? 55;
  const node1 = p.mNode1Deg ?? -28;
  const node2 = p.mNode2Deg ?? 152;
  const tiltDeg = p.mTilt ?? 22;
  const mEcc = clamp(p.mEcc ?? 1.0, 0.55, 1.45);
  const mFric = clamp(p.mFriction ?? 0.45, 0.0, 1.5);
  const ty1: MergerGalaxyType = p.mType1 ?? (p.bulge > 0.8 && p.arms === 0 ? 'elliptical' : 'spiral');
  const ty2: MergerGalaxyType = p.mType2 ?? ty1;
  const arms1 = Math.max(0, Math.round(p.mArms1 ?? (ty1 === 'spiral' ? Math.max(p.arms, 2) : 0)));
  const arms2 = Math.max(0, Math.round(p.mArms2 ?? (ty2 === 'spiral' ? 2 : 0)));
  const bar1 = (p.mBar1 ?? p.bar) > 0.35;
  const bar2 = (p.mBar2 ?? 0) > 0.35;
  const bulgeParam = clamp(p.bulge ?? 0.24, 0.02, 0.95);

  // Cache the inputs actually used by the simulation. Quantizing the key
  // alone can return a different trajectory depending on evaluation order.
  const cacheKey = JSON.stringify([
    seed,
    q,
    rp,
    mStage,
    spin1,
    spin2,
    node1,
    node2,
    tiltDeg,
    mEcc,
    mFric,
    ty1,
    ty2,
    arms1,
    arms2,
    bar1 ? 1 : 0,
    bar2 ? 1 : 0,
    bulgeParam,
  ]);
  const hit = SIM_CACHE.get(cacheKey);
  if (hit) {
    SIM_CACHE.delete(cacheKey);
    SIM_CACHE.set(cacheKey, hit);
    return hit;
  }

  // 1. Orbital plane basis `(iOrb, jOrb, lOrb)` rotated by `tiltDeg` around world X-axis:
  const tl = (tiltDeg * Math.PI) / 180;
  const ctl = Math.cos(tl);
  const stl = Math.sin(tl);
  const iOrb: [number, number, number] = [1.0, 0.0, 0.0];
  const jOrb: [number, number, number] = [0.0, ctl, stl];
  const lOrb: [number, number, number] = [0.0, -stl, ctl];

  // 2. Build Self-Consistent 3-Component Galaxy Frames (Bulge + 3D Miyamoto-Nagai Disc + Hernquist DM Halo)
  const makeGalFrame = (gIdx: 0 | 1): MergerGalFrame => {
    const M = gIdx === 0 ? 1.0 : q;
    const ty = gIdx === 0 ? ty1 : ty2;
    const spDeg = gIdx === 0 ? spin1 : spin2;
    const ndDeg = gIdx === 0 ? node1 : node2;
    const fr = discFrameInOrbitBasis(spDeg, ndDeg, iOrb, jOrb, lOrb);
    const cosSpin =
      fr.n[0] * lOrb[0] + fr.n[1] * lOrb[1] + fr.n[2] * lOrb[2];
    // Shen et al. (2003) / IllustrisTNG observed size-mass scaling `R_d ~ M^0.33` (satellites have lower surface density
    // `Sigma ~ M / R_d^2 ~ M^0.34` and realistic Roche/Jacobi tidal stripping susceptibility!):
    const sizeScale = Math.pow(M, 0.33);
    const rd = 0.37 * sizeScale;
    const bulgeFrac =
      ty === 'elliptical'
        ? 0.92
        : ty === 'lenticular'
          ? 0.48
          : clamp(0.18 + 0.34 * bulgeParam, 0.16, 0.46);
    const pitchSign = -1.0; // trailing spiral in right-handed `(e1, e2, n)` disc rotation
    const pitchMag = 0.27 + 0.14 * randF32(seed, STREAM_PHOTO_VARIATION, 900 + gIdx, 1);

    return {
      type: ty,
      mass: M,
      bulgeFrac,
      aBulge: (ty === 'elliptical' ? 0.44 : 0.21) * rd,
      aDisc: 0.78 * rd,
      bDisc: (ty === 'lenticular' ? 0.18 : 0.115) * rd,
      mHalo: 3.15 * M,
      aHalo: 2.85 * rd,
      soft: 0.15 * sizeScale,
      rd,
      rmax: 2.35 * sizeScale,
      arms: gIdx === 0 ? arms1 : arms2,
      pitch: pitchSign * pitchMag,
      bar: gIdx === 0 ? bar1 : bar2,
      spinDeg: spDeg,
      nodeDeg: ndDeg,
      cosSpinOrbit: cosSpin,
      n: fr.n,
      e1: fr.e1,
      e2: fr.e2,
    };
  };
  const gals: [MergerGalFrame, MergerGalFrame] = [makeGalFrame(0), makeGalFrame(1)];

  // 3. Exact Conservative Convolved Two-Halo Pair Potential `Psi_rel(r)` & `(E_rel, L_rel)` Initial Conditions
  //    Guarantees exact Newton-3rd-law symmetry (`M0*c0 + M1*c1 = 0`), exact target pericentre `r_min = rp` when
  //    `mFriction = 0`, and 100% gravitationally bound orbits for every mass ratio `q in [0.08, 1.0]` and `mEcc <= 1.05`!
  const mBulgePair = gals[0].mass * gals[0].bulgeFrac + gals[1].mass * gals[1].bulgeFrac;
  const aBulgePair = Math.hypot(gals[0].aBulge, gals[1].aBulge);
  const mDiscPair =
    gals[0].mass * (1.0 - gals[0].bulgeFrac) + gals[1].mass * (1.0 - gals[1].bulgeFrac);
  const aDiscPair = Math.hypot(
    gals[0].aDisc + gals[0].bDisc,
    gals[1].aDisc + gals[1].bDisc,
  );
  const mHaloPair = gals[0].mHalo + gals[1].mHalo;
  const aHaloPair = Math.hypot(gals[0].aHalo, gals[1].aHalo);
  const sHaloPair = 0.5 * Math.hypot(gals[0].soft, gals[1].soft);

  const pairPotential = (r: number): number => {
    const phiB = mBulgePair / Math.hypot(r, aBulgePair);
    const phiD = mDiscPair / Math.hypot(r, aDiscPair);
    const rEff = Math.hypot(r, sHaloPair);
    const phiH = mHaloPair / (rEff + aHaloPair);
    return phiB + phiD + phiH;
  };
  const pairRadialAccelMag = (r: number): number => {
    const qb = r * r + aBulgePair * aBulgePair;
    const qd = r * r + aDiscPair * aDiscPair;
    const rEff = Math.hypot(r, sHaloPair);
    const rPlusA = rEff + aHaloPair;
    return (
      r *
      (mBulgePair / (qb * Math.sqrt(qb)) +
        mDiscPair / (qd * Math.sqrt(qd)) +
        mHaloPair / (rEff * rPlusA * rPlusA))
    );
  };

  const vc2Peri = rp * pairRadialAccelMag(rp);
  const vEsc2Peri = 2.0 * pairPotential(rp);
  // Map `mEcc in [0.55, 1.45]` smoothly: `mEcc <= 1.05` is strictly bound (`E_rel < 0`), `mEcc > 1.25` is hyperbolic:
  const fEcc =
    mEcc <= 1.05
      ? clamp(0.16 + 0.54 * Math.pow((mEcc - 0.5) / 0.55, 1.35), 0.14, 0.72)
      : clamp(0.72 + 0.65 * (mEcc - 1.05), 0.72, 1.15);
  const vp2 = vc2Peri + fEcc * Math.max(vEsc2Peri - vc2Peri, 0.0);
  const vp = Math.sqrt(Math.max(vp2, 1e-6));
  const hOrb = rp * vp;
  const eRel = 0.5 * vp2 - pairPotential(rp);

  // Solve free turning-point apocentre `r_apo` (when bound) so initial radius `rr0` is strictly inside `[1.8*rp, 0.86*r_apo]`:
  let rr0Target = (2.0 * rp) / (1.0 + Math.cos(MERGER_F0));
  if (eRel < -1e-5) {
    let lo = rp * 1.05;
    let hi = Math.max(rr0Target * 2.5, 24.0);
    for (let it = 0; it < 28; it++) {
      const mid = 0.5 * (lo + hi);
      const vRad2Mid = 2.0 * (eRel + pairPotential(mid)) - (hOrb * hOrb) / (mid * mid);
      if (vRad2Mid > 0.0) lo = mid;
      else hi = mid;
    }
    rr0Target = Math.min(rr0Target, Math.max(rp * 1.75, 0.86 * lo));
  }
  const rr0 = rr0Target;
  const vTot2Init = Math.max(2.0 * (eRel + pairPotential(rr0)), (hOrb * hOrb) / (rr0 * rr0) * 1.04);
  const vtInit = hOrb / rr0;
  const vrInit = -Math.sqrt(Math.max(vTot2Init - vtInit * vtInit, 1e-6));

  const ox = rr0 * Math.cos(MERGER_F0);
  const oy = rr0 * Math.sin(MERGER_F0);
  // Note: `MERGER_F0 < 0` on inbound branch; radial unit vector `(cos F0, sin F0)`, tangential `(-sin F0, cos F0)` (CCW `+L_orb`):
  const ovx = vrInit * Math.cos(MERGER_F0) - vtInit * Math.sin(MERGER_F0);
  const ovy = vrInit * Math.sin(MERGER_F0) + vtInit * Math.cos(MERGER_F0);
  // Calibrated infall time `t0` from `rr0` to 1st pericentre `rp`:
  const vRadAvg = Math.max(0.58 * Math.abs(vrInit) + 0.32 * vp, 0.25);
  const t0 = (rr0 - rp) / vRadAvg;

  const MtBary = gals[0].mass + gals[1].mass;
  const muPair = (gals[0].mass * gals[1].mass) / MtBary;
  const w0 = -gals[1].mass / MtBary;
  const w1 = gals[0].mass / MtBary;

  // Place initial core state in the tilted orbital plane (`x*iOrb + y*jOrb`) with exact zero total momentum:
  const c0 = [
    w0 * (ox * iOrb[0] + oy * jOrb[0]),
    w0 * (ox * iOrb[1] + oy * jOrb[1]),
    w0 * (ox * iOrb[2] + oy * jOrb[2]),
    w0 * (ovx * iOrb[0] + ovy * jOrb[0]),
    w0 * (ovx * iOrb[1] + ovy * jOrb[1]),
    w0 * (ovx * iOrb[2] + ovy * jOrb[2]),
  ];
  const c1 = [
    w1 * (ox * iOrb[0] + oy * jOrb[0]),
    w1 * (ox * iOrb[1] + oy * jOrb[1]),
    w1 * (ox * iOrb[2] + oy * jOrb[2]),
    w1 * (ovx * iOrb[0] + ovy * jOrb[0]),
    w1 * (ovx * iOrb[1] + ovy * jOrb[1]),
    w1 * (ovx * iOrb[2] + ovy * jOrb[2]),
  ];
  const c0Init = c0.slice();
  const c1Init = c1.slice();

  const stepsChosen = clamp(Math.ceil((mStage + t0) / MERGER_DT), 12, MERGER_MAX_STEPS - 280);
  const stepsFuture = Math.min(Math.ceil(MERGER_FUTURE_TIME / MERGER_DT), MERGER_MAX_STEPS - stepsChosen);
  const totalSteps = stepsChosen + stepsFuture;

  const coreTrackPos = new Float32Array((totalSteps + 1) * 6);
  const coreTrackAcc = new Float32Array((totalSteps + 1) * 6);
  const satHaloShare = new Float32Array(totalSteps + 1);
  let curSatShare = 1.0;
  let nPeri = 0;
  let firstPeriStep = totalSteps + 1;
  const periRadii: number[] = [];
  const apoRadii: number[] = [];
  let prevSep2 = Infinity;
  let prevSep1 = Math.hypot(c1[0]! - c0[0]!, c1[1]! - c0[1]!, c1[2]! - c0[2]!);

  const writeCorePos = (k: number): void => {
    const o = k * 6;
    coreTrackPos[o + 0] = c0[0]!;
    coreTrackPos[o + 1] = c0[1]!;
    coreTrackPos[o + 2] = c0[2]!;
    coreTrackPos[o + 3] = c1[0]!;
    coreTrackPos[o + 4] = c1[1]!;
    coreTrackPos[o + 5] = c1[2]!;
    satHaloShare[k] = curSatShare;
  };

  /**
   * Momentum-conserving (`M0 * dv0 + M1 * dv1 === 0`) convolved 3-component core-core gravity
   * + Chandrasekhar (1943) dynamical friction against overlapping dark-matter & baryonic halos!
   */
  const kickCores = (stepK: number, dtStep: number): void => {
    const dx = c1[0]! - c0[0]!;
    const dy = c1[1]! - c0[1]!;
    const dz = c1[2]! - c0[2]!;
    const r = Math.hypot(dx, dy, dz);
    const invR = r > 1e-7 ? 1.0 / r : 0.0;
    const fRad = -muPair * pairRadialAccelMag(r) * invR;

    // Exact Newton-3rd-law conservative pair force `F_1 = -F_0` (`M_0*c_0 + M_1*c_1` conserved to <1e-7!):
    let fx1 = fRad * dx;
    let fy1 = fRad * dy;
    let fz1 = fRad * dz;

    if (mFric > 1e-5) {
      const dvx = c1[3]! - c0[3]!;
      const dvy = c1[4]! - c0[4]!;
      const dvz = c1[5]! - c0[5]!;
      const vRel2 = dvx * dvx + dvy * dvy + dvz * dvz;
      const vRel = Math.sqrt(vRel2);
      if (vRel > 1e-6) {
        const rho0 = localHaloBaryonDensity(gals[0], r, 1.0);
        const rho1 = localHaloBaryonDensity(gals[1], r, curSatShare);
        const vc0 = circularSpeed3D(gals[0], Math.max(r, 0.2));
        const vc1 = circularSpeed3D(gals[1], Math.max(r, 0.2), curSatShare);
        const sigEff = Math.max(0.7071 * Math.hypot(vc0, vc1) * 0.75, 0.22);
        const xMax = vRel / (1.41421356 * sigEff);
        const fChand = Math.max(
          erfApprox(xMax) - 1.12837917 * xMax * Math.exp(-xMax * xMax),
          0.02,
        );
        const lnLambda = Math.log(1.0 + r / Math.max(0.30 * gals[0].rd, 0.08));
        // Calibrated Chandrasekhar dynamical friction (`4*pi*G^2`, G=1 in sim units):
        // gently brakes 1st apocentre (`r_apo,2 ~ 0.42 r_apo,1`) while preserving crisp 1st-pericentre spin-orbit tails!
        const mEff1 = gals[1].mass * (1.0 + 0.55 * curSatShare);
        const mEff0 = gals[0].mass * 1.55;
        const dragCoeff =
          4.0 *
          Math.PI *
          mFric *
          0.38 *
          lnLambda *
          (mEff1 * mEff1 * rho0 + mEff0 * mEff0 * rho1 * (q * q)) *
          (fChand / Math.pow(vRel2 + 0.28, 1.5));
        // Add sub-core gaseous/stellar violent-relaxation damping ONLY after 1st pericentre when nuclei overlap (`r < 0.42 r_d`)
        const coreMergeDamp =
          nPeri >= 1 && r < 0.42 * gals[0].rd
            ? mFric * 1.45 * gals[1].mass * (1.0 - r / (0.42 * gals[0].rd))
            : 0.0;
        const totDrag = Math.min(dragCoeff + coreMergeDamp, (0.65 * gals[1].mass) / Math.max(dtStep, 1e-4));
        fx1 -= totDrag * dvx;
        fy1 -= totDrag * dvy;
        fz1 -= totDrag * dvz;
      }
    }

    const invM0 = 1.0 / gals[0].mass;
    const invM1 = 1.0 / gals[1].mass;
    const ao = stepK * 6;
    coreTrackAcc[ao + 0] = -fx1 * invM0;
    coreTrackAcc[ao + 1] = -fy1 * invM0;
    coreTrackAcc[ao + 2] = -fz1 * invM0;
    coreTrackAcc[ao + 3] = fx1 * invM1;
    coreTrackAcc[ao + 4] = fy1 * invM1;
    coreTrackAcc[ao + 5] = fz1 * invM1;
    c0[3]! -= fx1 * invM0 * dtStep;
    c0[4]! -= fy1 * invM0 * dtStep;
    c0[5]! -= fz1 * invM0 * dtStep;
    c1[3]! += fx1 * invM1 * dtStep;
    c1[4]! += fy1 * invM1 * dtStep;
    c1[5]! += fz1 * invM1 * dtStep;
  };

  writeCorePos(0);
  kickCores(0, MERGER_DT * 0.5);
  for (let st = 0; st < totalSteps; st++) {
    c0[0]! += c0[3]! * MERGER_DT;
    c0[1]! += c0[4]! * MERGER_DT;
    c0[2]! += c0[5]! * MERGER_DT;
    c1[0]! += c1[3]! * MERGER_DT;
    c1[1]! += c1[4]! * MERGER_DT;
    c1[2]! += c1[5]! * MERGER_DT;

    const curSep = Math.hypot(c1[0]! - c0[0]!, c1[1]! - c0[1]!, c1[2]! - c0[2]!);
    if (st >= 2 && prevSep1 > 0.12) {
      if (prevSep1 < prevSep2 && prevSep1 <= curSep) {
        if (nPeri === 0) firstPeriStep = st;
        nPeri++;
        periRadii.push(prevSep1);
        curSatShare =
          q < MINOR_RATIO
            ? (1.0 + SAT_HALO_EXCESS * Math.pow(0.45, nPeri)) / (1.0 + SAT_HALO_EXCESS)
            : Math.max(0.45, Math.pow(0.76, nPeri));
      } else if (prevSep1 > prevSep2 && prevSep1 >= curSep && nPeri >= 1) {
        apoRadii.push(prevSep1);
      }
    }
    prevSep2 = prevSep1;
    prevSep1 = curSep;

    writeCorePos(st + 1);
    kickCores(st + 1, st === totalSteps - 1 ? MERGER_DT * 0.5 : MERGER_DT);
  }

  // 4. Initialise Structured 2D Polar Lagrangian Stellar Sheets + Structured Collisional Gas Clouds
  const sheetsMeta: GalSheetMeta[] = [];
  const gasMeta: GalGasMeta[] = [];
  let cursor = 0;

  for (let gIdx = 0 as 0 | 1; gIdx <= 1; gIdx = (gIdx + 1) as 0 | 1) {
    const G = gals[gIdx];
    if (G.type !== 'elliptical') {
      const nVerts = SHEET_NR * SHEET_NPHI;
      const nQuads = (SHEET_NR - 1) * SHEET_NPHI;
      sheetsMeta.push({
        gal: gIdx,
        offset: cursor,
        nR: SHEET_NR,
        nPhi: SHEET_NPHI,
        r0Norm: new Float32Array(nVerts),
        rInit: new Float32Array(nVerts),
        armWeight: new Float32Array(nVerts),
        quadLumWeight: new Float32Array(nQuads),
        quadCdf: new Float32Array(nQuads),
        initQuadArea: new Float32Array(nQuads),
      });
      cursor += nVerts;
    }
  }
  const n0Stellar = sheetsMeta.length > 0 && sheetsMeta[0]!.gal === 0 ? SHEET_NR * SHEET_NPHI : 0;
  const nStellar = cursor;

  for (let gIdx = 0 as 0 | 1; gIdx <= 1; gIdx = (gIdx + 1) as 0 | 1) {
    const G = gals[gIdx];
    if (G.type === 'spiral') {
      const nGasG = GAS_NR * GAS_NPHI;
      gasMeta.push({
        gal: gIdx,
        offset: cursor,
        nR: GAS_NR,
        nPhi: GAS_NPHI,
        r0Norm: new Float32Array(nGasG),
        rInit: new Float32Array(nGasG),
      });
      cursor += nGasG;
    }
  }

  // Fallback for dry elliptical-elliptical mergers (`nStellar == 0`): 512 smooth tidal-envelope tracers
  const dryEllipFallback = nStellar === 0 ? 512 : 0;
  cursor += dryEllipFallback;
  const nTracers = cursor;

  const xs = new Float32Array(nTracers * 3);
  const vs = new Float32Array(nTracers * 3);
  const r0Arr = new Float32Array(nTracers);
  const rInitArr = new Float32Array(nTracers);
  const galArr = new Uint8Array(nTracers);
  const roleArr = new Uint8Array(nTracers);

  // Populate structured 2D polar Lagrangian stellar sheets
  for (const sm of sheetsMeta) {
    const G = gals[sm.gal];
    const cInit = sm.gal === 0 ? c0Init : c1Init;
    const rMin = 0.06 * G.rd;
    const rMax = G.rmax * 1.04;

    for (let ir = 0; ir < sm.nR; ir++) {
      // Non-linear radial spacing: fine resolution in inner spiral/bar disc + extended outer tidal-tail reach!
      const fr = ir / Math.max(sm.nR - 1, 1);
      const R = rMin + (rMax - rMin) * (0.34 * fr + 0.66 * Math.pow(fr, 1.55));
      const vc = circularSpeed3D(G, R, 1.0);
      const thick = (G.type === 'lenticular' ? 0.036 : 0.018) * Math.sqrt(G.mass);

      for (let ip = 0; ip < sm.nPhi; ip++) {
        const idx = sm.offset + ir * sm.nPhi + ip;
        const o = idx * 3;
        const thBase = (2.0 * Math.PI * ip) / sm.nPhi;
        const uJit = (ch: number): number => randF32(seed, STREAM_PHOTO_VARIATION, 4000 + idx, ch);

        // Compute initial logarithmic spiral-arm + bar overdensity weight on the structured mesh
        let armW = 0.0;
        if (G.type === 'spiral' && G.arms > 0) {
          const spPhase = G.arms * (thBase - Math.log(Math.max(R / (0.28 * G.rd), 0.12)) / G.pitch);
          const ridge = Math.pow(Math.max(0.5 + 0.5 * Math.cos(spPhase), 0.0), 2.3);
          const envArm = Math.min(1.0, R / (0.42 * G.rd)) * Math.exp(-Math.max(R - 1.55 * G.rd, 0.0) / G.rd);
          armW = Math.max(armW, ridge * envArm);
        }
        if (G.bar && R < 1.35 * G.rd) {
          const barWave = Math.pow(Math.cos(thBase), 4.0) * (1.0 - R / (1.4 * G.rd));
          armW = Math.max(armW, 0.85 * barWave);
        }

        // Slightly concentrate mesh azimuth toward spiral ridges so arms start razor-crisp
        let th = thBase;
        if (G.type === 'spiral' && G.arms > 0) {
          const spPhase = G.arms * (thBase - Math.log(Math.max(R / (0.28 * G.rd), 0.12)) / G.pitch);
          th -= (0.16 / G.arms) * Math.sin(spPhase);
        }

        const ct = Math.cos(th);
        const st = Math.sin(th);
        const zz = (uJit(0) - 0.5) * 2.0 * thick;
        // Cold stellar disc (`warm = 0.022`) keeps spiral arms & Toomre tidal sheets coherent and razor-sharp!
        const wr = 0.022 * vc * (uJit(1) - 0.5) * 2.0;
        const wt = 0.016 * vc * (uJit(2) - 0.5) * 2.0;

        for (let a = 0; a < 3; a++) {
          const radDir = ct * G.e1[a]! + st * G.e2[a]!;
          const tanDir = -st * G.e1[a]! + ct * G.e2[a]!;
          xs[o + a] = cInit[a]! + R * radDir + zz * G.n[a]!;
          vs[o + a] = cInit[3 + a]! + (vc + wt) * tanDir + wr * radDir;
        }

        const rNorm = R / Math.max(G.rd, 0.05);
        sm.r0Norm[ir * sm.nPhi + ip] = rNorm;
        sm.rInit[ir * sm.nPhi + ip] = Math.max(R, 0.08);
        sm.armWeight[ir * sm.nPhi + ip] = armW;

        r0Arr[idx] = rNorm;
        rInitArr[idx] = Math.max(R, 0.08);
        galArr[idx] = sm.gal;
        roleArr[idx] = armW > 0.36 ? 2 : 1;
      }
    }

    // Precompute initial quad surface areas & exponential-disc + spiral-arm luminosity CDF
    let cdfSum = 0.0;
    for (let ir = 0; ir < sm.nR - 1; ir++) {
      for (let ip = 0; ip < sm.nPhi; ip++) {
        const ipNext = (ip + 1) % sm.nPhi;
        const qIdx = ir * sm.nPhi + ip;
        const i00 = sm.offset + ir * sm.nPhi + ip;
        const i10 = sm.offset + (ir + 1) * sm.nPhi + ip;
        const i01 = sm.offset + ir * sm.nPhi + ipNext;

        const ux = xs[i10 * 3]! - xs[i00 * 3]!;
        const uy = xs[i10 * 3 + 1]! - xs[i00 * 3 + 1]!;
        const uz = xs[i10 * 3 + 2]! - xs[i00 * 3 + 2]!;
        const vx = xs[i01 * 3]! - xs[i00 * 3]!;
        const vy = xs[i01 * 3 + 1]! - xs[i00 * 3 + 1]!;
        const vz = xs[i01 * 3 + 2]! - xs[i00 * 3 + 2]!;
        const area0 = Math.max(
          Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx),
          1e-5,
        );
        sm.initQuadArea[qIdx] = area0;

        const rMid = 0.5 * (sm.r0Norm[ir * sm.nPhi + ip]! + sm.r0Norm[(ir + 1) * sm.nPhi + ip]!);
        const armMid =
          0.5 * (sm.armWeight[ir * sm.nPhi + ip]! + sm.armWeight[ir * sm.nPhi + ipNext]!);
        // Freeman exponential disc surface brightness `exp(-R / r_d)` * physical quad area `dA_0` * spiral arm boost
        const surfBright = Math.exp(-rMid * 0.92) * (0.62 + 0.95 * armMid);
        const wQuad = area0 * surfBright;
        sm.quadLumWeight[qIdx] = wQuad;
        cdfSum += wQuad;
        sm.quadCdf[qIdx] = cdfSum;
      }
    }
    const invCdf = 1.0 / Math.max(cdfSum, 1e-12);
    for (let qIdx = 0; qIdx < sm.quadCdf.length; qIdx++) {
      sm.quadCdf[qIdx] = sm.quadCdf[qIdx]! * invCdf;
    }
  }

  // Populate structured collisional dissipative gas rings (`role = 3`)
  for (const gm of gasMeta) {
    const G = gals[gm.gal];
    const cInit = gm.gal === 0 ? c0Init : c1Init;
    const rMinG = 0.08 * G.rd;
    const rMaxG = G.rmax * 1.12; // Extended HI + molecular gas disc fuels gas-rich tidal tails & TDGs!

    for (let ir = 0; ir < gm.nR; ir++) {
      const fr = (ir + 0.35) / gm.nR;
      const R = rMinG + (rMaxG - rMinG) * (0.38 * fr + 0.62 * Math.pow(fr, 1.35));
      const vc = circularSpeed3D(G, R, 1.0);
      const thickG = 0.011 * Math.sqrt(G.mass);

      for (let ip = 0; ip < gm.nPhi; ip++) {
        const localIdx = ir * gm.nPhi + ip;
        const idx = gm.offset + localIdx;
        const o = idx * 3;
        let th = (2.0 * Math.PI * ip) / gm.nPhi;
        if (G.arms > 0) {
          const spPhase = G.arms * (th - Math.log(Math.max(R / (0.28 * G.rd), 0.12)) / G.pitch);
          th -= (0.22 / G.arms) * Math.sin(spPhase);
        }
        const ct = Math.cos(th);
        const st = Math.sin(th);
        const uJit = (ch: number): number => randF32(seed, STREAM_PHOTO_VARIATION, 12000 + idx, ch);
        const zz = (uJit(0) - 0.5) * 2.0 * thickG;

        for (let a = 0; a < 3; a++) {
          const radDir = ct * G.e1[a]! + st * G.e2[a]!;
          const tanDir = -st * G.e1[a]! + ct * G.e2[a]!;
          xs[o + a] = cInit[a]! + R * radDir + zz * G.n[a]!;
          vs[o + a] = cInit[3 + a]! + vc * tanDir;
        }
        const rNorm = R / Math.max(G.rd, 0.05);
        gm.r0Norm[localIdx] = rNorm;
        gm.rInit[localIdx] = Math.max(R, 0.08);
        r0Arr[idx] = rNorm;
        rInitArr[idx] = Math.max(R, 0.08);
        galArr[idx] = gm.gal;
        roleArr[idx] = 3;
      }
    }
  }

  // Dry elliptical fallback tracers (`role = 0`, used only when both progenitors are pure ellipticals)
  if (dryEllipFallback > 0) {
    const nHalf = dryEllipFallback >> 1;
    for (let k = 0; k < dryEllipFallback; k++) {
      const gIdx: 0 | 1 = k < nHalf ? 0 : 1;
      const G = gals[gIdx];
      const cInit = gIdx === 0 ? c0Init : c1Init;
      const idx = nStellar + k;
      const o = idx * 3;
      const u = (ch: number): number => randF32(seed, STREAM_PHOTO_VARIATION, 18000 + k, ch);
      const rSph = G.rd * (0.25 + 1.85 * Math.pow(u(0), 1.3));
      const uz = 2.0 * u(1) - 1.0;
      const ph = 2.0 * Math.PI * u(2);
      const sq = Math.sqrt(Math.max(1.0 - uz * uz, 0.0));
      const vc = circularSpeed3D(G, rSph);
      xs[o + 0] = cInit[0]! + rSph * sq * Math.cos(ph);
      xs[o + 1] = cInit[1]! + rSph * sq * Math.sin(ph);
      xs[o + 2] = cInit[2]! + rSph * uz * 0.82;
      vs[o + 0] = cInit[3]! + boxMullerF32(u(3), u(4)) * vc * 0.42;
      vs[o + 1] = cInit[4]! + boxMullerF32(u(5), u(6)) * vc * 0.42;
      vs[o + 2] = cInit[5]! + boxMullerF32(u(7), u(8)) * vc * 0.38;
      r0Arr[idx] = rSph / Math.max(G.rd, 0.05);
      rInitArr[idx] = Math.max(rSph, 0.12);
      galArr[idx] = gIdx;
      roleArr[idx] = 0;
    }
  }

  // 5. Snapshot Buffers & Fast Flat-Array 3D Spatial-Hash Collisional Gas + Tail Self-Gravity Integrator
  const nGasTotal = gasMeta.reduce((s, gm) => s + gm.nR * gm.nPhi, 0);
  const gasStart = nStellar;
  const gasShock = new Float32Array(Math.max(nGasTotal, 1));
  const gasDens = new Float32Array(Math.max(nGasTotal, 1));
  let curShockSfrMult = 1.0;

  const everyChosen = Math.max(1, Math.floor(stepsChosen / 46));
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
  const gasShockSnaps = new Float32Array(nSnapsTotal * Math.max(nGasTotal, 1));
  const gasDensSnaps = new Float32Array(nSnapsTotal * Math.max(nGasTotal, 1));
  const shockMultSnaps = new Float32Array(nSnapsTotal);

  // Zero-allocation 3D spatial hash for sticky-particle gas shocks & outer-tail TDG self-gravity
  const nCells = HASH_GRID_N * HASH_GRID_N * HASH_GRID_N;
  const cellHead = new Int32Array(nCells);
  const nextGas = new Int32Array(Math.max(nGasTotal, 1));
  const cellMass = new Float32Array(nCells);
  const cellComX = new Float32Array(nCells);
  const cellComY = new Float32Array(nCells);
  const cellComZ = new Float32Array(nCells);

  const runCollisionalGasAndTailSelfGravity = (stepK: number, dtColl: number): void => {
    if (nGasTotal <= 0) return;
    const co = stepK * 6;
    const c0x = coreTrackPos[co + 0]!, c0y = coreTrackPos[co + 1]!, c0z = coreTrackPos[co + 2]!;
    const c1x = coreTrackPos[co + 3]!, c1y = coreTrackPos[co + 4]!, c1z = coreTrackPos[co + 5]!;
    const pairSep = Math.hypot(c1x - c0x, c1y - c0y, c1z - c0z);
    // Causal tidal interaction gate: zero intra-disc shear dissipation during distant pre-pericentre infall!
    const tidalActive = stepK >= firstPeriStep || pairSep < 1.85 * (gals[0].rd + gals[1].rd) * 1.35;
    const midBx = 0.5 * (c0x + c1x);
    const midBy = 0.5 * (c0y + c1y);
    const midBz = 0.5 * (c0z + c1z);

    cellHead.fill(-1);
    cellMass.fill(0);
    cellComX.fill(0);
    cellComY.fill(0);
    cellComZ.fill(0);

    const invCell = HASH_GRID_N / (2.0 * HASH_GRID_SPAN);
    const hColl = 0.22;
    const hColl2 = hColl * hColl;

    // Decay shock starburst tracer on ~35 Myr exponential cooling/OB-lifetime clock
    const decay = Math.exp(-dtColl / 0.88);
    for (let g = 0; g < nGasTotal; g++) {
      gasShock[g] = gasShock[g]! * decay;
      gasDens[g] = 1.0;

      const idx = gasStart + g;
      const o = idx * 3;
      const gx = Math.floor((xs[o]! - midBx + HASH_GRID_SPAN) * invCell);
      const gy = Math.floor((xs[o + 1]! - midBy + HASH_GRID_SPAN) * invCell);
      const gz = Math.floor((xs[o + 2]! - midBz + HASH_GRID_SPAN) * invCell);
      if (gx >= 0 && gx < HASH_GRID_N && gy >= 0 && gy < HASH_GRID_N && gz >= 0 && gz < HASH_GRID_N) {
        const cid = (gz * HASH_GRID_N + gy) * HASH_GRID_N + gx;
        nextGas[g] = cellHead[cid]!;
        cellHead[cid] = g;
        const mG = galArr[idx] === 0 ? 1.0 : q;
        cellMass[cid] = cellMass[cid]! + mG;
        cellComX[cid] = cellComX[cid]! + mG * xs[o]!;
        cellComY[cid] = cellComY[cid]! + mG * xs[o + 1]!;
        cellComZ[cid] = cellComZ[cid]! + mG * xs[o + 2]!;
      } else {
        nextGas[g] = -1;
      }
    }

    let stepShockEnergy = 0.0;
    let nuclearGasCount = 0;

    // Pairwise momentum-conserving sticky-particle gas shock dissipation + local gas density + TDG self-gravity
    for (let g = 0; g < nGasTotal; g++) {
      const idxI = gasStart + g;
      const oi = idxI * 3;
      const xi = xs[oi]!, yi = xs[oi + 1]!, zi = xs[oi + 2]!;
      const galI = galArr[idxI]!;
      const mI = galI === 0 ? 1.0 : q;

      const dCoreI =
        galI === 0
          ? Math.hypot(xi - c0x, yi - c0y, zi - c0z)
          : Math.hypot(xi - c1x, yi - c1y, zi - c1z);
      if (dCoreI < 0.24 * gals[galI]!.rd) {
        nuclearGasCount++;
      }

      const gx = Math.floor((xi - midBx + HASH_GRID_SPAN) * invCell);
      const gy = Math.floor((yi - midBy + HASH_GRID_SPAN) * invCell);
      const gz = Math.floor((zi - midBz + HASH_GRID_SPAN) * invCell);
      if (gx < 1 || gx >= HASH_GRID_N - 1 || gy < 1 || gy >= HASH_GRID_N - 1 || gz < 1 || gz >= HASH_GRID_N - 1) {
        continue;
      }

      let localNeighbors = 0.0;
      let sgAx = 0.0, sgAy = 0.0, sgAz = 0.0;
      const isOuterTail = dCoreI > 1.35 * gals[galI]!.rd;

      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const cid = ((gz + dz) * HASH_GRID_N + (gy + dy)) * HASH_GRID_N + (gx + dx);
            const cM = cellMass[cid]!;
            if (isOuterTail && cM > 2.5 * mI) {
              // Coarse-cell gas self-gravity condenses stretched prograde tidal tails into bound TDG knots!
              const cmx = cellComX[cid]! / cM - xi;
              const cmy = cellComY[cid]! / cM - yi;
              const cmz = cellComZ[cid]! / cM - zi;
              const d2c = cmx * cmx + cmy * cmy + cmz * cmz + 0.025;
              const fSg = (0.0042 * cM) / (d2c * Math.sqrt(d2c));
              sgAx += cmx * fSg;
              sgAy += cmy * fSg;
              sgAz += cmz * fSg;
            }

            let h = cellHead[cid]!;
            let guard = 0;
            while (h >= 0 && guard < 18) {
              guard++;
              if (h > g) {
                const idxJ = gasStart + h;
                const oj = idxJ * 3;
                const rx = xs[oj]! - xi;
                const ry = xs[oj + 1]! - yi;
                const rz = xs[oj + 2]! - zi;
                const r2 = rx * rx + ry * ry + rz * rz;
                if (r2 < hColl2 && r2 > 1e-8) {
                  const rDist = Math.sqrt(r2);
                  const wKern = 1.0 - rDist / hColl;
                  localNeighbors += wKern;
                  gasDens[h] = gasDens[h]! + wKern;

                  const ux = rx / rDist;
                  const uy = ry / rDist;
                  const uz = rz / rDist;
                  const dvx = vs[oj]! - vs[oi]!;
                  const dvy = vs[oj + 1]! - vs[oi + 1]!;
                  const dvz = vs[oj + 2]! - vs[oi + 2]!;
                  const vNorm = dvx * ux + dvy * uy + dvz * uz;

                  // Converging supersonic gas clouds (`vNorm < -v_sound`) shock & dissipate relative normal kinetic energy!
                  const galJ = galArr[idxJ]!;
                  const interGal = galI !== galJ;
                  if (!interGal && !tidalActive) {
                    h = nextGas[h]!;
                    continue;
                  }
                  const vSound = interGal ? 0.045 : 0.24;
                  if (vNorm < -vSound) {
                    const mJ = galJ === 0 ? 1.0 : q;
                    const invMtot = 1.0 / (mI + mJ);
                    const eta = (interGal ? 0.72 : 0.42) * wKern;
                    const dvDiss = eta * (vNorm + vSound); // negative
                    vs[oi]! += mJ * invMtot * dvDiss * ux;
                    vs[oi + 1]! += mJ * invMtot * dvDiss * uy;
                    vs[oi + 2]! += mJ * invMtot * dvDiss * uz;
                    vs[oj]! -= mI * invMtot * dvDiss * ux;
                    vs[oj + 1]! -= mI * invMtot * dvDiss * uy;
                    vs[oj + 2]! -= mI * invMtot * dvDiss * uz;

                    const eShock = 0.5 * (vNorm * vNorm) * wKern * (interGal ? 3.2 : 1.1);
                    gasShock[g] = gasShock[g]! + eShock;
                    gasShock[h] = gasShock[h]! + eShock;
                    stepShockEnergy += eShock;
                  }
                }
              }
              h = nextGas[h]!;
            }
          }
        }
      }

      gasDens[g] = gasDens[g]! + localNeighbors;
      if (isOuterTail) {
        vs[oi]! += sgAx * dtColl;
        vs[oi + 1]! += sgAy * dtColl;
        vs[oi + 2]! += sgAz * dtColl;
      }
    }

    const meanShock = stepShockEnergy / Math.max(nGasTotal * 0.06, 1.0);
    const nucFrac = tidalActive ? nuclearGasCount / Math.max(nGasTotal, 1) : 0.0;
    const instMult = 1.0 + 4.8 * Math.min(meanShock, 2.2) + 6.5 * Math.max(nucFrac - 0.065, 0.0);
    curShockSfrMult = tidalActive ? curShockSfrMult * 0.80 + instMult * 0.20 : 1.0;
  };

  const recordSnap = (snapIdx: number, stepK: number): void => {
    const co = stepK * 6;
    coreSnaps.set(coreTrackPos.subarray(co, co + 6), snapIdx * 6);
    const c0x = coreTrackPos[co + 0]!, c0y = coreTrackPos[co + 1]!, c0z = coreTrackPos[co + 2]!;
    const c1x = coreTrackPos[co + 3]!, c1y = coreTrackPos[co + 4]!, c1z = coreTrackPos[co + 5]!;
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
      const isG1 = galArr[i] === 1;
      const dvx = vs[o + 0]! - (isG1 ? vc1x : vc0x);
      const dvy = vs[o + 1]! - (isG1 ? vc1y : vc0y);
      const dvz = vs[o + 2]! - (isG1 ? vc1z : vc0z);
      const vn = Math.max(Math.hypot(dvx, dvy, dvz), 1e-6);
      tanSnaps[po + o + 0] = dvx / vn;
      tanSnaps[po + o + 1] = dvy / vn;
      tanSnaps[po + o + 2] = dvz / vn;
    }

    const go = snapIdx * Math.max(nGasTotal, 1);
    gasShockSnaps.set(gasShock, go);
    gasDensSnaps.set(gasDens, go);
    shockMultSnaps[snapIdx] = curShockSfrMult;
  };

  const a0Out: [number, number, number] = [0, 0, 0];
  const a1Out: [number, number, number] = [0, 0, 0];

  const kickTracers = (stepK: number, hStep: number): void => {
    const co = stepK * 6;
    const c0x = coreTrackPos[co + 0]!, c0y = coreTrackPos[co + 1]!, c0z = coreTrackPos[co + 2]!;
    const c1x = coreTrackPos[co + 3]!, c1y = coreTrackPos[co + 4]!, c1z = coreTrackPos[co + 5]!;
    const wSat = satHaloShare[stepK]!;

    // Exact Toomre & Toomre (1972) host-core indirect tidal consistency:
    // Guarantees `d^2x/dt^2 === d^2c_g/dt^2` at `x = c_g` (eliminating fictitious core-sloshing when Chandrasekhar
    // friction brakes the halos!), smoothly handing off (`1 / (1 + (r / 1.35 r_max)^4)`) to pure inertial gravity in outer tails!
    accelFromGalaxy3D(gals[1], c0x - c1x, c0y - c1y, c0z - c1z, wSat, a0Out);
    accelFromGalaxy3D(gals[0], c1x - c0x, c1y - c0y, c1z - c0z, 1.0, a1Out);
    const ind0x = coreTrackAcc[co + 0]! - a0Out[0];
    const ind0y = coreTrackAcc[co + 1]! - a0Out[1];
    const ind0z = coreTrackAcc[co + 2]! - a0Out[2];
    const ind1x = coreTrackAcc[co + 3]! - a1Out[0];
    const ind1y = coreTrackAcc[co + 4]! - a1Out[1];
    const ind1z = coreTrackAcc[co + 5]! - a1Out[2];
    const invBindR20 = 1.0 / Math.pow(1.35 * gals[0].rmax, 2);
    const invBindR21 = 1.0 / Math.pow(1.35 * gals[1].rmax, 2);

    for (let i = 0; i < nTracers; i++) {
      const o = i * 3;
      const x = xs[o + 0]!;
      const y = xs[o + 1]!;
      const z = xs[o + 2]!;

      const dx0 = x - c0x, dy0 = y - c0y, dz0 = z - c0z;
      const dx1 = x - c1x, dy1 = y - c1y, dz1 = z - c1z;
      accelFromGalaxy3D(gals[0], dx0, dy0, dz0, 1.0, a0Out);
      accelFromGalaxy3D(gals[1], dx1, dy1, dz1, wSat, a1Out);

      const isG1 = galArr[i] === 1;
      const u2Bind = isG1
        ? (dx1 * dx1 + dy1 * dy1 + dz1 * dz1) * invBindR21
        : (dx0 * dx0 + dy0 * dy0 + dz0 * dz0) * invBindR20;
      const wBind = 1.0 / (1.0 + u2Bind * u2Bind);
      const ax = a0Out[0] + a1Out[0] + wBind * (isG1 ? ind1x : ind0x);
      const ay = a0Out[1] + a1Out[1] + wBind * (isG1 ? ind1y : ind0y);
      const az = a0Out[2] + a1Out[2] + wBind * (isG1 ? ind1z : ind0z);

      let vx = vs[o + 0]! + ax * hStep;
      let vy = vs[o + 1]! + ay * hStep;
      let vz = vs[o + 2]! + az * hStep;

      // Vertical midplane radiative cooling of cold gas (`role == 3`) without circular-velocity angular-momentum injection!
      if (roleArr[i] === 3) {
        const d02 = (x - c0x) * (x - c0x) + (y - c0y) * (y - c0y) + (z - c0z) * (z - c0z);
        const d12 = (x - c1x) * (x - c1x) + (y - c1y) * (y - c1y) + (z - c1z) * (z - c1z);
        const G = d12 < d02 ? gals[1] : gals[0];
        const dMin = Math.sqrt(Math.min(d02, d12));
        if (dMin < G.rmax * 1.15) {
          const pc = Math.max(0, stepK - 1) * 6 + (d12 < d02 ? 3 : 0);
          const cc = co + (d12 < d02 ? 3 : 0);
          const invDt = stepK > 0 ? 1.0 / MERGER_DT : 0.0;
          const vCoreN =
            ((coreTrackPos[cc]! - coreTrackPos[pc]!) * G.n[0] +
              (coreTrackPos[cc + 1]! - coreTrackPos[pc + 1]!) * G.n[1] +
              (coreTrackPos[cc + 2]! - coreTrackPos[pc + 2]!) * G.n[2]) *
            invDt;
          const vnRel = vx * G.n[0] + vy * G.n[1] + vz * G.n[2] - vCoreN;
          const dampZ = 1.0 - Math.min(0.45 * hStep, 0.12);
          const dvN = vnRel * (dampZ - 1.0);
          vx += dvN * G.n[0];
          vy += dvN * G.n[1];
          vz += dvN * G.n[2];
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
    if (nextSt % GAS_COLL_EVERY === 0) {
      runCollisionalGasAndTailSelfGravity(nextSt, MERGER_DT * GAS_COLL_EVERY);
    }
    if (snapPtr < snapSteps.length && snapSteps[snapPtr] === nextSt) {
      recordSnap(snapPtr++, nextSt);
    }
  }

  // Framing centre and scale at the preset's chosen moment (`mTime = 10`)
  const chosenSnap = nSnapsChosen - 1;
  const coChosen = chosenSnap * 6;
  const w0Frame = gals[0].mass / MtBary;
  const w1Frame = gals[1].mass / MtBary;
  const midX = w0Frame * coreSnaps[coChosen + 0]! + w1Frame * coreSnaps[coChosen + 3]!;
  const midY = w0Frame * coreSnaps[coChosen + 1]! + w1Frame * coreSnaps[coChosen + 4]!;
  const midZ = w0Frame * coreSnaps[coChosen + 2]! + w1Frame * coreSnaps[coChosen + 5]!;
  const chosenSep = Math.hypot(
    coreSnaps[coChosen + 3]! - coreSnaps[coChosen + 0]!,
    coreSnaps[coChosen + 4]! - coreSnaps[coChosen + 1]!,
    coreSnaps[coChosen + 5]! - coreSnaps[coChosen + 2]!,
  );
  const frameScale = clamp(1.78 / Math.max(1.0, 0.30 * chosenSep + 0.68), 0.68, 1.78);

  const sim: CachedMergerSim = {
    nTracers,
    nStellar,
    n0Stellar,
    sheetsMeta,
    gasMeta,
    nSnapsChosen,
    nSnapsFuture,
    coreSnaps,
    posSnaps,
    tanSnaps,
    gasShockSnaps,
    gasDensSnaps,
    shockMultSnaps,
    r0Arr,
    rInitArr,
    galArr,
    roleArr,
    gals,
    orbitNormal: lOrb,
    frameCentre: [midX, midY, midZ],
    frameScale,
    periRadii,
    apoRadii,
  };
  if (SIM_CACHE.size >= MAX_CACHE) {
    const oldest = SIM_CACHE.keys().next().value;
    if (oldest !== undefined) SIM_CACHE.delete(oldest);
  }
  SIM_CACHE.set(cacheKey, sim);
  return sim;
}

/**
 * Evaluate the cached self-consistent 3-component N-body + Lagrangian Phase-Sheet + Collisional Sticky-Gas
 * two-galaxy merger at timeline coordinate `params.mTime` (`mTime = 10.0` => preset's exact chosen `mStage`).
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
  const rawC0x = sim.coreSnaps[co0 + 0]! * b0 + sim.coreSnaps[co1 + 0]! * alpha;
  const rawC0y = sim.coreSnaps[co0 + 1]! * b0 + sim.coreSnaps[co1 + 1]! * alpha;
  const rawC0z = sim.coreSnaps[co0 + 2]! * b0 + sim.coreSnaps[co1 + 2]! * alpha;
  const rawC1x = sim.coreSnaps[co0 + 3]! * b0 + sim.coreSnaps[co1 + 3]! * alpha;
  const rawC1y = sim.coreSnaps[co0 + 4]! * b0 + sim.coreSnaps[co1 + 4]! * alpha;
  const rawC1z = sim.coreSnaps[co0 + 5]! * b0 + sim.coreSnaps[co1 + 5]! * alpha;

  const m0 = sim.gals[0].mass;
  const m1 = sim.gals[1].mass;
  const invMt = 1.0 / (m0 + m1);
  const unframedBarycentre: [number, number, number] = [
    (m0 * rawC0x + m1 * rawC1x) * invMt,
    (m0 * rawC0y + m1 * rawC1y) * invMt,
    (m0 * rawC0z + m1 * rawC1z) * invMt,
  ];
  const unframedSep = Math.max(
    Math.hypot(rawC1x - rawC0x, rawC1y - rawC0y, rawC1z - rawC0z),
    0.04,
  );

  const c0: [number, number, number] = [
    (rawC0x - fcx) * sc,
    (rawC0y - fcy) * sc,
    (rawC0z - fcz) * sc,
  ];
  const c1: [number, number, number] = [
    (rawC1x - fcx) * sc,
    (rawC1y - fcy) * sc,
    (rawC1z - fcz) * sc,
  ];
  const sep = Math.hypot(c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2]);

  // Jacobi / Roche tidal radii `r_J,0` and `r_J,1` in unframed sim units
  const rJacobi0 = Math.max(
    unframedSep * Math.pow(m0 / (3.0 * m1 + m0), 1.0 / 3.0),
    0.45 * sim.gals[0].rd,
  );
  const rJacobi1 = Math.max(
    unframedSep * Math.pow(m1 / (3.0 * m0 + m1), 1.0 / 3.0),
    0.45 * sim.gals[1].rd,
  );

  const po0 = s0 * sim.nTracers * 3;
  const po1 = s1 * sim.nTracers * 3;

  // Build interpolated structured 2D polar Lagrangian sheets
  const sheets: MergerLagrangianSheet[] = [];
  const tracers: MergerTracerSample[] = [];

  for (const sm of sim.sheetsMeta) {
    const nVerts = sm.nR * sm.nPhi;
    const pos = new Float32Array(nVerts * 3);
    const tan = new Float32Array(nVerts * 3);
    const tidalStretch = new Float32Array(nVerts);
    const core = sm.gal === 0 ? c0 : c1;
    const rJac = sm.gal === 0 ? rJacobi0 : rJacobi1;
    const G = sim.gals[sm.gal];

    for (let k = 0; k < nVerts; k++) {
      const i = sm.offset + k;
      const o = i * 3;
      const x = ((sim.posSnaps[po0 + o]! * b0 + sim.posSnaps[po1 + o]! * alpha) - fcx) * sc;
      const y = ((sim.posSnaps[po0 + o + 1]! * b0 + sim.posSnaps[po1 + o + 1]! * alpha) - fcy) * sc;
      const z = ((sim.posSnaps[po0 + o + 2]! * b0 + sim.posSnaps[po1 + o + 2]! * alpha) - fcz) * sc;
      let tx = sim.tanSnaps[po0 + o]! * b0 + sim.tanSnaps[po1 + o]! * alpha;
      let ty = sim.tanSnaps[po0 + o + 1]! * b0 + sim.tanSnaps[po1 + o + 1]! * alpha;
      let tz = sim.tanSnaps[po0 + o + 2]! * b0 + sim.tanSnaps[po1 + o + 2]! * alpha;
      const tn = Math.max(Math.hypot(tx, ty, tz), 1e-6);
      tx /= tn;
      ty /= tn;
      tz /= tn;

      const ko = k * 3;
      pos[ko] = x;
      pos[ko + 1] = y;
      pos[ko + 2] = z;
      tan[ko] = tx;
      tan[ko + 1] = ty;
      tan[ko + 2] = tz;

      const rCur = Math.hypot(x - core[0], y - core[1], z - core[2]) / Math.max(sc, 1e-4);
      const st = rCur / Math.max(sm.rInit[k]!, 0.08);
      tidalStretch[k] = st;

      tracers.push({
        x,
        y,
        z,
        tx,
        ty,
        tz,
        nx: G.n[0],
        ny: G.n[1],
        nz: G.n[2],
        gal: sm.gal,
        r0Norm: sm.r0Norm[k]!,
        tidalStretch: st,
        jacobiRatio: rCur / rJac,
        role: (sim.roleArr[i] ?? 1) as 0 | 1 | 2 | 3,
        shock: 0,
        gasDens: 0,
        isTdg: false,
      });
    }

    sheets.push({
      gal: sm.gal,
      nR: sm.nR,
      nPhi: sm.nPhi,
      pos,
      tan,
      r0Norm: sm.r0Norm,
      armWeight: sm.armWeight,
      quadLumWeight: sm.quadLumWeight,
      quadCdf: sm.quadCdf,
      tidalStretch,
      initQuadArea: sm.initQuadArea,
    });
  }

  // Dry elliptical fallback tracers (if both galaxies are pure ellipticals)
  if (sheets.length === 0 && sim.nTracers > 0) {
    for (let i = 0; i < sim.nTracers; i++) {
      const o = i * 3;
      const x = ((sim.posSnaps[po0 + o]! * b0 + sim.posSnaps[po1 + o]! * alpha) - fcx) * sc;
      const y = ((sim.posSnaps[po0 + o + 1]! * b0 + sim.posSnaps[po1 + o + 1]! * alpha) - fcy) * sc;
      const z = ((sim.posSnaps[po0 + o + 2]! * b0 + sim.posSnaps[po1 + o + 2]! * alpha) - fcz) * sc;
      let tx = sim.tanSnaps[po0 + o]! * b0 + sim.tanSnaps[po1 + o]! * alpha;
      let ty = sim.tanSnaps[po0 + o + 1]! * b0 + sim.tanSnaps[po1 + o + 1]! * alpha;
      let tz = sim.tanSnaps[po0 + o + 2]! * b0 + sim.tanSnaps[po1 + o + 2]! * alpha;
      const tn = Math.max(Math.hypot(tx, ty, tz), 1e-6);
      const gal = (sim.galArr[i] ?? 0) as 0 | 1;
      const core = gal === 0 ? c0 : c1;
      const rCur = Math.hypot(x - core[0], y - core[1], z - core[2]) / Math.max(sc, 1e-4);
      tracers.push({
        x,
        y,
        z,
        tx: tx / tn,
        ty: ty / tn,
        tz: tz / tn,
        nx: 0,
        ny: 0,
        nz: 1,
        gal,
        r0Norm: sim.r0Arr[i]!,
        tidalStretch: rCur / Math.max(sim.rInitArr[i]!, 0.12),
        jacobiRatio: rCur / (gal === 0 ? rJacobi0 : rJacobi1),
        role: 0,
        shock: 0,
        gasDens: 0,
        isTdg: false,
      });
    }
  }

  // Build interpolated structured collisional gas samples + shock-weighted 3D overlap centre!
  const nGasTotal = sim.gasMeta.reduce((s, gm) => s + gm.nR * gm.nPhi, 0);
  const go0 = s0 * Math.max(nGasTotal, 1);
  const go1 = s1 * Math.max(nGasTotal, 1);
  const gasTracers: MergerGasSample[] = [];
  let shockWsum = 0.0;
  let ovX = 0.0, ovY = 0.0, ovZ = 0.0;

  for (const gm of sim.gasMeta) {
    const nG = gm.nR * gm.nPhi;
    const core = gm.gal === 0 ? c0 : c1;
    const rJac = gm.gal === 0 ? rJacobi0 : rJacobi1;
    const G = sim.gals[gm.gal];
    const gasBase = gm.offset - sim.nStellar;

    // First decode positions for azimuthal ring segment lengths
    const gxArr = new Float32Array(nG);
    const gyArr = new Float32Array(nG);
    const gzArr = new Float32Array(nG);
    for (let k = 0; k < nG; k++) {
      const o = (gm.offset + k) * 3;
      gxArr[k] = ((sim.posSnaps[po0 + o]! * b0 + sim.posSnaps[po1 + o]! * alpha) - fcx) * sc;
      gyArr[k] = ((sim.posSnaps[po0 + o + 1]! * b0 + sim.posSnaps[po1 + o + 1]! * alpha) - fcy) * sc;
      gzArr[k] = ((sim.posSnaps[po0 + o + 2]! * b0 + sim.posSnaps[po1 + o + 2]! * alpha) - fcz) * sc;
    }

    for (let ir = 0; ir < gm.nR; ir++) {
      for (let ip = 0; ip < gm.nPhi; ip++) {
        const k = ir * gm.nPhi + ip;
        const kNext = ir * gm.nPhi + ((ip + 1) % gm.nPhi);
        const i = gm.offset + k;
        const o = i * 3;
        const x = gxArr[k]!, y = gyArr[k]!, z = gzArr[k]!;
        const nxP = gxArr[kNext]!, nyP = gyArr[kNext]!, nzP = gzArr[kNext]!;
        const segLen = Math.hypot(nxP - x, nyP - y, nzP - z);

        let tx = sim.tanSnaps[po0 + o]! * b0 + sim.tanSnaps[po1 + o]! * alpha;
        let ty = sim.tanSnaps[po0 + o + 1]! * b0 + sim.tanSnaps[po1 + o + 1]! * alpha;
        let tz = sim.tanSnaps[po0 + o + 2]! * b0 + sim.tanSnaps[po1 + o + 2]! * alpha;
        if (segLen > 1e-4 && segLen < 0.34 * sc) {
          tx = (nxP - x) / segLen;
          ty = (nyP - y) / segLen;
          tz = (nzP - z) / segLen;
        } else {
          const tn = Math.max(Math.hypot(tx, ty, tz), 1e-6);
          tx /= tn;
          ty /= tn;
          tz /= tn;
        }

        const rCur = Math.hypot(x - core[0], y - core[1], z - core[2]) / Math.max(sc, 1e-4);
        const st = rCur / Math.max(gm.rInit[k]!, 0.08);
        const gGlobal = gasBase + k;
        const shock = sim.gasShockSnaps[go0 + gGlobal]! * b0 + sim.gasShockSnaps[go1 + gGlobal]! * alpha;
        const dens = sim.gasDensSnaps[go0 + gGlobal]! * b0 + sim.gasDensSnaps[go1 + gGlobal]! * alpha;
        // Self-gravitating outer Tidal Dwarf Galaxy condensation: outer tidal tail (`rCur > 1.75 r_d` & `st > 1.55`)
        // WITH genuine local gas overdensity (`dens > 2.35`), NOT uniform diffuse outer tail!
        const isTdg = rCur > 1.75 * G.rd && st > 1.52 && dens > 2.35;
        const inNuclearInflow = rCur < 0.25 * G.rd;

        if (shock > 0.015) {
          shockWsum += shock;
          ovX += shock * x;
          ovY += shock * y;
          ovZ += shock * z;
        }

        gasTracers.push({
          x,
          y,
          z,
          tx,
          ty,
          tz,
          nx: G.n[0],
          ny: G.n[1],
          nz: G.n[2],
          segLen,
          nextX: nxP,
          nextY: nyP,
          nextZ: nzP,
          gal: gm.gal,
          r0Norm: gm.r0Norm[k]!,
          tidalStretch: st,
          jacobiRatio: rCur / rJac,
          role: 3,
          shock,
          gasDens: dens,
          isTdg,
          inNuclearInflow,
        });
      }
    }
  }

  const shockSfrMultiplier = Math.max(
    1.0,
    sim.shockMultSnaps[s0]! * b0 + sim.shockMultSnaps[s1]! * alpha,
  );
  const wOvFallback = 1.0 / (1.0 + Math.sqrt(m1));
  const overlapCentre: [number, number, number] =
    shockWsum > 0.05
      ? [ovX / shockWsum, ovY / shockWsum, ovZ / shockWsum]
      : [
          c0[0] * (1.0 - wOvFallback) + c1[0] * wOvFallback,
          c0[1] * (1.0 - wOvFallback) + c1[1] * wOvFallback,
          c0[2] * (1.0 - wOvFallback) + c1[2] * wOvFallback,
        ];
  // Physical causal overlap strength driven strictly by collisional shock dissipation (0.0 during pre-pericentre infall!)
  const overlapStrength = clamp((shockSfrMultiplier - 1.02) / 3.2, 0.0, 1.0);

  return {
    core0: c0,
    core1: c1,
    unframedBarycentre,
    orbitNormal: sim.orbitNormal,
    sep,
    unframedSep,
    scaleFactor: sc,
    gals: sim.gals,
    sheets,
    tracers,
    gasTracers,
    overlapCentre,
    overlapStrength,
    shockSfrMultiplier,
    periRadii: sim.periRadii,
    apoRadii: sim.apoRadii,
  };
}
