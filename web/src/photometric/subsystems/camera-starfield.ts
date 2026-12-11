import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  cameraScalePx,
  estimateNearestStructureDistanceHr,
  type CameraState,
} from '../../rosse-core/camera';
import { pcg4d } from '../../rosse-core/rng';
import {
  evaluateDynamicalMerger,
  isDynamicalMergerEnabled,
  sampleMergerLagrangianSheet,
  type EvaluatedMergerState,
} from '../sim/merger-sim';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  SplatArchetype,
  SplatComponent,
  SplatProvenance,
} from '../types';
import { solveSersicMge15 } from './diffuse-stellar';
import {
  barTipRadius,
  boxMullerF32,
  evalBarSweptGap,
  evalDiscWarpZ,
  evalSpiralKinematics,
  evalSpiralResponse,
  evalTngStellarPopulation,
  quatFromTangentAndNormal,
  sampleSfComplexHub,
  smoothstep01,
  spiralArmAngleAtR,
  tierBudgets,
  type ClusterNebulaAnchor,
  type GalaxyStructureContext,
} from './galaxy-field';
import { SplatBufferWriter } from './writer';

const STREAM_OCTREE_BASE = 72;

export interface OctreeCellDebugBox {
  level: number;
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  primCount: number;
  weight: number;
}

export interface CameraStarfieldStats {
  baseStarCount: number;
  dynamicPrimCount: number;
  activeOctreeLevels: number;
  cachedCells: number;
  cellHits: number;
  cellMisses: number;
  /** True only when `outSplats` content changed and needs GPU `writeBuffer` upload! */
  splatsChanged?: boolean;
  /** True when per-primitive `outWeights` are unchanged from the previous frame. */
  weightsUnchanged?: boolean;
  /** True when synchronous generation stopped at `maxSyncGenBudgetMs` and more cells remain to stream next frame. */
  budgetExhausted?: boolean;
  /** True when newly streamed cells are mid-ramp in their 6-frame anti-pop entrance fade. */
  fadingIn?: boolean;
}

function u32ToF01(u: number): number {
  return ((u >>> 8) >>> 0) * (1.0 / 16777216.0);
}

function wrapAnglePi(a: number): number {
  return ((((a + Math.PI) % (2.0 * Math.PI)) + 2.0 * Math.PI) % (2.0 * Math.PI)) - Math.PI;
}

function hashCellKey(level: number, ix: number, iy: number, iz: number): number {
  const hx = (ix + 262144) & 0x7ffff;
  const hy = (iy + 262144) & 0x7ffff;
  const hz = (iz + 131072) & 0x3ffff;
  let h = (level * 0x9e3779b1) ^ (hx * 0x85ebca6b) ^ (hy * 0xc2b2ae35) ^ (hz * 0x27d4eb2f);
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}

/** Zero-allocation collision-free 53-bit integer key for (level in 1..15, ix/iy in +-32767, iz in +-8191). */
function encodeCellKey53(level: number, ix: number, iy: number, iz: number): number {
  const lx = (ix + 32768) & 0xffff;
  const ly = (iy + 32768) & 0xffff;
  const lz = (iz + 8192) & 0x3fff;
  return ((level & 0xf) * 0x4000 + lz) * 0x100000000 + (lx * 0x10000 + ly);
}

function maxPhysicalStarLum1e6LsunR(logAge: number): number {
  if (logAge >= 9.35) return 0.014;
  if (logAge >= 8.4) {
    const t = (9.35 - logAge) / 0.95;
    return 0.014 + 0.046 * t * t;
  }
  const t = Math.min(Math.max((8.4 - logAge) / 2.0, 0.0), 1.0);
  return 0.060 + 0.42 * t * t;
}

/**
 * Continuous 3.5-decade Kroupa/Chabrier + RGB-tip / AGB / OB-supergiant power-law stellar luminosity draw:
 * spans ~3,000:1 between the abundant faint main-sequence/subgiant carpet and rare supergiant beacons so stars
 * NEVER cluster at a single uniform apparent brightness or size at any viewing distance!
 */
function sampleStarPowerLawLf(uLf: number, logAge: number): number {
  const u = Math.min(Math.max(uLf, 0.0), 1.0);
  const beacon = u > 0.962 ? 8.5 * Math.pow((u - 0.962) / 0.038, 2.25) : 0.0;
  const giant = 1.65 * Math.pow(u, 5.2);
  const subgiant = 0.52 * Math.pow(u, 1.95);
  return maxPhysicalStarLum1e6LsunR(logAge) * (0.035 + subgiant + giant + beacon);
}

// Precomputed 32^3 3D merger tracer density/SF/dust lookup volume (built in <0.25ms on setModel)
const MERGER_GRID_N = 32;
const MERGER_GRID_BOUND = 4.6;

interface MergerDensityVolume {
  dens: Float32Array;
  sf: Float32Array;
  dust: Float32Array;
  c0: [number, number, number];
  c1: [number, number, number];
}

function buildMergerDensityVolume(
  ctx: GalaxyStructureContext,
  mState: EvaluatedMergerState,
): MergerDensityVolume {
  const N = MERGER_GRID_N;
  const tot = N * N * N;
  const dens = new Float32Array(tot);
  const sf = new Float32Array(tot);
  const dust = new Float32Array(tot);
  const p = ctx.params;
  const isDry = mState.gals[0].type === 'elliptical' && mState.gals[1].type === 'elliptical';
  const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.2);
  const invSpan = N / (2.0 * MERGER_GRID_BOUND);

  const splatToGrid = (
    wx: number,
    wy: number,
    wz: number,
    wD: number,
    wSf: number,
    wDu: number,
  ): void => {
    const gx = Math.floor((wx + MERGER_GRID_BOUND) * invSpan);
    const gy = Math.floor((wy + MERGER_GRID_BOUND) * invSpan);
    const gz = Math.floor((wz + MERGER_GRID_BOUND) * invSpan);
    for (let dz = -1; dz <= 1; dz++) {
      const iz = gz + dz;
      if (iz < 0 || iz >= N) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const iy = gy + dy;
        if (iy < 0 || iy >= N) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const ix = gx + dx;
          if (ix < 0 || ix >= N) continue;
          const k = Math.exp(-0.65 * (dx * dx + dy * dy + dz * dz));
          const idx = (iz * N + iy) * N + ix;
          dens[idx] = dens[idx]! + wD * k;
          sf[idx] = sf[idx]! + wSf * k;
          dust[idx] = dust[idx]! + wDu * k;
        }
      }
    }
  };

  // 1. Splat smooth progenitor spheroid cores directly (zero elliptical tracer shot-noise!)
  for (let gIdx = 0 as 0 | 1; gIdx <= 1; gIdx = (gIdx + 1) as 0 | 1) {
    const G = mState.gals[gIdx];
    const core = gIdx === 0 ? mState.core0 : mState.core1;
    const bW = G.mass * G.bulgeFrac * 1.35;
    splatToGrid(core[0], core[1], core[2], bW, 0.0, 0.0);
  }

  // 2. Splat continuous 2D Lagrangian stellar phase-sheet quads (skipping isolated torn outliers!)
  for (let sIdx = 0; sIdx < mState.sheets.length; sIdx++) {
    const sh = mState.sheets[sIdx]!;
    const nQuads = Math.max(1, sh.nR - 1) * sh.nPhi;
    for (let qIdx = 0; qIdx < nQuads; qIdx++) {
      const pt = sampleMergerLagrangianSheet(sh, qIdx, 0.5, 0.5, mState.scaleFactor);
      if (pt.torn) continue;
      const wQ = (sh.quadLumWeight[qIdx] ?? 0.5) * 0.12;
      // Outer stretched stellar tails carry ZERO diffuse SF so dynamic octree refinement never makes confetti puffs!
      const sfArm = !isDry && pt.tidalStretch < 1.38 ? pt.armWeight * 0.45 * knotsCont : 0.0;
      splatToGrid(pt.x, pt.y, pt.z, wQ, wQ * sfArm, 0.0);
    }
  }

  // 3. Splat collisional sticky-gas shock lanes & self-gravitating TDGs for localized SF & dust!
  for (let i = 0; i < mState.gasTracers.length; i++) {
    const tr = mState.gasTracers[i]!;
    const outerSuppress = tr.tidalStretch > 1.55 && !tr.isTdg && tr.shock < 0.08 ? 0.08 : 1.0;
    const sfShock =
      isDry
        ? 0.0
        : (0.12 + 1.85 * tr.shock + (tr.isTdg ? 1.65 : 0.0) + (tr.inNuclearInflow ? 1.15 : 0.0)) *
          knotsCont *
          outerSuppress;
    const duShock =
      (0.10 + 0.42 * Math.min(tr.shock, 1.5) + (tr.inNuclearInflow ? 0.25 : 0.0)) *
      p.dust *
      outerSuppress;
    splatToGrid(tr.x, tr.y, tr.z, 0.045, sfShock * 0.10, duShock);
  }

  return { dens, sf, dust, c0: mState.core0, c1: mState.core1 };
}

function sampleMergerVolume(
  vol: MergerDensityVolume,
  x: number,
  y: number,
  z: number,
): { totalDens: number; sfFrac: number; dustDens: number; tangAngle: number } {
  const N = MERGER_GRID_N;
  const invSpan = N / (2.0 * MERGER_GRID_BOUND);
  const fx = (x + MERGER_GRID_BOUND) * invSpan - 0.5;
  const fy = (y + MERGER_GRID_BOUND) * invSpan - 0.5;
  const fz = (z + MERGER_GRID_BOUND) * invSpan - 0.5;
  let gD = 0;
  let gSf = 0;
  let gDu = 0;
  if (fx >= 0 && fx < N - 1 && fy >= 0 && fy < N - 1 && fz >= 0 && fz < N - 1) {
    const ix = Math.floor(fx);
    const iy = Math.floor(fy);
    const iz = Math.floor(fz);
    const tx = fx - ix;
    const ty = fy - iy;
    const tz = fz - iz;
    for (let dz = 0; dz <= 1; dz++) {
      const wz = dz === 0 ? 1 - tz : tz;
      for (let dy = 0; dy <= 1; dy++) {
        const wy = (dy === 0 ? 1 - ty : ty) * wz;
        for (let dx = 0; dx <= 1; dx++) {
          const w = (dx === 0 ? 1 - tx : tx) * wy;
          const idx = ((iz + dz) * N + (iy + dy)) * N + (ix + dx);
          gD += vol.dens[idx]! * w;
          gSf += vol.sf[idx]! * w;
          gDu += vol.dust[idx]! * w;
        }
      }
    }
  }
  const d0 = Math.hypot(x - vol.c0[0], y - vol.c0[1], (z - vol.c0[2]) * 1.6);
  const d1 = Math.hypot(x - vol.c1[0], y - vol.c1[1], (z - vol.c1[2]) * 1.6);
  const coreD = 1.45 * Math.exp(-d0 / 0.52) + 1.15 * Math.exp(-d1 / 0.48);
  const tot = Math.min(gD + coreD, 4.2);
  const ang =
    d0 <= d1
      ? Math.atan2(y - vol.c0[1], x - vol.c0[0]) + Math.PI * 0.5
      : Math.atan2(y - vol.c1[1], x - vol.c1[0]) + Math.PI * 0.5;
  return {
    totalDens: tot,
    sfFrac: tot > 1e-3 ? Math.min(1.0, gSf / Math.max(tot * 0.55, 0.12)) : 0,
    dustDens: Math.min(gDu, 2.8),
    tangAngle: ang,
  };
}

/** Local 3D galaxy structural density, star-forming fraction, dust density & local tangent at (x, y, z). */
function evalLocalGalaxyDensity3D(
  ctx: GalaxyStructureContext,
  x: number,
  y: number,
  z: number,
  mergerVol?: MergerDensityVolume | null,
): { totalDens: number; sfFrac: number; dustDens: number; tangAngle: number } {
  const p = ctx.params;
  if (p.subjectMode === 'star' || p.subjectMode === 'artefact') {
    return { totalDens: 0, sfFrac: 0, dustDens: 0, tangAngle: 0 };
  }
  if (mergerVol) {
    return sampleMergerVolume(mergerVol, x, y, z);
  }

  const rCyl = Math.hypot(x, y);
  const phi = Math.atan2(y, x);
  const zWarp = evalDiscWarpZ(ctx, rCyl, phi);
  const dz = z - zWarp;

  const rEff = Math.max(p.bulgeSize * (1.0 + 0.45 * ctx.wEllip), 0.06);
  const qFlat = Math.min(Math.max(p.bulgeFlat, 0.22), 1.0);
  const cB = Math.cos(ctx.barAngleRad);
  const sB = Math.sin(ctx.barAngleRad);
  const lx = cB * x + sB * y;
  const ly = -sB * x + cB * y;
  const rSph = p.prolate
    ? Math.hypot(lx, ly / qFlat, z / (qFlat * 0.96))
    : Math.hypot(lx, ly / 0.93, z / qFlat);
  const bulgeD =
    p.bulge *
    2.35 *
    Math.exp(-2.05 * Math.pow(rSph / rEff, 1.0 / Math.max(Math.min(p.sersicN, 4.5) * 0.55, 0.85)));

  let discD = 0;
  let sfFrac = 0;
  let dustD = 0;
  let tangAngle = phi + ctx.winding * Math.PI * 0.5;
  const qRad = p.quenchRadius ?? 0;
  const qAct = smoothstep01(0.0, 0.22, qRad);
  const qGate = 1.0 - qAct * (1.0 - 1.0 / (1.0 + Math.exp(-(rCyl - qRad) / 0.16)));
  const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.2);

  if (ctx.wEllip < 0.98 && rCyl < 5.2) {
    const hz = Math.max(p.thick * 0.68, 0.015);
    const vert = Math.exp(-Math.abs(dz) / hz);
    const radial = Math.exp(-rCyl / 1.08);
    const sp = evalSpiralResponse(ctx, rCyl, phi, 0);
    tangAngle = sp.tangentAngle;
    const barGap = evalBarSweptGap(ctx, x, y);
    const armMod =
      1.0 - 0.55 * p.armStrength + p.armStrength * (2.6 * sp.ridge + 0.85 * sp.spurRidge);
    discD = (1.0 - p.bulge) * (1.0 - ctx.wEllip) * radial * vert * Math.max(armMod, 0.18) * barGap;

    // Bar shaft + orthogonal x2 ILR nuclear ring + leading bar dust shocks!
    const bLen = Math.max(p.barLen, 0.25);
    if (p.bar > 1e-3 && Math.abs(lx) < bLen * 1.08 && Math.abs(ly) < bLen * 0.34) {
      const barEnv =
        p.bar *
        0.95 *
        Math.exp(-Math.pow(ly / Math.max(bLen * 0.15, 0.05), 2)) *
        Math.exp(-Math.abs(dz) / (hz * 1.25));
      discD += barEnv * (1.0 - p.bulge);

      // Orthogonal x2 nuclear starburst ring (a_x2 = 0.17 bLen, b_x2 = 0.76 a_x2)
      const aX2 = 0.17 * bLen;
      const bX2 = 0.76 * aX2;
      const rX2 = Math.hypot(lx / Math.max(bX2, 0.02), ly / Math.max(aX2, 0.02));
      const dNuc = p.bar * Math.exp(-Math.pow((rX2 - 1.0) / 0.22, 2)) * Math.exp(-Math.abs(dz) / (hz * 0.7));
      discD += 1.35 * dNuc;
      sfFrac = Math.max(sfFrac, Math.min(1.0, 0.85 * dNuc * knotsCont * qGate));
      dustD += p.dust * 1.4 * dNuc;
    }

    sfFrac = Math.max(
      sfFrac,
      Math.min(1.0, (0.14 + 0.86 * Math.max(sp.ridge, sp.spurRidge * 0.72)) * knotsCont * qGate * barGap),
    );

    const hzDust = Math.max(p.thick * 0.24, 0.009);
    const kin = evalSpiralKinematics(ctx, rCyl);
    const spDust = evalSpiralResponse(ctx, rCyl, phi, kin.dustPhaseRad);
    dustD +=
      p.dust *
      (1.0 - ctx.wEllip) *
      radial *
      Math.exp(-Math.abs(dz) / hzDust) *
      (0.30 + 1.95 * Math.max(spDust.ridge, spDust.spurRidge * 0.85)) *
      barGap;
  }

  if (ctx.wEllip > 0.02 && p.dust > 1e-3) {
    // Cen A orthogonal (~78 deg minor-axis) S-warped dust ring density for deep zoom!
    const laneTilt = p.prolate ? 1.34 : 1.24 + 0.18 * Math.min(p.warpStrength ?? 0.35, 1.0);
    const ct = Math.cos(laneTilt);
    const st = Math.sin(laneTilt);
    const lyL = ct * y + st * z;
    const lzL = -st * y + ct * z;
    const rL = Math.hypot(x, lyL);
    const phiL = Math.atan2(lyL, x);
    if (rL < 1.75 * rEff) {
      const wAmp = 0.18 + 0.42 * (p.warpStrength ?? 0.35);
      const warpZ = wAmp * Math.pow(rL / rEff, 1.38) * rEff * Math.sin(phiL - 0.42);
      const dLane =
        ctx.wEllip *
        Math.exp(-Math.abs(lzL - warpZ) / Math.max(0.032 * rEff, 0.008)) *
        Math.exp(-Math.pow((rL / rEff - 0.88) / 0.55, 2));
      dustD += p.dust * 1.45 * dLane;
      sfFrac = Math.max(sfFrac, Math.min(1.0, 0.75 * dLane * knotsCont * qGate));
    }
  }

  const coll = p.collisionalRing ?? 0;
  if (coll > 1e-3) {
    const dRim = Math.exp(-Math.pow((rCyl - 2.38) / 0.16, 2)) * Math.exp(-Math.abs(z) / 0.06);
    discD += dRim * 1.6 * coll;
    sfFrac = Math.max(sfFrac, dRim * 0.9 * coll);
    dustD += p.dust * 0.9 * dRim * coll;
  }
  const polar = p.polarRing ?? 0;
  if (polar > 1e-3) {
    const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
    const lyP = Math.cos(tilt) * y + Math.sin(tilt) * z;
    const lzP = -Math.sin(tilt) * y + Math.cos(tilt) * z;
    const rP = Math.hypot(x, lyP);
    if (rP > 1.25 && rP < 2.6 && Math.abs(lzP) < 0.18) {
      const wP = polar * Math.exp(-Math.abs(lzP) / 0.055);
      discD += 0.95 * wP;
      sfFrac = Math.max(sfFrac, 0.65 * wP * Math.max(knotsCont, 0.35));
      dustD += p.dust * 0.80 * wP;
    }
  }
  const sep = p.mergerSep ?? 0;
  if (sep > 1e-3) {
    const sepGate = smoothstep01(0.0, 0.45, sep);
    const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
    const cx = sep * Math.cos(mAng);
    const cy = sep * Math.sin(mAng);
    const cz = sep * 0.16 * Math.sin(mAng * 1.5);
    const dComp = Math.hypot(x - cx, y - cy, (z - cz) * 2.2);
    if (dComp < 2.2) {
      discD += 1.15 * sepGate * Math.exp(-dComp / 0.75);
      sfFrac = Math.max(sfFrac, 0.65 * sepGate * Math.exp(-dComp / 0.9));
      dustD += p.dust * 0.85 * sepGate * Math.exp(-dComp / 0.8);
    }
  }
  const ram = p.ramPressure ?? 0;
  if (ram > 1e-3) {
    const cRam = Math.cos(ctx.ramAngleRad);
    const sRam = Math.sin(ctx.ramAngleRad);
    const along = x * cRam + y * sRam;
    const lat = Math.abs(-x * sRam + y * cRam);
    if (along > 0.4 && along < 4.5 && lat < 1.25 && Math.abs(z + 0.14 * along) < 0.25) {
      const wWake = ram * Math.exp(-0.35 * along) * Math.exp(-lat * 1.2);
      discD += 0.55 * wWake;
      sfFrac = Math.max(sfFrac, 0.88 * wWake);
      dustD += p.dust * 0.75 * wWake;
    }
  }

  return {
    totalDens: Math.min(bulgeD + discD, 4.2),
    sfFrac: Math.min(Math.max(sfFrac, 0), 1),
    dustDens: Math.min(dustD, 3.0),
    tangAngle,
  };
}

/**
 * 15-level SpaceEngine geometric clipmap covering 1.35x .. 16,384x+ zoom
 * (cellSize = 0.80 h_R ~ 3.2 kpc down to 4.88e-5 h_R ~ 0.18 pc!).
 */
const CLIPMAP_LEVELS: readonly {
  level: number;
  cellSize: number;
  zOn: number;
}[] = Array.from({ length: 15 }, (_, idx) => {
  const level = idx + 1;
  const cellSize = 0.8 * Math.pow(0.5, idx);
  const zOn = 1.35 * Math.pow(1.94, idx);
  return { level, cellSize, zOn };
});

/** Pre-sorted symmetric 5x5x5 cell offsets (125 entries, zero per-frame allocations!). */
const SORTED_CELL_OFFSETS_5X5X5: readonly [number, number, number][] = (() => {
  const arr: [number, number, number, number][] = [];
  for (let dz = -2; dz <= 2; dz++) {
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        arr.push([dx, dy, dz, dx * dx + dy * dy + dz * dz]);
      }
    }
  }
  arr.sort((a, b) => a[3] - b[3]);
  return arr.map(([dx, dy, dz]) => [dx, dy, dz]);
})();

const EMPTY_CELL_F32 = new Float32Array(0);

// Reusable SoA scratch buffer for baseStars generation (zero 24,000-object heap churn!)
let baseStarScratchCap = 0;
let baseStarF32 = new Float32Array(0);
const BASE_STAR_STRIDE = 8;

function ensureBaseStarScratch(n: number): Float32Array {
  if (n > baseStarScratchCap) {
    baseStarScratchCap = Math.max(n, 24576);
    baseStarF32 = new Float32Array(baseStarScratchCap * BASE_STAR_STRIDE);
  }
  return baseStarF32;
}

export interface PrefetchedStarfieldCell {
  key53: number;
  buffer: ArrayBuffer;
  /** Indices into the same modelKey's frozen anchors. -1 marks no young-cluster owner. */
  sourceAnchors?: ArrayBuffer;
}

interface CachedCellEntry {
  block: Float32Array;
  sourceAnchors?: Int32Array;
}

export class CameraStarfieldRefiner {
  private modelKey = '';
  private ctx: GalaxyStructureContext | null = null;
  private mergerVol: MergerDensityVolume | null = null;
  private anchorBuckets = new Map<number, ClusterNebulaAnchor[]>();
  private readonly anchorGridInv = 1.0 / 0.35; // 0.35 h_R 3D spatial anchor buckets

  private baseStarsBuf: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(0));
  private baseStarCount = 0;

  private readonly cellCache = new Map<number, CachedCellEntry>();
  private readonly maxCachedCells = 4096;
  private refineTick = 0;
  private readonly cellDeferredKeys = new Set<number>();
  private readonly cellBornTick = new Map<number, number>();
  private prevCopiedCells = new Float64Array(0);
  private prevCopiedCount = -1;
  private lastDebugBoxes: OctreeCellDebugBox[] = [];
  private lastPoseKey = '';
  private lastMemoStats: CameraStarfieldStats | null = null;
  private lastMemoSplatsRef: Float32Array | null = null;
  private lastMemoWeightsRef: Float32Array | null = null;
  private lastMemoSourceAnchorsRef: Int32Array | undefined;
  private readonly youngAnchorIds = new Map<ClusterNebulaAnchor, number>();

  constructor(private readonly trackYoungAnchors = false) {}

  /** Lightweight worker-side model setup (zero 24,000 baseStars synthesis!). */
  setWorkerContext(modelKey: string, ctx: GalaxyStructureContext): void {
    if (modelKey === this.modelKey && this.ctx) return;
    this.modelKey = modelKey;
    this.ctx = ctx;
    this.cellCache.clear();
    this.cellDeferredKeys.clear();
    this.cellBornTick.clear();
    this.prevCopiedCount = -1;
    this.lastPoseKey = '';
    this.lastMemoStats = null;
    this.buildAnchorSpatialGrid(ctx.anchors);
    const p = ctx.params;
    const dynMerger = isDynamicalMergerEnabled(p) ? evaluateDynamicalMerger(p) : null;
    this.mergerVol = dynMerger ? buildMergerDensityVolume(ctx, dynMerger) : null;
  }

  /** Ingest zero-copy prefetched octree cell blocks computed off-thread by `lod-worker.ts`. */
  ingestPrefetchedCells(
    modelKey: string,
    entries: readonly PrefetchedStarfieldCell[],
  ): number {
    if (modelKey !== this.modelKey || entries.length === 0) return 0;
    let added = 0;
    for (let i = 0; i < entries.length; i++) {
      const e = entries[i]!;
      if (!this.cellCache.has(e.key53)) {
        let sourceAnchors: Int32Array | undefined;
        if (this.trackYoungAnchors && e.buffer.byteLength !== 0) {
          const n = e.buffer.byteLength / (RADIATIVE_SPLAT_3D_FLOATS * Float32Array.BYTES_PER_ELEMENT);
          if (!Number.isInteger(n) || e.sourceAnchors?.byteLength !== n * Int32Array.BYTES_PER_ELEMENT) continue;
          sourceAnchors = new Int32Array(e.sourceAnchors);
          if (sourceAnchors.some(id => id !== -1 && this.ctx?.anchors[id]?.kind !== 1)) continue;
        }
        this.insertCache(e.key53, new Float32Array(e.buffer), sourceAnchors);
        if (this.cellDeferredKeys.has(e.key53)) {
          this.cellDeferredKeys.delete(e.key53);
          this.cellBornTick.set(e.key53, this.refineTick + 1);
        }
        added++;
      }
    }
    if (added > 0) {
      this.lastPoseKey = '';
    }
    return added;
  }

  /**
   * Off-thread Web Worker helper: generate up to `maxNewCells` octree cells along `camera` + velocity lookahead
   * that are not yet in `knownKeys`, returning raw transferable `ArrayBuffer`s.
   */
  generatePrefetchCellsForPoses(
    poses: readonly CameraState[],
    knownKeys: ReadonlySet<number>,
    maxNewCells = 36,
  ): PrefetchedStarfieldCell[] {
    const out: PrefetchedStarfieldCell[] = [];
    if (!this.ctx || poses.length === 0) return out;
    const seen = new Set<number>(knownKeys);

    for (let pIdx = 0; pIdx < poses.length && out.length < maxNewCells; pIdx++) {
      const camera = poses[pIdx]!;
      const rCam = cameraRotationMatrix(camera);
      const r20 = rCam[6] ?? 0;
      const r21 = rCam[7] ?? 0;
      const r22 = rCam[8] ?? 1;
      const scalePx = cameraScalePx(camera);
      const focalPx = cameraFocalPx(camera);
      const perspAbs = Math.abs(camera.persp);
      const isPinhole = camera.mode === 'fly' && Boolean(camera.flyPos);
      const isOrthoOnly = !isPinhole && perspAbs === 0 && camera.autoPersp === false;
      const baseFx = camera.panGal[0] ?? 0;
      const baseFy = camera.panGal[1] ?? 0;
      const baseFz = camera.panGal[2] ?? 0;
      const dEyeOrbit = focalPx / Math.max(scalePx, 1e-4);
      const eyeX = isPinhole ? camera.flyPos![0] : baseFx + dEyeOrbit * r20;
      const eyeY = isPinhole ? camera.flyPos![1] : baseFy + dEyeOrbit * r21;
      const eyeZ = isPinhole ? camera.flyPos![2] : baseFz + dEyeOrbit * r22;
      const dNearStruct = Math.min(
        estimateNearestStructureDistanceHr([eyeX, eyeY, eyeZ], this.ctx.anchors),
        dEyeOrbit,
      );
      const nearClip = isOrthoOnly
        ? Math.max(camera.nearClip ?? 0.012, 1.5e-4)
        : Math.min(Math.max(camera.nearClip ?? 0.012, 1.5e-4), Math.max(2.0e-4, dNearStruct * 0.16));
      const fwdX = -r20;
      const fwdY = -r21;
      const fwdZ = -r22;

      const pCtx = this.ctx.params;
      const rCylEye = Math.hypot(eyeX, eyeY);
      const phiEye = Math.atan2(eyeY, eyeX);
      const zMidEye = evalDiscWarpZ(this.ctx, Math.min(rCylEye, 4.5), phiEye);
      const hzEnv = Math.max(pCtx.thick * 1.35, 0.085);
      const dDisc = Math.hypot(Math.max(rCylEye - 3.4, 0.0), Math.max(Math.abs(eyeZ - zMidEye) - hzEnv, 0.0));
      const rSphEnv = this.ctx.wEllip > 0.5 ? 2.4 : Math.max(pCtx.bulgeSize * 1.4, 0.22);
      const dGalEye = Math.min(dDisc, Math.max(Math.hypot(rCylEye, eyeZ) - rSphEnv, 0.0));

      const tOrigin = Math.max(-(eyeX * fwdX + eyeY * fwdY + eyeZ * fwdZ), 0.0);
      const fz2 = fwdZ * fwdZ;
      const tPlane = Math.max((-eyeZ * fwdZ) / (fz2 + 0.04), 0.0);
      const wPlane = fz2 / (fz2 + 0.06);
      const tRayTarget = Math.min(Math.max(wPlane * tPlane + (1.0 - wPlane) * tOrigin, 0.0), 40.0);

      const basePx256 = camera.baseScale256 * (Math.min(camera.width, camera.height) / 256);
      const maxEffZoom = isOrthoOnly
        ? camera.zoom
        : focalPx / Math.max(nearClip * 0.35 * basePx256, 1e-6);

      for (let lIdx = 0; lIdx < CLIPMAP_LEVELS.length && out.length < maxNewCells; lIdx++) {
        const lt = CLIPMAP_LEVELS[lIdx]!;
        if (maxEffZoom <= lt.zOn * 0.85) break;
        const cs = lt.cellSize;
        let fx = baseFx;
        let fy = baseFy;
        let fz = baseFz;
        if (!isOrthoOnly) {
          // Lock octree shells strictly to camera eye (`wRemote == 0`) anywhere inside or near the galaxy disc (`dGalEye <= 1.15 * cs`),
          // guaranteeing 100% SO(3) camera-look rotation invariance and zero octree focus-jump star popping!
          const wRemote = smoothstep01(1.15 * cs, 2.40 * cs, dGalEye);
          const tFocus = wRemote * tRayTarget;
          fx = eyeX + tFocus * fwdX;
          fy = eyeY + tFocus * fwdY;
          fz = eyeZ + tFocus * fwdZ;
        }
        const dFocusEye = Math.hypot(fx - eyeX, fy - eyeY, fz - eyeZ);
        const fScale = isOrthoOnly
          ? scalePx
          : focalPx / Math.max(Math.max(dFocusEye, 1.05 * cs), nearClip);
        const focusCellPx = fScale * cs;
        if (focusCellPx < 20.0) break;
        if ((isOrthoOnly || dFocusEye > 2.2 * cs) && focusCellPx > 3200.0) continue;
        if (!isOrthoOnly && 1.96 * cs <= nearClip * 0.35) break;

        const cix = Math.floor(fx / cs);
        const ciy = Math.floor(fy / cs);
        const ciz = Math.floor(fz / cs);
        let hasBulgeLobe = false;
        if (!isOrthoOnly && lIdx <= 3 && dGalEye < 0.45 && tOrigin > 1.10 * cs && tOrigin < 3.6) {
          const bOrigin = Math.hypot(eyeX + tOrigin * fwdX, eyeY + tOrigin * fwdY, eyeZ + tOrigin * fwdZ);
          const bulgeCellPx = (focalPx / Math.max(tOrigin, nearClip)) * cs;
          hasBulgeLobe = bOrigin < 1.35 && bulgeCellPx >= 26.0 && bulgeCellPx <= 2900.0;
        }
        const nLobes = hasBulgeLobe ? 2 : 1;
        for (let lobe = 0; lobe < nLobes && out.length < maxNewCells; lobe++) {
          const lFx = lobe === 0 ? fx : 0.0;
          const lFy = lobe === 0 ? fy : 0.0;
          const lFz = lobe === 0 ? fz : 0.0;
          const lCix = lobe === 0 ? cix : 0;
          const lCiy = lobe === 0 ? ciy : 0;
          const lCiz = lobe === 0 ? ciz : 0;
          for (let oIdx = 0; oIdx < SORTED_CELL_OFFSETS_5X5X5.length && out.length < maxNewCells; oIdx++) {
            const off = SORTED_CELL_OFFSETS_5X5X5[oIdx]!;
            const ix = lCix + off[0];
            const iy = lCiy + off[1];
            const iz = lCiz + off[2];
            if (lobe === 1 && Math.abs(ix - cix) <= 2 && Math.abs(iy - ciy) <= 2 && Math.abs(iz - ciz) <= 2) {
              continue;
            }
            const bx = Math.max(ix * cs - lFx, 0.0, lFx - (ix + 1) * cs);
            const by = Math.max(iy * cs - lFy, 0.0, lFy - (iy + 1) * cs);
            const bz = Math.max(iz * cs - lFz, 0.0, lFz - (iz + 1) * cs);
            if (bx * bx + by * by + bz * bz >= 3.8416 * cs * cs) continue;
            const key53 = encodeCellKey53(lt.level, ix, iy, iz);
            if (seen.has(key53)) continue;
            seen.add(key53);
            const { block, sourceAnchors } = this.getOrGenerateOctreeCell(lt.level, ix, iy, iz, cs);
            const copy = new Float32Array(new ArrayBuffer(block.byteLength));
            copy.set(block);
            out.push({ key53, buffer: copy.buffer,
              ...(sourceAnchors ? { sourceAnchors: sourceAnchors.slice().buffer } : {}) });
          }
        }
      }
    }
    return out;
  }

  getCachedKeyList(maxKeys = 3000): number[] {
    const out: number[] = [];
    for (const k of this.cellCache.keys()) {
      out.push(k);
      if (out.length >= maxKeys) break;
    }
    return out;
  }

  getModelKey(): string {
    return this.modelKey;
  }

  private buildAnchorSpatialGrid(anchors: readonly ClusterNebulaAnchor[]): void {
    this.anchorBuckets.clear();
    this.youngAnchorIds.clear();
    const inv = this.anchorGridInv;
    for (let i = 0; i < anchors.length; i++) {
      const a = anchors[i]!;
      if (this.trackYoungAnchors && a.kind === 1) this.youngAnchorIds.set(a, i);
      const reach = Math.max(a.radius * 3.5, 0.04);
      const x0 = Math.floor((a.x - reach) * inv);
      const x1 = Math.floor((a.x + reach) * inv);
      const y0 = Math.floor((a.y - reach) * inv);
      const y1 = Math.floor((a.y + reach) * inv);
      const z0 = Math.floor((a.z - reach) * inv);
      const z1 = Math.floor((a.z + reach) * inv);
      for (let bz = z0; bz <= z1; bz++) {
        for (let by = y0; by <= y1; by++) {
          for (let bx = x0; bx <= x1; bx++) {
            const key = encodeCellKey53(1, bx, by, bz);
            let list = this.anchorBuckets.get(key);
            if (!list) {
              list = [];
              this.anchorBuckets.set(key, list);
            }
            if (list.length < 24) list.push(a);
          }
        }
      }
    }
  }

  private queryNearbyAnchors(
    cx: number,
    cy: number,
    cz: number,
    halfDiag: number,
    out: ClusterNebulaAnchor[],
  ): number {
    out.length = 0;
    if (this.anchorBuckets.size === 0) return 0;
    const inv = this.anchorGridInv;
    const key = encodeCellKey53(1, Math.floor(cx * inv), Math.floor(cy * inv), Math.floor(cz * inv));
    const list = this.anchorBuckets.get(key);
    if (!list) return 0;
    for (let i = 0; i < list.length; i++) {
      const a = list[i]!;
      const maxD = a.radius * 3.5 + halfDiag;
      const dx = a.x - cx;
      const dy = a.y - cy;
      const dz = a.z - cz;
      if (dx * dx + dy * dy + dz * dz <= maxD * maxD) {
        out.push(a);
      }
    }
    return out.length;
  }

  /** Build persistent Level-0 galaxy-wide resolved star granulation once per model change. */
  setModel(
    modelKey: string,
    ctx: GalaxyStructureContext,
    resolvedStarLum1e6LsunR: number,
  ): { baseStars: Float32Array<ArrayBuffer>; baseCount: number } {
    if (modelKey === this.modelKey && this.ctx) {
      return { baseStars: this.baseStarsBuf, baseCount: this.baseStarCount };
    }
    this.modelKey = modelKey;
    this.ctx = ctx;
    this.cellCache.clear();
    this.cellDeferredKeys.clear();
    this.cellBornTick.clear();
    this.prevCopiedCount = -1;
    this.lastPoseKey = '';
    this.lastMemoStats = null;
    this.buildAnchorSpatialGrid(ctx.anchors);

    const p = ctx.params;
    if (
      p.enableCameraStars === false ||
      p.scaffoldOnly ||
      p.subjectMode === 'star' ||
      p.subjectMode === 'artefact' ||
      resolvedStarLum1e6LsunR <= 0
    ) {
      this.mergerVol = null;
      this.baseStarsBuf = new Float32Array(new ArrayBuffer(0));
      this.baseStarCount = 0;
      return { baseStars: this.baseStarsBuf, baseCount: 0 };
    }

    const dynMerger = isDynamicalMergerEnabled(p) ? evaluateDynamicalMerger(p) : null;
    this.mergerVol = dynMerger ? buildMergerDensityVolume(ctx, dynMerger) : null;

    const isScrub = p.nStellar > 1800 && p.nStellar <= 3500;
    const budgets = tierBudgets(p.qualityTier, isScrub);
    const rawTarget = p.nStellar < 1000 ? 0 : budgets.baseResolvedStars;
    // Smooth C1 star count scaling across wEllip (ZERO knots < 0.12 or bulge > 0.80 6.25x jump!)
    const sfSignal = Math.min(
      1.0,
      Math.max(p.knots, (p.polarRing ?? 0) * 0.7, (p.collisionalRing ?? 0) * 0.8),
    );
    const ellipMult = 0.22 + 0.78 * smoothstep01(0.0, 0.45, sfSignal);
    const countMult = ctx.wEllip * ellipMult + (1.0 - ctx.wEllip) * 1.0;
    const nStars = Math.round(rawTarget * countMult);

    if (nStars <= 0) {
      this.baseStarsBuf = new Float32Array(new ArrayBuffer(0));
      this.baseStarCount = 0;
      return { baseStars: this.baseStarsBuf, baseCount: 0 };
    }

    const writer = new SplatBufferWriter(nStars);
    const seed = p.seed >>> 0;

    const rEffBulge = Math.max(p.bulgeSize * (1.0 + 0.45 * ctx.wEllip), 0.06);
    const mgeShells = solveSersicMge15(p.sersicN, rEffBulge, p.coreBreak ?? 0);
    const mgeCdf = new Float64Array(mgeShells.length);
    let cdfAcc = 0;
    for (let k = 0; k < mgeShells.length; k++) {
      cdfAcc += mgeShells[k]!.lumFrac;
      mgeCdf[k] = cdfAcc;
    }

    const scratch = ensureBaseStarScratch(nStars);
    let wSum = 0;

    const sep = p.mergerSep ?? 0;
    const sepStr = smoothstep01(0.0, 0.45, sep);
    const coll = Math.min(Math.max(p.collisionalRing ?? 0, 0), 1.0);
    const ram = Math.min(Math.max(p.ramPressure ?? 0, 0), 1.0);
    const polar = Math.min(Math.max(p.polarRing ?? 0, 0), 1.0);
    const knotsCont = Math.min(Math.max(p.knots, 0.0), 1.0);
    const bulgeShare = ctx.wEllip * (1.0 - 0.45 * polar) + (1.0 - ctx.wEllip) * p.bulge * 0.30;

    let mergerGasStarCdf: Float64Array | null = null;
    if (dynMerger && dynMerger.gasTracers.length > 0) {
      const gt = dynMerger.gasTracers;
      mergerGasStarCdf = new Float64Array(gt.length);
      let acc = 0.0;
      for (let k = 0; k < gt.length; k++) {
        const tr = gt[k]!;
        const outerFade = tr.tidalStretch > 1.50 && !tr.isTdg && tr.shock < 0.08 ? 0.04 : 1.0;
        const wG =
          (0.16 + 3.4 * tr.shock + (tr.isTdg ? 2.8 : 0.0) + (tr.inNuclearInflow ? 1.8 : 0.0)) *
          Math.min(Math.max(tr.gasDens * 0.55, 0.35), 2.5) *
          outerFade;
        acc += Math.max(wG, 1e-5);
        mergerGasStarCdf[k] = acc;
      }
      const inv = 1.0 / Math.max(acc, 1e-9);
      for (let k = 0; k < gt.length; k++) mergerGasStarCdf[k] = mergerGasStarCdf[k]! * inv;
    }

    for (let i = 0; i < nStars; i++) {
      const [h0, h1, h2, h3] = pcg4d(seed, STREAM_OCTREE_BASE, i, 0);
      const [h4, h5, h6, h7] = pcg4d(seed, STREAM_OCTREE_BASE, i, 1);
      const u0 = u32ToF01(h0);
      const u1 = Math.max(u32ToF01(h1), 1e-6);
      const u2 = Math.max(u32ToF01(h2), 1e-6);
      const u3 = u32ToF01(h3);
      const g1 = boxMullerF32(Math.max(u32ToF01(h4), 1e-6), u32ToF01(h5));
      const g2 = boxMullerF32(Math.max(u32ToF01(h6), 1e-6), u32ToF01(h7));

      let x = 0;
      let y = 0;
      let z = 0;
      let w = 1.0;
      let age = 8.5;
      let logZ = 0.0;
      let comp: number = SplatComponent.DISC;

      if (dynMerger) {
        const sc = dynMerger.scaleFactor;
        const youngGasShare =
          mergerGasStarCdf && dynMerger.gasTracers.length > 0
            ? 0.42 * Math.max(knotsCont, 0.16)
            : 0.0;
        if (mergerGasStarCdf && u0 < youngGasShare) {
          // Young sapphire OB supergiants sampled strictly along shocked gas filaments, arms & TDG condensations!
          const uPick = u0 / Math.max(youngGasShare, 1e-5);
          let lo = 0;
          let hi = mergerGasStarCdf.length - 1;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (mergerGasStarCdf[mid]! < uPick) lo = mid + 1;
            else hi = mid;
          }
          const tr = dynMerger.gasTracers[lo]!;
          const segOk = tr.segLen <= 0.36 * sc;
          const bx = segOk ? tr.x + u1 * (tr.nextX - tr.x) : tr.x;
          const by = segOk ? tr.y + u1 * (tr.nextY - tr.y) : tr.y;
          const bz = segOk ? tr.z + u1 * (tr.nextZ - tr.z) : tr.z;
          x = bx + g1 * 0.017 * sc;
          y = by + g2 * 0.017 * sc;
          z = bz + (u3 - 0.5) * 0.018 * sc;
          age = tr.shock > 0.25 || tr.isTdg ? 6.38 + 0.72 * u3 : 6.55 + 1.05 * u3;
          w = sampleStarPowerLawLf(u2, age);
          comp = tr.tidalStretch > 1.5 ? SplatComponent.TIDAL : SplatComponent.DISC;
          logZ = tr.gal === 0 ? 0.02 : -0.20;
        } else {
          // Older disc / tidal-tail / bulge RGB & AGB giants sampled continuously from Lagrangian sheets & MGE cores!
          const uRem = (u0 - youngGasShare) / Math.max(1.0 - youngGasShare, 1e-5);
          const qFrac = dynMerger.gals[1].mass / (1.0 + dynMerger.gals[1].mass);
          const gIdx: 0 | 1 = ((i * 0.61803398875) % 1.0) < qFrac ? 1 : 0;
          const G = dynMerger.gals[gIdx];
          const core = gIdx === 0 ? dynMerger.core0 : dynMerger.core1;
          const sh = dynMerger.sheets.find((s) => s.gal === gIdx);
          if (!sh || G.type === 'elliptical' || uRem < G.bulgeFrac) {
            let shIdx = 0;
            while (shIdx < mgeCdf.length - 1 && u1 > mgeCdf[shIdx]!) shIdx++;
            const sig = mgeShells[shIdx]!.sigma * Math.sqrt(G.mass) * sc * 0.92;
            const gZ = boxMullerF32(u2, Math.max(u3, 1e-6));
            x = core[0] + g1 * sig;
            y = core[1] + g2 * sig * 0.88;
            z = core[2] + gZ * sig * 0.78;
            age = 9.82 + 0.28 * u3;
            w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age);
            comp = SplatComponent.BULGE;
            logZ = gIdx === 0 ? 0.06 : -0.16;
          } else {
            const uSheet = (uRem - G.bulgeFrac) / Math.max(1.0 - G.bulgeFrac, 1e-5);
            let lo = 0;
            let hi = sh.quadCdf.length - 1;
            while (lo < hi) {
              const mid = (lo + hi) >> 1;
              if (sh.quadCdf[mid]! < uSheet) lo = mid + 1;
              else hi = mid;
            }
            const pt = sampleMergerLagrangianSheet(sh, lo, u1, u2, sc);
            x = pt.x + pt.nx * (g1 * 0.011 * sc);
            y = pt.y + pt.ny * (g1 * 0.011 * sc);
            z = pt.z + pt.nz * (g1 * 0.011 * sc);
            age = pt.tidalStretch > 1.38 ? 8.85 + 1.15 * u3 : 8.45 + 1.35 * u3 - 0.55 * pt.armWeight;
            w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age) * (pt.torn ? 0.35 : 1.0);
            comp = pt.tidalStretch > 1.45 ? SplatComponent.TIDAL : SplatComponent.DISC;
            logZ = gIdx === 0 ? 0.02 : -0.20;
          }
        }
      } else if (u0 < bulgeShare) {
        let shIdx = 0;
        while (shIdx < mgeCdf.length - 1 && u1 > mgeCdf[shIdx]!) shIdx++;
        const sig = mgeShells[shIdx]!.sigma;
        const qFlat = Math.min(Math.max(p.bulgeFlat, 0.22), 1.0);
        const gZ = boxMullerF32(u2, Math.max(u3, 1e-6));
        const lx = g1 * sig;
        const ly = g2 * sig * (p.prolate ? qFlat : 0.93);
        const lz = gZ * sig * (p.prolate ? qFlat * 0.96 : qFlat);
        const cB = Math.cos(ctx.barAngleRad);
        const sB = Math.sin(ctx.barAngleRad);
        x = cB * lx - sB * ly;
        y = sB * lx + cB * ly;
        z = lz;
        age = 9.82 + 0.28 * u3;
        logZ = Math.max(-1.2, 0.14 - 0.24 * Math.log10(Math.max(sig / rEffBulge, 0.05)));
        w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age);
        comp = SplatComponent.BULGE;
      } else {
        const uSub = (u0 - bulgeShare) / Math.max(1.0 - bulgeShare, 1e-5);
        const collShare = 0.45 * coll;
        const sepShare = 0.34 * sepStr;
        const polarShare = 0.38 * polar;

        if (collShare > 1e-4 && uSub < collShare) {
          // Off-centre eccentric Cartwheel resolved stars (`cxRim = +0.24, cyRim = -0.09, qRim = 0.85, paRim = 0.34`)!
          const cxRim = 0.24;
          const cyRim = -0.09;
          const rRimBase = 2.34;
          const qRim = 0.85;
          const paRim = 0.34;
          const cPa = Math.cos(paRim);
          const sPa = Math.sin(paRim);
          const phi = 2 * Math.PI * u1;
          if (u2 < 0.74) {
            const dr = 0.32 * Math.pow(u3, 1.5);
            const rLoc = rRimBase - dr + g1 * 0.036 + 0.04 * Math.sin(3.0 * phi + 1.1);
            const lx = rLoc * Math.cos(phi);
            const ly = rLoc * qRim * Math.sin(phi);
            x = cxRim + cPa * lx - sPa * ly;
            y = cyRim + sPa * lx + cPa * ly;
            age = 6.42 + 2.1 * dr;
          } else {
            const r = 0.56 + u3 * 1.72;
            x = cxRim * u3 + r * Math.cos(phi);
            y = cyRim * u3 + r * qRim * Math.sin(phi);
            age = 8.55 + 0.9 * u3;
          }
          z = g2 * 0.024;
          logZ = -0.25;
          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age);
          comp = SplatComponent.RING;
        } else if (sepShare > 1e-4 && uSub < collShare + sepShare) {
          const sepSafe = Math.max(sep, 0.35);
          const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
          const cx = sepSafe * Math.cos(mAng);
          const cy = sepSafe * Math.sin(mAng);
          const cz = sepSafe * 0.16 * Math.sin(mAng * 1.5);
          const compScale =
            Math.sqrt(Math.min(Math.max(p.mergerMassRatio ?? 0.55, 0.15), 1.0)) * 0.78;
          if (u3 < 0.32) {
            const isT1 = i % 2 === 0;
            const s = u1;
            const launch = isT1 ? mAng + Math.PI * 0.85 : mAng - 0.22;
            const sweep = launch + (isT1 ? 1.55 : -1.45) * Math.pow(s, 0.85);
            const rad = (0.65 + 3.8 * Math.pow(s, 1.08)) * (isT1 ? 1 : 0.92);
            x = (isT1 ? 0 : cx) + rad * Math.cos(sweep) + g1 * 0.11;
            y = (isT1 ? 0 : cy) + rad * Math.sin(sweep) + g2 * 0.11;
            z = (isT1 ? 0 : cz) + (isT1 ? 0.55 : -0.62) * s * (1.2 - 0.5 * s);
            age = 8.4 + 1.1 * s;
          } else {
            const r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.46 * compScale, 2.3 * compScale);
            const phi = 2 * Math.PI * u3;
            const tiltC = 0.58;
            const ly = r * Math.sin(phi);
            const lz = g2 * 0.03 * compScale;
            x = cx + r * Math.cos(phi);
            y = cy + Math.cos(tiltC) * ly - Math.sin(tiltC) * lz;
            z = cz + Math.sin(tiltC) * ly + Math.cos(tiltC) * lz;
            age = 6.7 + 2.6 * u2;
          }
          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age);
        } else if (polarShare > 1e-4 && uSub < collShare + sepShare + polarShare) {
          const tilt = ((p.polarTiltDeg ?? 84) * Math.PI) / 180;
          const r = 1.48 + 0.86 * u2;
          const armP = (i % 2) * Math.PI + 3.2 * Math.log(Math.max(r / 1.5, 0.2));
          const phi = u1 < 0.65 ? armP + g1 * 0.22 : 2 * Math.PI * u1;
          const ly = r * Math.sin(phi);
          const lz = 0.06 * (r - 1.5) * Math.sin(phi) + g2 * 0.032;
          x = r * Math.cos(phi);
          y = Math.cos(tilt) * ly - Math.sin(tilt) * lz;
          z = Math.sin(tilt) * ly + Math.cos(tilt) * lz;
          age = 6.8 + 1.8 * u3;
          logZ = -0.35;
          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age);
          comp = SplatComponent.RING;
        } else {
          let r = Math.min(-(Math.log(u1) + Math.log(u2)) * 0.56, 4.4);
          let phi = 2 * Math.PI * u3;
          const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0.0), 1.0), 0.72);
          const aPos = smoothstep01(0.0, 0.38, Math.max(p.armStrength, 0.0));
          let inArm = false;
          let usedHubPos = false;

          if (ctx.armsEff > 0 && (p.irregularMode ?? 0) < 0.35 && (i % 100) < 64) {
            const rMin = 0.12 + ctx.wBar * (barTipRadius(ctx) - 0.12);
            if ((i % 100) < 36 && ctx.sfComplexes.length > 0 && aPos > 0.05) {
              // 56% of spiral-arm supergiant stars cluster inside shared Soneira-Peebles SF hubs (zero uniform bead ribbons!)
              const hub = sampleSfComplexHub(ctx, u1)!;
              const kin = evalSpiralKinematics(ctx, hub.rShock);
              const tMyr = 3.0 + 36.0 * u0;
              const phiHub = hub.phiShock + kin.driftPerUnitTime * (0.22 + tMyr * 0.032);
              const hx = hub.rShock * Math.cos(phiHub);
              const hy = hub.rShock * Math.sin(phiHub);
              const uEff = Math.max(u2, 0.11);
              const rLoc = Math.min(
                0.46 * hub.radius * Math.sqrt(Math.max(Math.pow(uEff, -1.15) - 1.0, 0.0)),
                2.8 * hub.radius,
              );
              const ageDisp = 0.0028 * Math.pow(tMyr, 0.85);
              const ctH = Math.cos(hub.tangentAngle);
              const stH = Math.sin(hub.tangentAngle);
              const dPar = rLoc * Math.cos(2.0 * Math.PI * u3) * 1.55 + g1 * (hub.radius * 0.25 + ageDisp);
              const dPerp = rLoc * Math.sin(2.0 * Math.PI * u3) * 0.70 + g2 * (hub.radius * 0.20 + ageDisp);
              const tx = hx + ctH * dPar - stH * dPerp;
              const ty = hy + stH * dPar + ctH * dPerp;
              const rHubPt = Math.max(Math.hypot(tx, ty), 0.08);
              const phiHubPt = Math.atan2(ty, tx);
              phi = phi + aPos * wrapAnglePi(phiHubPt - phi);
              r = rHubPt;
              x = r * Math.cos(phi);
              y = r * Math.sin(phi);
              inArm = true;
              usedHubPos = true;
            } else {
              // Shifted Freeman (1970) exponential disc Gamma(2, 0.52) starting smoothly at rMin:
              // eliminates Math.max(rMin, r) boundary ring at r=0.16 while keeping true inner-disc concentration!
              r = rMin + Math.min(-(Math.log(u1) + Math.log(u2)) * 0.52, 3.55 - Math.min(rMin, 2.5));
              const armK = i % ctx.armsEff;
              const kin = evalSpiralKinematics(ctx, r);
              const tMyr = 4.0 + 38.0 * u0;
              const phaseTarget = kin.dustPhaseRad + kin.driftPerUnitTime * (0.24 + tMyr * 0.03);
              const scatter = ((0.048 + 0.125 * p.flocc) / Math.max(ctx.armsEff * 0.5, 1)) * (1.7 - 0.7 * aBlend);
              const phiArm = spiralArmAngleAtR(ctx, armK, r, phaseTarget) + g1 * scatter;
              phi = phi + aPos * wrapAnglePi(phiArm - phi);
              inArm = aPos > 0.05;
            }
          } else if (p.bar > 1e-3 && uSub < collShare + sepShare + polarShare + 0.18 * p.bar) {
            const bLen = Math.max(p.barLen, 0.25);
            const lx = (2 * u1 - 1) * bLen;
            const ly = g1 * 0.13 * bLen;
            x = Math.cos(ctx.barAngleRad) * lx - Math.sin(ctx.barAngleRad) * ly;
            y = Math.sin(ctx.barAngleRad) * lx + Math.cos(ctx.barAngleRad) * ly;
            r = Math.hypot(x, y);
            phi = Math.atan2(y, x);
            comp = SplatComponent.BAR;
          }

          if ((p.lopsidedM1 ?? 0) > 1e-3 && comp === SplatComponent.DISC) {
            r *= 1.0 + (p.lopsidedM1 ?? 0) * 0.38 * Math.tanh(r) * Math.cos(phi - 0.6);
            usedHubPos = false;
          }

          if (comp !== SplatComponent.BAR && !usedHubPos) {
            x = r * Math.cos(phi);
            y = r * Math.sin(phi);
          }
          const zScale = inArm ? Math.max(p.thick * 0.34, 0.014) : Math.max(p.thick * 0.62, 0.018);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * zScale;

          const [baseAge, baseZ, qGate] = evalTngStellarPopulation(
            ctx,
            r,
            Math.abs(g2) * zScale,
            inArm ? 0.85 * aBlend : 0.04,
            u0,
          );
          logZ = baseZ;
          const uHr = u32ToF01(h0 ^ h5);
          // Short-lived (<25 Myr) sapphire OB supergiants stay strictly confined to spiral arms (<1% inter-arm runaways),
          // while phase-mixed (150 Myr - 1.2 Gyr) warm-white/golden A/F & red-clump giants populate the whole thin disc!
          const youngGate = knotsCont * qGate;
          const interArmOb = 0.010 * Math.exp(-r * 1.05);
          const armObProb = (inArm ? 0.60 * aBlend : interArmOb) * youngGate;
          const bStarProb = armObProb + (inArm ? 0.25 * youngGate : 0.30 * qGate);

          if (comp === SplatComponent.BAR) {
            age = 9.45 + 0.55 * uHr;
          } else if (uHr < armObProb) {
            age = 6.38 + 0.95 * (uHr / Math.max(armObProb, 1e-4));
          } else if (uHr < bStarProb) {
            const uInterm = (uHr - armObProb) / Math.max(bStarProb - armObProb, 1e-4);
            age = inArm ? 7.35 + 1.05 * uInterm : 7.58 + 1.02 * uInterm;
          } else if (uHr < 0.68) {
            age = Math.min(baseAge, 8.75 + 0.72 * uHr);
          } else {
            age = 9.6 + 0.42 * (uHr - 0.68);
          }

          // Physics fix: ICM ram pressure displaces ONLY collisional gas-born young stars (<80 Myr)!
          if (ram > 1e-4 && age < 7.9 && r > 1.02) {
            const windDot = Math.cos(phi - ctx.ramAngleRad);
            if (windDot > 0) {
              const tail = ram * 0.92 * Math.pow(r - 1.0, 1.2) * windDot * (1.0 - smoothstep01(7.2, 7.9, age));
              x += Math.cos(ctx.ramAngleRad) * tail;
              y += Math.sin(ctx.ramAngleRad) * tail;
              z -= 0.14 * tail;
            }
          }

          const barGap = comp === SplatComponent.DISC ? evalBarSweptGap(ctx, x, y) : 1.0;
          w = sampleStarPowerLawLf(u32ToF01(h2 ^ h6), age) * (1.0 + 0.35 * aBlend * (inArm ? 1 : 0)) * barGap;
        }
      }

      const o = i * BASE_STAR_STRIDE;
      scratch[o + 0] = x;
      scratch[o + 1] = y;
      scratch[o + 2] = z;
      scratch[o + 3] = w;
      scratch[o + 4] = age;
      scratch[o + 5] = logZ;
      scratch[o + 6] = comp;
      scratch[o + 7] = i;
      wSum += w;
    }

    if (wSum > 1e-12) {
      // Exact single-pass power-law LF normalization (`sum(lum1e6Lsun) === resolvedStarLum1e6LsunR` to 0.0000%):
      // Preserves the full 3,000:1 stellar luminosity hierarchy without clamping 95% of stars to a flat ceiling!
      const scaleNorm = resolvedStarLum1e6LsunR / wSum;

      for (let i = 0; i < nStars; i++) {
        const o = i * BASE_STAR_STRIDE;
        const age = scratch[o + 4] ?? 9.2;
        const w = scratch[o + 3] ?? 0;
        const finalLum = w * scaleNorm;
        writer.emit({
          x: scratch[o + 0] ?? 0,
          y: scratch[o + 1] ?? 0,
          z: scratch[o + 2] ?? 0,
          sx: 0.0005,
          sy: 0.0005,
          sz: 0.0005,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: Math.max(finalLum, 1e-9),
          u0: age,
          u1: scratch[o + 5] ?? 0,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: age < 7.5 ? 1 : 0,
          component: scratch[o + 6] ?? SplatComponent.DISC,
          archetype: SplatArchetype.POINT_STAR,
          provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
          hierarchyLevel: 0,
          seedId: 200000 + (scratch[o + 7] ?? i),
        });
      }
    }

    this.baseStarsBuf = writer.buf.subarray(
      0,
      writer.count * RADIATIVE_SPLAT_3D_FLOATS,
    ) as Float32Array<ArrayBuffer>;
    this.baseStarCount = writer.count;
    return { baseStars: this.baseStarsBuf, baseCount: this.baseStarCount };
  }

  private readonly nearbyAnchorScratch: ClusterNebulaAnchor[] = [];

  private getOrGenerateOctreeCell(
    level: number,
    ix: number,
    iy: number,
    iz: number,
    cellSize: number,
  ): { block: Float32Array; sourceAnchors?: Int32Array; hit: boolean } {
    const key53 = encodeCellKey53(level, ix, iy, iz);
    const existing = this.cellCache.get(key53);
    if (existing) {
      this.cellCache.delete(key53);
      this.cellCache.set(key53, existing);
      return { block: existing.block, sourceAnchors: existing.sourceAnchors, hit: true };
    }

    const ctx = this.ctx!;
    const p = ctx.params;
    const seed = p.seed >>> 0;
    const minX = ix * cellSize;
    const minY = iy * cellSize;
    const minZ = iz * cellSize;
    const maxZ = minZ + cellSize;
    const cx = minX + 0.5 * cellSize;
    const cy = minY + 0.5 * cellSize;
    const cz = minZ + 0.5 * cellSize;

    const rMid = Math.hypot(cx, cy);
    const phiMid = Math.atan2(cy, cx);
    const zMidplane = evalDiscWarpZ(ctx, rMid, phiMid);
    const zProbe = Math.min(Math.max(zMidplane, minZ), maxZ);
    const peakDens = evalLocalGalaxyDensity3D(ctx, cx, cy, zProbe, this.mergerVol);

    const nearby = this.nearbyAnchorScratch;
    const nAnchors =
      level >= 3 ? this.queryNearbyAnchors(cx, cy, cz, 0.87 * cellSize, nearby) : 0;

    if (peakDens.totalDens < 0.012 && peakDens.dustDens < 0.020 && nAnchors === 0) {
      this.insertCache(key53, EMPTY_CELL_F32);
      return { block: EMPTY_CELL_F32, hit: false };
    }

    const cellHash = hashCellKey(level, ix, iy, iz);
    const hzDisc = Math.max(p.thick * 0.62, 0.018);
    const slabFill = Math.min(1.0, (2.2 * hzDisc) / Math.max(cellSize, 1e-5));
    const effectiveDens = peakDens.totalDens * (0.35 + 0.65 * slabFill);
    // Multiscale volume-density taper at sub-50 pc shells (level >= 7): keeps S3-S5 (L1..L6) densely populated
    // while preventing sub-parsec L8..L15 cells from exceeding physical parsec density or flooding the camera near-plane!
    const subParsecVolTaper = level <= 6 ? 1.0 : Math.max(0.06, Math.pow(0.58, level - 6));
    const fieldTargetStars = Math.min(76, Math.max(0, Math.round(effectiveDens * 68 * subParsecVolTaper)));
    const anchorTargetStars =
      nAnchors > 0 ? Math.min(38, Math.max(2, Math.round(nAnchors * (level >= 6 ? 14 : 11) * Math.max(subParsecVolTaper, 0.25)))) : 0;
    const targetStars = fieldTargetStars + anchorTargetStars;

    // Fine shear-aligned dark Bok globules, H II proplyds, SNRs & blue reflection nebulae at levels 4..9 (tapered at sub-parsec >=8):
    const cloudVolTaper = level <= 6 ? 1.0 : level <= 9 ? 0.5 : 0.0;
    const maxDustInCell =
      level >= 4 && cloudVolTaper > 0 && p.enableFractalDust !== false && p.dust > 1e-3 && peakDens.dustDens > 0.07
        ? Math.min(4, Math.ceil(peakDens.dustDens * 2.1 * cloudVolTaper))
        : 0;
    const maxHiiInCell =
      level >= 4 && cloudVolTaper > 0 && p.enableHiiNebulae !== false && (peakDens.sfFrac > 0.15 || nAnchors > 0)
        ? Math.min(4, Math.ceil((peakDens.sfFrac * 2.4 + (nAnchors > 0 ? 1 : 0)) * cloudVolTaper))
        : 0;
    const maxReflInCell =
      level >= 4 && level <= 8 && p.dust > 0.05 && peakDens.sfFrac > 0.12 && peakDens.dustDens > 0.10 ? 1 : 0;

    const totalCap = targetStars * 2 + maxDustInCell + maxHiiInCell + maxReflInCell;
    if (totalCap <= 0) {
      this.insertCache(key53, EMPTY_CELL_F32);
      return { block: EMPTY_CELL_F32, hit: false };
    }

    const writer = new SplatBufferWriter(totalCap);
    const sourceAnchors = this.trackYoungAnchors ? new Int32Array(totalCap).fill(-1) : undefined;
    const levelLumScale = (p.intrinsicLum1e6LsunR / 18000) * 0.072 * Math.pow(3.03, -level);
    const dispLvl = Math.min(level, 7);

    // 1A. Resolved King/Plummer Globular Cluster Stars & EFF Fractal OB Cluster Stars around L0 Anchors!
    let anchorEmitted = 0;
    for (let aIdx = 0; aIdx < nAnchors && anchorEmitted < anchorTargetStars; aIdx++) {
      const anc = nearby[aIdx]!;
      const owner = sourceAnchors ? this.youngAnchorIds.get(anc) ?? -1 : -1;
      const perAnc = Math.ceil(anchorTargetStars / nAnchors);
      for (let s = 0; s < perAnc && anchorEmitted < anchorTargetStars; s++) {
        const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 60 + level, aIdx * 32 + s, 0);
        const [h4, h5] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 60 + level, aIdx * 32 + s, 1);
        const uR = Math.min(Math.max(u32ToF01(h0), 0.035), 0.999);
        const uCos = 2.0 * u32ToF01(h1) - 1.0;
        const phi = 2.0 * Math.PI * u32ToF01(h2);
        const uCmd = u32ToF01(h3);
        const uLum = u32ToF01(h4);

        let rDraw = 0;
        let age = anc.logAge;
        let logZ = anc.logZ;
        let lumMult = 1.0;

        if (anc.kind === 0) {
          // Analytical 3D Plummer / King Globular Cluster draw + CMD (72% RGB, 22% BHB, 6% Central Blue Stragglers)!
          const rCore = Math.max(anc.radius * 0.28, cellSize * 0.06);
          rDraw = Math.min(rCore / Math.sqrt(Math.max(Math.pow(uR, -0.6667) - 1.0, 0.01)), anc.radius * 3.4);
          const hbBlueFrac = anc.logZ < -0.8 ? 0.26 : 0.14;
          if (uCmd < 0.06) {
            // Mass-segregated central Blue Straggler!
            rDraw *= 0.44;
            age = 7.55 + 0.35 * uLum;
            lumMult = 1.35;
          } else if (uCmd < 0.06 + hbBlueFrac) {
            // Hot Blue Horizontal Branch star (M13 / Omega Cen signature sapphire-white halo stars!)
            age = 7.88 + 0.45 * uLum;
            lumMult = 0.85;
          } else {
            // Warm Golden-Amber Red Giant Branch / Subgiant
            age = 9.95 + 0.16 * uLum;
            lumMult = 0.45 + 1.65 * Math.pow(uLum, 2.2);
          }
        } else {
          // Elson-Fall-Freeman (1987, gamma=2.5) Young OB / Super-Star Cluster + Trapezia!
          const aCore = Math.max(anc.radius * 0.24, cellSize * 0.05);
          rDraw = Math.min(aCore * Math.sqrt(Math.max(Math.pow(uR, -1.8) - 1.0, 0.005)), anc.radius * 3.2);
          age = Math.max(6.25, anc.logAge + (uCmd - 0.45) * 0.55);
          lumMult = 0.55 + 2.8 * Math.pow(uLum, 2.4);
        }

        const sinTh = Math.sqrt(Math.max(1.0 - uCos * uCos, 0.0));
        const sx = anc.x + rDraw * sinTh * Math.cos(phi);
        const sy = anc.y + rDraw * sinTh * Math.sin(phi);
        const sz = anc.z + rDraw * uCos;
        if (
          sx < minX ||
          sx >= minX + cellSize ||
          sy < minY ||
          sy >= minY + cellSize ||
          sz < minZ ||
          sz >= maxZ
        ) {
          continue;
        }

        const physCeil = anc.kind === 0 ? 0.0028 : maxPhysicalStarLum1e6LsunR(age) * 1.8;
        const rawAnc = levelLumScale * lumMult * (0.18 + 2.4 * Math.pow(uLum, 3.2));
        const rAnc = rawAnc / Math.max(physCeil, 1e-12);
        const lum = physCeil * (rAnc / (1.0 + rAnc));
        if (sourceAnchors) sourceAnchors[writer.count] = owner;
        writer.emit({
          x: sx,
          y: sy,
          z: sz,
          sx: 0.00015,
          sy: 0.00015,
          sz: 0.00015,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: Math.max(lum, 1e-10),
          u0: age,
          u1: logZ,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: age < 8.1 ? 1 : 0,
          component: anc.kind === 0 ? SplatComponent.HALO : SplatComponent.CLUMP,
          archetype: SplatArchetype.POINT_STAR,
          provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
          hierarchyLevel: dispLvl,
          seedId: (cellHash + 4000 + anchorEmitted) >>> 0,
        });
        anchorEmitted++;

        // Visual Binary / Trapezium companion at deep parsec zoom (level >= 7, Duchene & Kraus 2013)!
        const multProb = anc.kind === 0 ? 0.14 : 0.62;
        if (level >= 7 && u32ToF01(h5) < multProb) {
          const sepBin = cellSize * (0.006 + 0.032 * u32ToF01(h4 ^ h1));
          const angBin = 2.0 * Math.PI * u32ToF01(h5 ^ h2);
          const qRatio = 0.25 + 0.65 * u32ToF01(h3 ^ h5);
          const compAge = Math.min(10.0, age + (anc.kind === 0 ? 0.05 : 0.65 * (1.0 - qRatio)));
          if (sourceAnchors) sourceAnchors[writer.count] = owner;
          writer.emit({
            x: sx + sepBin * Math.cos(angBin),
            y: sy + sepBin * Math.sin(angBin),
            z: sz + sepBin * 0.35 * (u32ToF01(h0 ^ h4) - 0.5),
            sx: 0.00015,
            sy: 0.00015,
            sz: 0.00015,
            qx: 0,
            qy: 0,
            qz: 0,
            qw: 1,
            lum1e6Lsun: Math.max(lum * Math.pow(qRatio, 2.1), 1e-10),
            u0: compAge,
            u1: logZ,
            tauV0: 0,
            microDetail: 0,
            dustOrNeb: 0,
            clsId: compAge < 8.1 ? 1 : 0,
            component: anc.kind === 0 ? SplatComponent.HALO : SplatComponent.CLUMP,
            archetype: SplatArchetype.POINT_STAR,
            provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
            hierarchyLevel: dispLvl,
            seedId: (cellHash + 4500 + anchorEmitted) >>> 0,
          });
        }
      }
    }

    // 1B. Field & Elmegreen Fractal Sub-Hub Stars + Deep-Zoom Visual Binaries!
    // Precompute 3 deterministic cell sub-clump hubs for fractal young star groupings (eliminates Poisson salt-and-pepper!)
    const hubs: [number, number, number][] = [];
    for (let h = 0; h < 3; h++) {
      const [hx, hy, hz] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 85, h, 0);
      hubs.push([
        minX + (0.15 + 0.70 * u32ToF01(hx)) * cellSize,
        minY + (0.15 + 0.70 * u32ToF01(hy)) * cellSize,
        Math.min(Math.max(zProbe + (u32ToF01(hz) - 0.5) * cellSize * 0.6, minZ), maxZ),
      ]);
    }

    const maxTrials = fieldTargetStars * 3;
    let starsEmitted = 0;
    for (let trial = 0; trial < maxTrials && starsEmitted < fieldTargetStars; trial++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + level, trial, 0);
      const [h4, h5] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + level, trial, 1);
      const uPop = u32ToF01(h4);

      let x = minX + u32ToF01(h0) * cellSize;
      let y = minY + u32ToF01(h1) * cellSize;
      let z = minZ + u32ToF01(h2) * cellSize;

      // Fractal EFF hub clustering in star-forming spiral arm cells (level >= 3)
      if (level >= 3 && peakDens.sfFrac > 0.18 && uPop < 0.58 * peakDens.sfFrac) {
        const hub = hubs[trial % 3]!;
        const rEffHub = cellSize * 0.09 * Math.sqrt(Math.max(Math.pow(Math.max(u32ToF01(h0), 0.08), -1.6) - 1.0, 0.01));
        const thH = 2.0 * Math.PI * u32ToF01(h1);
        const czH = 2.0 * u32ToF01(h2) - 1.0;
        const szH = Math.sqrt(Math.max(1.0 - czH * czH, 0.0));
        x = Math.min(Math.max(hub[0] + rEffHub * szH * Math.cos(thH), minX), minX + cellSize * 0.999);
        y = Math.min(Math.max(hub[1] + rEffHub * szH * Math.sin(thH), minY), minY + cellSize * 0.999);
        z = Math.min(Math.max(hub[2] + rEffHub * czH * 0.7, minZ), maxZ);
      } else if (
        cellSize > 2.5 * hzDisc &&
        zMidplane >= minZ - hzDisc &&
        zMidplane <= maxZ + hzDisc &&
        (h0 & 3) !== 0
      ) {
        const uLap = u32ToF01(h2) * 2.0 - 1.0;
        const zCand =
          zMidplane +
          Math.sign(uLap) * hzDisc * 0.85 * Math.log(Math.max(1.0 - Math.abs(uLap) * 0.96, 1e-3));
        if (zCand >= minZ && zCand <= maxZ) z = zCand;
      }

      const uAccept = u32ToF01(h3);
      const loc = evalLocalGalaxyDensity3D(ctx, x, y, z, this.mergerVol);
      const acceptProb = loc.totalDens / Math.max(peakDens.totalDens * 1.05, 0.02);
      if (uAccept > acceptProb) continue;

      const uLum = u32ToF01(h5);
      const rCyl = Math.hypot(x, y);
      const [baseAge, logZ, qGateLoc] = evalTngStellarPopulation(ctx, rCyl, Math.abs(z), loc.sfFrac, uPop);
      let age = baseAge;
      const sfCut = loc.sfFrac > 0.05 ? loc.sfFrac * 0.62 : 0.0;
      if (sfCut > 0.0 && uPop < sfCut) {
        age = 6.42 + 1.45 * (uPop / Math.max(sfCut, 1e-3));
      } else if (ctx.wEllip < 0.5 && Math.abs(z) < hzDisc * 1.65 && uPop < sfCut + 0.24 * qGateLoc) {
        age = Math.min(baseAge, 7.68 + 1.08 * ((uPop - sfCut) / Math.max(0.24 * qGateLoc, 1e-3)));
      } else if (uPop > 0.68) {
        age = 9.55 + 0.52 * (uPop - 0.68);
      }
      // Continuous 3.5-decade Kroupa/Chabrier IMF + RGB-tip / AGB / OB-supergiant power-law LF with smooth Eddington roll-off:
      // 96%+ crisp pinpoint/medium stars + continuous giant hierarchy + rare luminous diffraction-spike beacons (zero flat shelf!).
      const supergiantTail =
        uLum > 0.964 ? 26.0 * Math.pow((uLum - 0.964) / 0.036, 2.35) : 0.0;
      const giantBranch = 3.2 * Math.pow(uLum, 6.2);
      const physCeil = maxPhysicalStarLum1e6LsunR(age) * 3.4;
      const rawLum = levelLumScale * (0.085 + 1.15 * Math.pow(uLum, 2.15) + giantBranch + supergiantTail);
      const rEdd = rawLum / Math.max(physCeil, 1e-12);
      const lum = physCeil * (rEdd / (1.0 + rEdd));

      writer.emit({
        x,
        y,
        z,
        sx: 0.00015,
        sy: 0.00015,
        sz: 0.00015,
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: Math.max(lum, 1e-10),
        u0: age,
        u1: logZ,
        tauV0: 0,
        microDetail: 0,
        dustOrNeb: 0,
        clsId: age < 7.6 ? 1 : 0,
        component: SplatComponent.DISC,
        archetype: SplatArchetype.POINT_STAR,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + starsEmitted) >>> 0,
      });
      starsEmitted++;

      // Field / OB visual binary companion at parsec zoom (level >= 8)
      if (level >= 8 && u32ToF01(h3 ^ h4) < (age < 7.8 ? 0.55 : 0.34)) {
        const sepB = cellSize * (0.005 + 0.025 * u32ToF01(h0 ^ h5));
        const angB = 2.0 * Math.PI * u32ToF01(h1 ^ h4);
        const qB = 0.28 + 0.62 * u32ToF01(h2 ^ h5);
        const ageB = Math.min(10.05, age + 0.45 * (1.0 - qB));
        writer.emit({
          x: x + sepB * Math.cos(angB),
          y: y + sepB * Math.sin(angB),
          z: z + sepB * 0.3 * (uPop - 0.5),
          sx: 0.00015,
          sy: 0.00015,
          sz: 0.00015,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: Math.max(lum * Math.pow(qB, 2.2), 1e-10),
          u0: ageB,
          u1: logZ,
          tauV0: 0,
          microDetail: 0,
          dustOrNeb: 0,
          clsId: ageB < 7.6 ? 1 : 0,
          component: SplatComponent.DISC,
          archetype: SplatArchetype.POINT_STAR,
          provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
          hierarchyLevel: dispLvl,
          seedId: (cellHash + 1500 + starsEmitted) >>> 0,
        });
      }
    }

    // 2. Shear-aligned sub-parsec dark Bok globules & filaments (level >= 4)
    for (let k = 0; k < maxDustInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 20 + level, k, 0);
      const x = minX + u32ToF01(h0) * cellSize;
      const y = minY + u32ToF01(h1) * cellSize;
      const z = Math.min(Math.max(zProbe + (u32ToF01(h2) - 0.5) * cellSize * 0.6, minZ), maxZ);
      const loc = evalLocalGalaxyDensity3D(ctx, x, y, z, this.mergerVol);
      if (loc.dustDens < 0.05) continue;

      const u3 = u32ToF01(h3);
      const sGlob = cellSize * (0.09 + 0.11 * u3);
      const tang = loc.tangAngle + (u3 - 0.5) * 0.42;
      const q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);

      const s5BokMult = level >= 6 ? 1.95 : 0.62;
      writer.emit({
        x,
        y,
        z,
        sx: sGlob * 1.85,
        sy: sGlob * 0.62,
        sz: sGlob * 0.48,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: Math.max(levelLumScale * 0.14 * s5BokMult, 1e-10),
        u0: 0.034,
        u1: 0.3,
        tauV0: (0.65 + 0.95 * u3) * s5BokMult * Math.min(p.dust, 1.5),
        microDetail: 1.45,
        dustOrNeb: 0.14,
        clsId: 3,
        component: SplatComponent.DUST_EMISSION,
        archetype: SplatArchetype.FRACTAL_DUST,
        isDustEmission: true,
        isDustExtinction: true,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + 500 + k) >>> 0,
      });
    }

    // 3. Ultracompact H II pillars/proplyds + ~14% Limb-Brightened Supernova Remnant / WR Shock Shells (`detail = 1.82`)!
    for (let k = 0; k < maxHiiInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 40 + level, k, 0);
      const x = minX + u32ToF01(h0) * cellSize;
      const y = minY + u32ToF01(h1) * cellSize;
      const z = Math.min(Math.max(zProbe + (u32ToF01(h2) - 0.5) * cellSize * 0.55, minZ), maxZ);
      const loc = evalLocalGalaxyDensity3D(ctx, x, y, z, this.mergerVol);
      if (loc.sfFrac < 0.12 && nAnchors === 0) continue;

      const u3 = u32ToF01(h3);
      const isSnrShell = level >= 5 && (h0 & 7) === 0;
      const sBubble = cellSize * (isSnrShell ? 0.13 + 0.09 * u3 : 0.085 + 0.095 * u3);
      const q = quatFromTangentAndNormal(Math.cos(loc.tangAngle), Math.sin(loc.tangAngle), 0);

      const s5PillarMult = level >= 6 ? 3.25 : 0.50;
      writer.emit({
        x,
        y,
        z,
        sx: sBubble * (isSnrShell ? 1.05 : 1.22),
        sy: sBubble * (isSnrShell ? 1.02 : 0.95),
        sz: sBubble * (isSnrShell ? 0.98 : 0.82),
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: Math.max(levelLumScale * (1.35 + 2.5 * u3) * s5PillarMult, 1e-10),
        u0: isSnrShell ? 6.18 : 6.22 + 0.25 * u3,
        u1: 0.0,
        tauV0: isSnrShell ? 0.0 : 0.07 * p.dust,
        microDetail: isSnrShell ? 1.82 : 1.28,
        dustOrNeb: 0.98,
        clsId: 2,
        component: SplatComponent.CLUMP,
        archetype: SplatArchetype.HII_NEBULA,
        isDustExtinction: !isSnrShell && p.dust > 1e-4,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + 900 + k) >>> 0,
      });
    }

    // 4. Draine (2003) Brushed-Silk Sapphire Reflection Nebulae around intermediate B-stars in dusty arms!
    for (let k = 0; k < maxReflInCell; k++) {
      const [h0, h1, h2, h3] = pcg4d(seed ^ cellHash, STREAM_OCTREE_BASE + 52 + level, k, 0);
      if (u32ToF01(h3) > 0.55) continue;
      const x = minX + u32ToF01(h0) * cellSize;
      const y = minY + u32ToF01(h1) * cellSize;
      const z = Math.min(Math.max(zProbe + (u32ToF01(h2) - 0.5) * cellSize * 0.45, minZ), maxZ);
      const loc = evalLocalGalaxyDensity3D(ctx, x, y, z, this.mergerVol);
      if (loc.dustDens < 0.08 || loc.sfFrac < 0.10) continue;

      const sRefl = cellSize * (0.11 + 0.10 * u32ToF01(h3));
      const tang = loc.tangAngle + 0.25;
      const q = quatFromTangentAndNormal(Math.cos(tang), Math.sin(tang), 0);

      // Pure blue-scattered B-star continuum (`u0 = 6.95, dustOrNeb = 0.0` => zero pink H-alpha!)
      writer.emit({
        x,
        y,
        z,
        sx: sRefl * 1.45,
        sy: sRefl * 0.85,
        sz: sRefl * 0.65,
        qx: q[0],
        qy: q[1],
        qz: q[2],
        qw: q[3],
        lum1e6Lsun: Math.max(levelLumScale * 1.45 * Math.min(p.dust, 1.2), 1e-10),
        u0: 6.95,
        u1: 0.0,
        tauV0: 0.04 * p.dust,
        microDetail: 1.32,
        dustOrNeb: 0.0,
        clsId: 1,
        component: SplatComponent.CLUMP,
        archetype: SplatArchetype.AGN_OUTFLOW,
        isDustExtinction: p.dust > 1e-4,
        provenance: SplatProvenance.PROCEDURAL_SUB_PSF_LOD,
        hierarchyLevel: dispLvl,
        seedId: (cellHash + 1200 + k) >>> 0,
      });
    }

    const block = writer.buf.slice(0, writer.count * RADIATIVE_SPLAT_3D_FLOATS);
    const owners = sourceAnchors?.slice(0, writer.count);
    this.insertCache(key53, block, owners);
    return { block, sourceAnchors: owners, hit: false };
  }

  private insertCache(key53: number, block: Float32Array, sourceAnchors?: Int32Array): void {
    if (this.cellCache.size >= this.maxCachedCells) {
      const oldest = this.cellCache.keys().next();
      if (!oldest.done) this.cellCache.delete(oldest.value);
    }
    this.cellCache.set(key53, { block, sourceAnchors });
  }

  getDebugOctreeBoxes(): readonly OctreeCellDebugBox[] {
    return this.lastDebugBoxes;
  }

  private curCopiedCells = new Float64Array(1024);

  /**
   * Gather active dynamic Level 1..15 camera-centred clipmap octree primitives into `outSplats` & `outWeights`
   * with 3D screen-frustum culling, per-primitive continuous radial + pixel-size `lodWeight` (`0.0000` at cell walls
   * => ZERO cell-boundary popping!), and cell-signature dirty detection (`splatsChanged = false` skips 2.9 MB GPU upload!).
   */
  updateDynamicOctree(
    camera: CameraState,
    outSplats: Float32Array,
    outWeights: Float32Array,
    weightStartIdx: number,
    maxDynamicSlots: number,
    collectDebug = false,
    maxSyncGenBudgetMs = 0,
    outSourceAnchors?: Int32Array,
  ): CameraStarfieldStats {
    // Ownership is zero-based in outSplats, regardless of weightStartIdx. Only the active prefix is defined.
    if (outSourceAnchors && (!this.trackYoungAnchors || outSourceAnchors.length < maxDynamicSlots)) {
      throw new Error('Young-source ownership requires opt-in and one output slot per dynamic primitive');
    }
    this.lastDebugBoxes = [];
    if (
      !this.ctx ||
      this.ctx.params.enableCameraStars === false ||
      this.ctx.params.scaffoldOnly ||
      this.ctx.params.subjectMode === 'star' ||
      this.ctx.params.subjectMode === 'artefact' ||
      maxDynamicSlots <= 0
    ) {
      const changed = this.prevCopiedCount !== 0;
      this.prevCopiedCount = 0;
      return {
        baseStarCount: this.baseStarCount,
        dynamicPrimCount: 0,
        activeOctreeLevels: 0,
        cachedCells: this.cellCache.size,
        cellHits: 0,
        cellMisses: 0,
        splatsChanged: changed,
        weightsUnchanged: !changed,
      };
    }

    const poseKey = !collectDebug
      ? `${camera.mode ?? 'orbit'}:${camera.inclDeg}:${camera.azDeg}:${camera.paDeg}:${camera.winding}:${camera.zoom}:${camera.width}x${camera.height}:${camera.persp}:${camera.panGal[0]},${camera.panGal[1]},${camera.panGal[2]}:${camera.flyPos?.[0] ?? 0},${camera.flyPos?.[1] ?? 0},${camera.flyPos?.[2] ?? 0}:${camera.flyQuat?.[0] ?? 0},${camera.flyQuat?.[1] ?? 0},${camera.flyQuat?.[2] ?? 0},${camera.flyQuat?.[3] ?? 1}:${camera.fovYDeg ?? 55}:${camera.nearClip ?? 0.015}:${weightStartIdx}:${maxDynamicSlots}`
      : '';
    if (
      poseKey !== '' &&
      poseKey === this.lastPoseKey &&
      this.lastMemoStats !== null &&
      this.lastMemoSplatsRef === outSplats &&
      this.lastMemoWeightsRef === outWeights &&
      this.lastMemoSourceAnchorsRef === outSourceAnchors
    ) {
      return {
        ...this.lastMemoStats,
        cachedCells: this.cellCache.size,
        cellMisses: 0,
        splatsChanged: false,
        weightsUnchanged: true,
      };
    }
    const genStartMs = maxSyncGenBudgetMs > 0 ? performance.now() : 0;
    if (maxSyncGenBudgetMs <= 0) {
      this.cellDeferredKeys.clear();
      this.cellBornTick.clear();
    }
    let budgetExhausted = false;
    let fadingIn = false;
    const curTick = ++this.refineTick;

    const rCam = cameraRotationMatrix(camera);
    const r00 = rCam[0] ?? 1;
    const r01 = rCam[1] ?? 0;
    const r02 = rCam[2] ?? 0;
    const r10 = rCam[3] ?? 0;
    const r11 = rCam[4] ?? 1;
    const r12 = rCam[5] ?? 0;
    const r20 = rCam[6] ?? 0;
    const r21 = rCam[7] ?? 0;
    const r22 = rCam[8] ?? 1;

    const refOrig = cameraRefOrigin(camera);
    const origX = refOrig[0] ?? 0;
    const origY = refOrig[1] ?? 0;
    const origZ = refOrig[2] ?? 0;
    const scalePx = Math.max(cameraScalePx(camera), 1e-4);
    const focalPx = cameraFocalPx(camera);
    const perspAbs = Math.abs(camera.persp);
    const scrCx = 0.5 * camera.width;
    const scrCy = 0.5 * camera.height;
    const scrW = camera.width;
    const scrH = camera.height;

    const isPinhole = camera.mode === 'fly' && Boolean(camera.flyPos);
    const isOrthoOnly = !isPinhole && perspAbs === 0 && camera.autoPersp === false;
    const baseFx = camera.panGal[0] ?? 0;
    const baseFy = camera.panGal[1] ?? 0;
    const baseFz = camera.panGal[2] ?? 0;
    const dEyeOrbit = focalPx / scalePx;
    const eyeX = isPinhole ? camera.flyPos![0] : baseFx + dEyeOrbit * r20;
    const eyeY = isPinhole ? camera.flyPos![1] : baseFy + dEyeOrbit * r21;
    const eyeZ = isPinhole ? camera.flyPos![2] : baseFz + dEyeOrbit * r22;
    const dNearStruct = Math.min(
      estimateNearestStructureDistanceHr([eyeX, eyeY, eyeZ], this.ctx.anchors),
      dEyeOrbit,
    );
    const nearClip = isOrthoOnly
      ? Math.max(camera.nearClip ?? 0.012, 1.5e-4)
      : Math.min(Math.max(camera.nearClip ?? 0.012, 1.5e-4), Math.max(2.0e-4, dNearStruct * 0.16));
    const fwdX = -r20;
    const fwdY = -r21;
    const fwdZ = -r22;

    // Unified mode-invariant smooth 3D galaxy-volume distance (`0.0000` inside the disc/bulge -> SO(3) eye-centred;
    // smoothly tracks the damped central ray-galaxy intersection when outside the galaxy in BOTH Orbit and Fly!).
    const pCtx = this.ctx.params;
    const rCylEye = Math.hypot(eyeX, eyeY);
    const phiEye = Math.atan2(eyeY, eyeX);
    const zMidEye = evalDiscWarpZ(this.ctx, Math.min(rCylEye, 4.5), phiEye);
    const hzEnv = Math.max(pCtx.thick * 1.35, 0.085);
    const dDisc = Math.hypot(Math.max(rCylEye - 3.4, 0.0), Math.max(Math.abs(eyeZ - zMidEye) - hzEnv, 0.0));
    const rSphEnv = this.ctx.wEllip > 0.5 ? 2.4 : Math.max(pCtx.bulgeSize * 1.4, 0.22);
    const dGalEye = Math.min(dDisc, Math.max(Math.hypot(rCylEye, eyeZ) - rSphEnv, 0.0));

    const tOrigin = Math.max(-(eyeX * fwdX + eyeY * fwdY + eyeZ * fwdZ), 0.0);
    const fz2 = fwdZ * fwdZ;
    const tPlane = Math.max((-eyeZ * fwdZ) / (fz2 + 0.04), 0.0);
    const wPlane = fz2 / (fz2 + 0.06);
    const tRayTarget = Math.min(Math.max(wPlane * tPlane + (1.0 - wPlane) * tOrigin, 0.0), 40.0);

    const basePx256 = camera.baseScale256 * (Math.min(scrW, scrH) / 256);
    const maxEffZoom = isOrthoOnly
      ? camera.zoom
      : focalPx / Math.max(nearClip * 0.35 * basePx256, 1e-6);

    let written = 0;
    let activeLvls = 0;
    let hits = 0;
    let misses = 0;
    let copiedCellCount = 0;

    // Pass 0 (lobe = 0): Primary camera-focus clipmap L1..L15 gets >= 46,500 slots so near-field local stars NEVER starve!
    // Pass 1 (lobe = 1): Secondary Galactic Bulge lobe (L2..L3 around (0,0,0)) uses remaining <= 7,500 headroom slots for S5 Baade's Window!
    const primarySlotCap =
      !isOrthoOnly && dGalEye < 0.45 && tOrigin > 0.35 && tOrigin < 3.6
        ? Math.max(maxDynamicSlots - 7500, Math.floor(maxDynamicSlots * 0.85))
        : maxDynamicSlots;

    for (let lobe = 0; lobe < 2; lobe++) {
      const slotCap = lobe === 0 ? primarySlotCap : maxDynamicSlots;
      const maxLIdx = lobe === 0 ? CLIPMAP_LEVELS.length - 1 : 2;
      if (lobe === 1 && (isOrthoOnly || dGalEye >= 0.45 || tOrigin <= 0.25 || tOrigin >= 3.6)) {
        break;
      }

      let eligibleEnd = lobe === 0 ? 0 : 1;
      while (eligibleEnd <= maxLIdx && maxEffZoom > CLIPMAP_LEVELS[eligibleEnd]!.zOn * 0.85) {
        eligibleEnd++;
      }
      const minHeadroom = Math.min(1800, Math.max(320, Math.floor(slotCap * 0.035)));

      for (let lIdx = lobe === 0 ? 0 : 1; lIdx <= maxLIdx; lIdx++) {
        const lt = CLIPMAP_LEVELS[lIdx]!;
        // Guard level entry with proportional headroom and fair per-level reservation so coarse levels NEVER starve deep parsec shells!
        if (maxEffZoom <= lt.zOn * 0.85 || slotCap - written < minHeadroom) break;
        const remLevels = Math.max(1, eligibleEnd - lIdx);
        const levelWriteLimit =
          lobe === 0 && slotCap < 48000
            ? Math.min(slotCap, written + Math.max(640, Math.floor(((slotCap - written) * 1.35) / remLevels)))
            : slotCap;
        const cs = lt.cellSize;

        let fx = baseFx;
        let fy = baseFy;
        let fz = baseFz;
        if (!isOrthoOnly) {
          // Lock octree shells strictly to camera eye (`wRemote == 0`) anywhere inside or near the galaxy disc (`dGalEye <= 1.15 * cs`),
          // guaranteeing 100% SO(3) camera-look rotation invariance and zero octree focus-jump star popping!
          const wRemote = smoothstep01(1.15 * cs, 2.40 * cs, dGalEye);
          const tFocus = wRemote * tRayTarget;
          fx = eyeX + tFocus * fwdX;
          fy = eyeY + tFocus * fwdY;
          fz = eyeZ + tFocus * fwdZ;
        }

        const dFocusEye = Math.hypot(fx - eyeX, fy - eyeY, fz - eyeZ);
        const fScale = isOrthoOnly
          ? scalePx
          : focalPx / Math.max(Math.max(dFocusEye, 1.05 * cs), nearClip);
        const focusCellPx = fScale * cs;
        if (lobe === 0) {
          if (focusCellPx < 20.0) break;
          if ((isOrthoOnly || dFocusEye > 2.2 * cs) && focusCellPx > 3200.0) continue;
          if (!isOrthoOnly && 1.96 * cs <= nearClip * 0.35) break;
          activeLvls = lt.level;
        }

        const cix = Math.floor(fx / cs);
        const ciy = Math.floor(fy / cs);
        const ciz = Math.floor(fz / cs);
        const cellBoundingRad = 0.867 * cs; // sqrt(3)/2 * cs

        let wBulgeLobe = 0.0;
        if (!isOrthoOnly && lIdx <= 2 && dGalEye < 0.45 && tOrigin > 1.10 * cs && tOrigin < 3.6) {
          const bOrigin = Math.hypot(
            eyeX + tOrigin * fwdX,
            eyeY + tOrigin * fwdY,
            eyeZ + tOrigin * fwdZ,
          );
          const bulgeCellPx = (focalPx / Math.max(tOrigin, nearClip)) * cs;
          if (bOrigin < 1.35 && bulgeCellPx >= 26.0 && bulgeCellPx <= 2900.0) {
            wBulgeLobe =
              smoothstep01(1.10 * cs, 1.85 * cs, tOrigin) *
              (1.0 - smoothstep01(0.65, 1.35, bOrigin)) *
              (1.0 - smoothstep01(0.15, 0.45, dGalEye));
          }
        }
        if (lobe === 1 && wBulgeLobe <= 1e-3) continue;

        const lFx = lobe === 0 ? fx : 0.0;
        const lFy = lobe === 0 ? fy : 0.0;
        const lFz = lobe === 0 ? fz : 0.0;
        const lCix = lobe === 0 ? cix : 0;
        const lCiy = lobe === 0 ? ciy : 0;
        const lCiz = lobe === 0 ? ciz : 0;
        const lobeScale = lobe === 0 ? 1.0 : wBulgeLobe;

        for (let oIdx = 0; oIdx < SORTED_CELL_OFFSETS_5X5X5.length; oIdx++) {
          if (written >= levelWriteLimit) break;
          const off = SORTED_CELL_OFFSETS_5X5X5[oIdx]!;
          const ix = lCix + off[0];
          const iy = lCiy + off[1];
          const iz = lCiz + off[2];
          // O(1) deduplication: skip any bulge-lobe cell already inside the primary eye-focus 5x5x5 shell!
          if (
            lobe === 1 &&
            Math.abs(ix - cix) <= 2 &&
            Math.abs(iy - ciy) <= 2 &&
            Math.abs(iz - ciz) <= 2
          ) {
            continue;
          }

          const cellCx = (ix + 0.5) * cs;
          const cellCy = (iy + 0.5) * cs;
          const cellCz = (iz + 0.5) * cs;

          // 1. Exact point-to-cell-AABB distance bound: any primitive in [ix*cs, (ix+1)*cs] has dist >= dBox.
          const bx = Math.max(ix * cs - lFx, 0.0, lFx - (ix + 1) * cs);
          const by = Math.max(iy * cs - lFy, 0.0, lFy - (iy + 1) * cs);
          const bz = Math.max(iz * cs - lFz, 0.0, lFz - (iz + 1) * cs);
          if (bx * bx + by * by + bz * bz >= 3.8416 * cs * cs) continue;

          // 2. Fast 3D Bounding-Sphere Screen-Frustum Cull (frees >85% of dynamic slots at 128x..4096x zoom!)
          const vdx = cellCx - origX;
          const vdy = cellCy - origY;
          const vdz = cellCz - origZ;
          const zvC = r20 * vdx + r21 * vdy + r22 * vdz;
          if (isPinhole && -zvC + cellBoundingRad <= nearClip) continue;

          const xvC = r00 * vdx + r01 * vdy + r02 * vdz;
          const yvC = r10 * vdx + r11 * vdy + r12 * vdz;
          const depthClosest = isPinhole ? Math.max(-zvC - cellBoundingRad, nearClip) : 1.0;
          const sCellMax = isPinhole
            ? focalPx / depthClosest
            : scalePx * (perspAbs === 0 ? 1.0 : 1.0 / Math.max(1.0 - (zvC + cellBoundingRad) * perspAbs, 0.25));
          const padPx = cellBoundingRad * sCellMax * 1.35 + 24.0;

          if (!isPinhole || -zvC > cellBoundingRad + nearClip) {
            const sCellC = isPinhole
              ? focalPx / Math.max(-zvC, nearClip)
              : scalePx * (perspAbs === 0 ? 1.0 : 1.0 / Math.max(1.0 - zvC * perspAbs, 0.25));
            const sxC = scrCx + xvC * sCellC;
            const syC = scrCy + yvC * sCellC;
            if (sxC + padPx < 0 || sxC - padPx > scrW || syC + padPx < 0 || syC - padPx > scrH) {
              continue;
            }
          }

          const key53 = encodeCellKey53(lt.level, ix, iy, iz);
          const wasCached = this.cellCache.has(key53);
          if (maxSyncGenBudgetMs > 0 && !wasCached) {
            if (budgetExhausted || performance.now() - genStartMs >= maxSyncGenBudgetMs) {
              budgetExhausted = true;
              this.cellDeferredKeys.add(key53);
              continue;
            }
          }
          const { block, sourceAnchors, hit } = this.getOrGenerateOctreeCell(lt.level, ix, iy, iz, cs);
          if (hit) hits++;
          else {
            misses++;
            if (this.cellDeferredKeys.has(key53)) {
              this.cellDeferredKeys.delete(key53);
              this.cellBornTick.set(key53, curTick);
            }
          }

          let cellFade = 1.0;
          const born = this.cellBornTick.get(key53);
          if (born !== undefined) {
            const age = curTick - born + 1;
            if (age >= 6) {
              this.cellBornTick.delete(key53);
            } else {
              cellFade = age / 6.0;
              fadingIn = true;
            }
          }

          const nPrims = block.length / RADIATIVE_SPLAT_3D_FLOATS;
          if (nPrims <= 0) continue;

          const countToCopy = Math.min(nPrims, slotCap - written);
          if (outSourceAnchors) {
            if (!sourceAnchors) throw new Error('Missing young-anchor ownership for cached block');
            outSourceAnchors.set(sourceAnchors.subarray(0, countToCopy), written);
          }
          outSplats.set(
            block.subarray(0, countToCopy * RADIATIVE_SPLAT_3D_FLOATS),
            written * RADIATIVE_SPLAT_3D_FLOATS,
          );

          // Per-primitive continuous radial + projected-pixel-size cross-fade weight!
          // Reaches exact 0.0000 inside 1.96 * cs (< 2.0 * cs 5x5x5 wall) => ZERO cell-boundary popping!
          const invCs = 1.0 / cs;
          let maxWInCell = 0.0;
          for (let pIdx = 0; pIdx < countToCopy; pIdx++) {
            const bo = pIdx * RADIATIVE_SPLAT_3D_FLOATS;
            const px = block[bo] ?? 0;
            const py = block[bo + 1] ?? 0;
            const pz = block[bo + 2] ?? 0;
            let wRad = (1.0 - smoothstep01(1.16, 1.96, Math.hypot(px - lFx, py - lFy, pz - lFz) * invCs)) * lobeScale;
            if (wBulgeLobe > 1e-3 && lobe === 0) {
              const wBulgePrim = wBulgeLobe * (1.0 - smoothstep01(1.16, 1.96, Math.hypot(px, py, pz) * invCs));
              if (wBulgePrim > wRad) wRad = wBulgePrim;
            }
            if (wRad <= 0.0) {
              outWeights[weightStartIdx + written + pIdx] = 0.0;
              continue;
            }
            const dEyePrim = Math.hypot(px - eyeX, py - eyeY, pz - eyeZ);
            // SO(3) rotation-invariant & Orbit/Fly-identical 3D Euclidean distance from camera eye!
            const sP = isOrthoOnly
              ? scalePx
              : focalPx / Math.max(dEyePrim, nearClip);
            const cellPx = sP * cs;
            const wProj = smoothstep01(24.0, 50.0, cellPx) * (1.0 - smoothstep01(1550.0, 2950.0, cellPx));
            const wPrim = wRad * wProj * cellFade;
            outWeights[weightStartIdx + written + pIdx] = wPrim;
            if (wPrim > maxWInCell) maxWInCell = wPrim;
          }

          const signatureIndex = copiedCellCount * 2;
          if (signatureIndex >= this.curCopiedCells.length) {
            const next = new Float64Array(this.curCopiedCells.length * 2);
            next.set(this.curCopiedCells);
            this.curCopiedCells = next;
          }
          // Store the key and count separately so the comparison stays exact at deep levels.
          this.curCopiedCells[signatureIndex] = key53;
          this.curCopiedCells[signatureIndex + 1] = countToCopy;
          copiedCellCount++;
          written += countToCopy;

          if (collectDebug && maxWInCell > 1e-4) {
            this.lastDebugBoxes.push({
              level: lt.level,
              minX: ix * cs,
              minY: iy * cs,
              minZ: iz * cs,
              maxX: (ix + 1) * cs,
              maxY: (iy + 1) * cs,
              maxZ: (iz + 1) * cs,
              primCount: countToCopy,
              weight: maxWInCell,
            });
          }
        }
      }
    }

    // Compare ordered copied-cell signature against previous frame to skip redundant 2.94 MB GPU splat uploads!
    let splatsChanged = copiedCellCount !== this.prevCopiedCount;
    const signatureLength = copiedCellCount * 2;
    if (!splatsChanged) {
      for (let k = 0; k < signatureLength; k++) {
        if (this.curCopiedCells[k] !== this.prevCopiedCells[k]) {
          splatsChanged = true;
          break;
        }
      }
    }
    if (splatsChanged) {
      if (this.prevCopiedCells.length < signatureLength) {
        this.prevCopiedCells = new Float64Array(Math.max(signatureLength, 1024));
      }
      this.prevCopiedCells.set(this.curCopiedCells.subarray(0, signatureLength));
      this.prevCopiedCount = copiedCellCount;
    }

    const resultStats: CameraStarfieldStats = {
      baseStarCount: this.baseStarCount,
      dynamicPrimCount: written,
      activeOctreeLevels: activeLvls,
      cachedCells: this.cellCache.size,
      cellHits: hits,
      cellMisses: misses,
      splatsChanged,
      weightsUnchanged: false,
      budgetExhausted,
      fadingIn,
    };

    if (poseKey !== '' && !budgetExhausted && !fadingIn) {
      this.lastPoseKey = poseKey;
      this.lastMemoStats = {
        ...resultStats,
        cellHits: hits + misses,
        cellMisses: 0,
      };
      this.lastMemoSplatsRef = outSplats;
      this.lastMemoWeightsRef = outWeights;
      this.lastMemoSourceAnchorsRef = outSourceAnchors;
    } else {
      this.lastPoseKey = '';
      this.lastMemoStats = null;
    }

    return resultStats;
  }
}
