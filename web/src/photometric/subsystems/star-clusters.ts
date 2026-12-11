import { randF32 } from '../../rosse-core/rng';
import { STREAM_PHOTO_KNOTS } from '../../rosse-core/streams';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled } from '../sim/merger-sim';
import { SplatArchetype, SplatComponent } from '../types';
import {
  barHook,
  barTipRadius,
  boxMullerF32,
  evalDiscWarpZ,
  evalSpiralKinematics,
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

let obScratchCap = 0;
let obF32 = new Float32Array(0);
const OB_STRIDE = 13;

function ensureObScratch(n: number): Float32Array {
  if (n > obScratchCap) {
    obScratchCap = Math.max(n, 4096);
    obF32 = new Float32Array(obScratchCap * OB_STRIDE);
  }
  return obF32;
}

export interface ObRootDonorId {
  readonly family: 'ob-root';
  /** Caller-owned revision of a canonical physical scene, independent of camera and LOD. */
  readonly sceneRevision: string;
  readonly modelSeed: number;
  readonly candidateIndex: number;
}

export interface ObRootDonor {
  readonly id: ObRootDonorId;
  /** Macro record slot in this generation, for a local join only. */
  readonly macroIndex: number;
  readonly positionHr: readonly [number, number, number];
  /** SSP population age in log10(year) at this scene snapshot, before binary16 packing. */
  readonly logAgeYr: number;
  readonly logZSolar: number;
  readonly luminosity1e6LsunR: number;
}

export interface ObRootDonorCapture {
  readonly sceneRevision: string;
  readonly records: ObRootDonor[];
}

export interface StarClusterBudgets {
  nAgnMax: number;
  agnLum1e6LsunR: number;
  agnStrength: number;
  nGcMax: number;
  gcLum1e6LsunR: number;
  gcStrength: number;
  nObMax: number;
  obLum1e6LsunR: number;
  sfActivity: number;
  exactBudgetMode?: boolean;
}

/**
 * Subsystem 3: Decoupled, Zero-Cliff, Rank-Gated Star Clusters & AGN:
 * 1. AGN Nuclear Point Source + Bipolar Ionization Outflow Bicones (`ID_BASE = 20000`, active on mergers too!).
 * 2. Calibrated Bimodal Globular Cluster Swarm (`ID_BASE = 30000`, smooth `gcSwarm` from `0.00` exact zero!).
 * 3. Young Sapphire-Blue OB Associations & Super-Star Clusters (`ID_BASE = 40000`, smooth `sfActivity` from `0.00`,
 *    age-coupled downstream Roberts/Egusa spiral drift, orthogonal x2 nuclear SSC ring + bar-tip ansae,
 *    Polar-Ring OB wave, and Cen A warped minor-axis blue OB strings!).
 * Registers GC (`kind = 0`) and OB (`kind = 1`) anchors in `ctx.anchors` for King/Plummer & EFF deep-zoom resolution!
 */
export function emitStarClustersSubsystem(
  writer: SplatBufferWriter,
  ctx: GalaxyStructureContext,
  budgets: StarClusterBudgets,
  donorCapture?: ObRootDonorCapture,
): void {
  const p = ctx.params;
  if (p.subjectMode === 'star' || p.subjectMode === 'artefact') return;
  const seed = p.seed >>> 0;
  const chi = ctx.winding;
  const exact = Boolean(budgets.exactBudgetMode);
  const dynMerger = isDynamicalMergerEnabled(p) ? evaluateDynamicalMerger(p) : null;

  // =========================================================================
  // 1. Independent Rank-Gated AGN Nucleus + Bipolar Ionization Bicone (ID 20000+)
  // =========================================================================
  const agnStr = Math.min(Math.max(budgets.agnStrength, 0.0), 1.0);
  if (budgets.nAgnMax > 0 && budgets.agnLum1e6LsunR > 1e-9 && (exact || agnStr > 1e-4)) {
    const agnCenter = dynMerger ? dynMerger.core0 : [0, 0, 0];
    const nConeMax = Math.max(0, budgets.nAgnMax - 1);
    const gAgn = exact ? 1.0 : Math.pow(agnStr, 0.65);
    const nConeEff = gAgn * nConeMax;
    const nConeActive = exact ? nConeMax : Math.min(nConeMax, Math.ceil(nConeEff));

    writer.emit({
      x: agnCenter[0]!,
      y: agnCenter[1]!,
      z: agnCenter[2]!,
      sx: 0.008,
      sy: 0.008,
      sz: 0.008,
      qx: 0,
      qy: 0,
      qz: 0,
      qw: 1,
      lum1e6Lsun: budgets.agnLum1e6LsunR * 0.56,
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

    if (nConeActive > 0 && nConeMax > 0) {
      const halfConeRad = (Math.min(Math.max(p.agnConeDeg ?? 32, 12), 68) * Math.PI) / 180;
      let wActiveCone = 0.0;
      for (let k = 0; k < nConeActive; k++) {
        const entrance = exact ? 1.0 : Math.min(Math.max(nConeEff - k, 0.0), 1.0);
        const h =
          (0.08 + 1.35 * Math.pow(randF32(seed, STREAM_PHOTO_KNOTS, 20000 + k, 0), 0.85)) *
          (0.35 + 0.65 * Math.pow(agnStr, 0.5));
        wActiveCone += entrance * Math.exp(-0.55 * h);
      }
      const coneTotLum = budgets.agnLum1e6LsunR * 0.44;
      for (let k = 0; k < nConeActive; k++) {
        const id = 20000 + k;
        const entrance = exact ? 1.0 : Math.min(Math.max(nConeEff - k, 0.0), 1.0);
        const signZ = k % 2 === 0 ? 1 : -1;
        const h =
          (0.08 + 1.35 * Math.pow(randF32(seed, STREAM_PHOTO_KNOTS, id, 0), 0.85)) *
          (0.35 + 0.65 * Math.pow(agnStr, 0.5));
        const rCone =
          h * Math.tan(halfConeRad) * Math.sqrt(randF32(seed, STREAM_PHOTO_KNOTS, id, 1));
        const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 2);
        const lx = rCone * Math.cos(phi);
        const ly = rCone * Math.sin(phi);
        const lz = signZ * h;
        const q = quatFromTangentAndNormal(lx, ly, lz, 1, 0, 0);
        const lumK =
          entrance * ((coneTotLum * Math.exp(-0.55 * h)) / Math.max(wActiveCone, 1e-8));
        if (lumK <= 1e-9) continue;

        writer.emit({
          x: agnCenter[0]! + lx,
          y: agnCenter[1]! + ly,
          z: agnCenter[2]! + lz,
          sx: 0.12 + 0.07 * h,
          sy: 0.048 + 0.036 * h,
          sz: 0.048 + 0.036 * h,
          qx: q[0],
          qy: q[1],
          qz: q[2],
          qw: q[3],
          lum1e6Lsun: lumK,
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
  }

  // =========================================================================
  // 2. Independent Rank-Gated Bimodal GCLF Globular Clusters (ID 30000+)
  //    gcSwarm = 0.00 -> exact 0 GCs! Smooth C1 ramp through [0.00 .. 1.00]!
  // =========================================================================
  const gcStr = Math.min(Math.max(budgets.gcStrength, 0.0), 1.2);
  if (budgets.nGcMax > 0 && budgets.gcLum1e6LsunR > 1e-9 && (exact || gcStr > 1e-4)) {
    const gGc = exact ? 1.0 : Math.pow(Math.min(gcStr, 1.0), 0.72);
    const nGcEff = gGc * budgets.nGcMax;
    const nGcActive = exact ? budgets.nGcMax : Math.min(budgets.nGcMax, Math.ceil(nGcEff));

    if (nGcActive > 0) {
      const qFlat = Math.min(Math.max(p.bulgeFlat, 0.22), 1.0);
      const isProlate = Boolean(p.prolate);
      const cB = Math.cos(ctx.barAngleRad);
      const sB = Math.sin(ctx.barAngleRad);
      const rScale =
        Math.max(p.bulgeSize * (1.0 + 0.38 * ctx.wEllip), 0.08) * (1.0 + 0.35 * Math.min(gcStr, 1.0));

      let gcWActiveSum = 0.0;
      const gcRecs = new Float32Array(nGcActive * 6);

      for (let i = 0; i < nGcActive; i++) {
        const id = 30000 + i;
        const gMag = boxMullerF32(
          randF32(seed, STREAM_PHOTO_KNOTS, id, 3),
          randF32(seed, STREAM_PHOTO_KNOTS, id, 4),
        );
        const wGclf = Math.pow(10.0, Math.min(Math.max(0.38 * gMag, -0.85), 0.95));
        const entrance = exact ? 1.0 : Math.min(Math.max(nGcEff - i, 0.0), 1.0);
        gcWActiveSum += entrance * wGclf;

        const uR = randF32(seed, STREAM_PHOTO_KNOTS, id, 0);
        const uCos = 2 * randF32(seed, STREAM_PHOTO_KNOTS, id, 1) - 1;
        const phi = 2 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 2);
        const uColor = randF32(seed, STREAM_PHOTO_KNOTS, id, 5);

        const r3 = rScale * (0.16 + 3.4 * Math.pow(uR, 1.18));
        const sinTh = Math.sqrt(Math.max(1 - uCos * uCos, 0));
        const lx = r3 * sinTh * Math.cos(phi);
        const ly = r3 * sinTh * Math.sin(phi) * (isProlate ? qFlat : 0.92);
        const lz = r3 * uCos * (isProlate ? qFlat * 0.96 : 0.52 + 0.48 * qFlat);

        let wx = cB * lx - sB * ly;
        let wy = sB * lx + cB * ly;
        let wz = lz;
        if (dynMerger) {
          const qFrac = dynMerger.gals[1].mass / (1.0 + dynMerger.gals[1].mass);
          const useSec = ((i * 0.61803398875) % 1.0) < qFrac;
          const core = useSec ? dynMerger.core1 : dynMerger.core0;
          const gScale = useSec ? Math.sqrt(dynMerger.gals[1].mass) * 0.68 : 0.68;
          wx = core[0] + wx * gScale;
          wy = core[1] + wy * gScale;
          wz = core[2] + wz * gScale;
        }

        const isRedGc = uColor < 0.62 * Math.exp(-r3 / Math.max(1.8 * rScale, 0.15));
        const sz = 0.0018 + 0.0022 * Math.min(Math.sqrt(wGclf) * 0.4, 1.0);
        const o = i * 6;
        gcRecs[o + 0] = wx;
        gcRecs[o + 1] = wy;
        gcRecs[o + 2] = wz;
        gcRecs[o + 3] = sz;
        gcRecs[o + 4] = isRedGc ? -0.32 : -1.35;
        gcRecs[o + 5] = wGclf;
      }

      const denomGc = Math.max(gcWActiveSum, 1e-12);
      for (let i = 0; i < nGcActive; i++) {
        const o = i * 6;
        const entrance = exact ? 1.0 : Math.min(Math.max(nGcEff - i, 0.0), 1.0);
        const lum = entrance * ((budgets.gcLum1e6LsunR * (gcRecs[o + 5] ?? 1)) / denomGc);
        if (lum <= 1e-9) continue;

        const wx = gcRecs[o + 0] ?? 0;
        const wy = gcRecs[o + 1] ?? 0;
        const wz = gcRecs[o + 2] ?? 0;
        const sz = gcRecs[o + 3] ?? 0.0025;
        const logZ = gcRecs[o + 4] ?? -1.2;

        // Register Globular Cluster anchor (`kind = 0`) for King/Plummer RGB + BHB + Blue Straggler resolution on zoom!
        if (ctx.anchors.length < 1600 && entrance > 0.35) {
          ctx.anchors.push({
            x: wx,
            y: wy,
            z: wz,
            radius: sz * 4.2,
            lum1e6Lsun: lum,
            logAge: 10.06,
            logZ,
            kind: 0,
          });
        }

        writer.emit({
          x: wx,
          y: wy,
          z: wz,
          sx: sz,
          sy: sz,
          sz,
          qx: 0,
          qy: 0,
          qz: 0,
          qw: 1,
          lum1e6Lsun: lum,
          u0: 10.06,
          u1: logZ,
          tauV0: 0,
          microDetail: 0.7,
          dustOrNeb: 0,
          clsId: 0,
          component: SplatComponent.HALO,
          archetype: SplatArchetype.STAR_CLUSTER,
          seedId: 70000 + i,
        });
      }
    }
  }

  // =========================================================================
  // 3. Independent Rank-Gated Young Sapphire-Blue OB Associations & SSCs (ID 40000+)
  //    sfActivity = 0.00 -> exact 0 OB clusters! Smooth C1 emergence with zero 0.04 / 0.14 cliff!
  // =========================================================================
  const sfStr = Math.min(Math.max(budgets.sfActivity, 0.0), 1.0);
  if (budgets.nObMax > 0 && budgets.obLum1e6LsunR > 1e-9 && (exact || sfStr > 1e-4)) {
    const gOb = exact ? 1.0 : Math.pow(sfStr, 0.72);
    const nObEff = gOb * budgets.nObMax;
    const nObActive = exact ? budgets.nObMax : Math.min(budgets.nObMax, Math.ceil(nObEff));
    if (nObActive <= 0) return;

    const qRad = p.quenchRadius ?? 0;
    const qAct = smoothstep01(0.0, 0.22, qRad);
    const evalQuench = (rCur: number): number => {
      const sig = 1.0 / (1.0 + Math.exp(-(rCur - qRad) / 0.16));
      return 1.0 - qAct * (1.0 - sig);
    };

    const vdi = p.clumpVdi ?? 0;
    const coll = Math.min(Math.max(p.collisionalRing ?? 0, 0), 1.0);
    const ram = Math.min(Math.max(p.ramPressure ?? 0, 0), 1.0);
    const polar = Math.min(Math.max(p.polarRing ?? 0, 0), 1.0);
    const sep = p.mergerSep ?? 0;
    const sepStr = smoothstep01(0.0, 0.45, sep);
    const wEllDusty = dynMerger ? 0.0 : ctx.wEllip * smoothstep01(0.25, 0.65, p.dust) * (1.0 - smoothstep01(0.0, 0.35, polar));

    let mergerObCdf: Float64Array | null = null;
    if (dynMerger && dynMerger.gasTracers.length > 0) {
      const gt = dynMerger.gasTracers;
      mergerObCdf = new Float64Array(gt.length);
      let acc = 0.0;
      for (let k = 0; k < gt.length; k++) {
        const tr = gt[k]!;
        const outerFade = tr.tidalStretch > 1.55 && !tr.isTdg && tr.shock < 0.08 ? 0.05 : 1.0;
        const wG =
          (0.18 + 3.65 * tr.shock + (tr.isTdg ? 2.85 : 0.0) + (tr.inNuclearInflow ? 1.85 : 0.0)) *
          Math.min(Math.max(tr.gasDens * 0.55, 0.35), 2.6) *
          outerFade;
        acc += Math.max(wG, 1e-5);
        mergerObCdf[k] = acc;
      }
      const inv = 1.0 / Math.max(acc, 1e-9);
      for (let k = 0; k < gt.length; k++) mergerObCdf[k] = mergerObCdf[k]! * inv;
    }

    const scratch = ensureObScratch(budgets.nObMax);
    let wMaxSum = 0.0;

    for (let i = 0; i < budgets.nObMax; i++) {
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
      const g3 = boxMullerF32(
        randF32(seed, STREAM_PHOTO_KNOTS, id, 7),
        randF32(seed, STREAM_PHOTO_KNOTS, id, 8),
      );
      const uRole = randF32(seed, STREAM_PHOTO_KNOTS, id, 9);

      let x = 0;
      let y = 0;
      let z = 0;
      let sz = 0.014;
      let w = 1.0;
      let age = 6.50 + 1.15 * u2;
      let logZ = 0.0;
      let obTang = 2.0 * Math.PI * u1;

      if (dynMerger) {
        // KDK Collisional Sticky-Gas Shock Super-Star Clusters & Self-Gravitating TDG SSCs (zero hardcoded 2D parabola!):
        const sc = dynMerger.scaleFactor;
        if (mergerObCdf && dynMerger.gasTracers.length > 0) {
          let lo = 0;
          let hi = mergerObCdf.length - 1;
          while (lo < hi) {
            const mid = (lo + hi) >> 1;
            if (mergerObCdf[mid]! < uRole) lo = mid + 1;
            else hi = mid;
          }
          const tr = dynMerger.gasTracers[lo]!;
          const segOk = tr.segLen <= 0.36 * sc;
          const uSeg = segOk ? u1 : 0.0;
          const bx = segOk ? tr.x + uSeg * (tr.nextX - tr.x) : tr.x;
          const by = segOk ? tr.y + uSeg * (tr.nextY - tr.y) : tr.y;
          const bz = segOk ? tr.z + uSeg * (tr.nextZ - tr.z) : tr.z;
          const spread = (tr.isTdg ? 0.015 : 0.019) * sc;
          x = bx + g1 * spread;
          y = by + g2 * spread;
          z = bz + g3 * spread * 0.65;
          sz = (0.0085 + 0.0145 * Math.pow(u2, 2.0)) * sc;
          const intenseBurst = tr.shock > 0.25 || tr.isTdg || tr.inNuclearInflow;
          w =
            (0.60 + 2.45 * Math.min(tr.shock, 1.45) + (tr.isTdg ? 2.2 : 0.0) + (tr.inNuclearInflow ? 1.35 : 0.0)) *
            (0.65 + 1.35 * Math.pow(u0, 2.2));
          age = intenseBurst ? 6.35 + 0.50 * u2 : 6.55 + 0.90 * u2;
          logZ = tr.gal === 0 ? 0.02 : -0.22;
          obTang = Math.atan2(tr.ty, tr.tx);
        } else {
          const pool = dynMerger.tracers;
          const tr = pool[(i * 17 + 3) % Math.max(pool.length, 1)]!;
          x = tr.x + g1 * 0.020 * sc;
          y = tr.y + g2 * 0.020 * sc;
          z = tr.z + g3 * 0.014 * sc;
          sz = (0.009 + 0.013 * Math.pow(u2, 2.0)) * sc;
          w = tr.tidalStretch > 1.5 ? 0.14 : 0.95;
          age = 6.60 + 0.90 * u1;
          logZ = tr.gal === 0 ? 0.0 : -0.22;
        }
      } else if (wEllDusty > 1e-3 && uRole < wEllDusty) {
        // Centaurus A (NGC 5128) Warped Minor-Axis Young Blue OB Cluster Strings!
        const rEff = Math.max(p.bulgeSize * (1.0 + 0.42 * ctx.wEllip), 0.08);
        const r = rEff * (0.36 + 1.18 * Math.pow(u1, 0.78));
        const phi = 2.0 * Math.PI * u2;
        const wAmp = 0.18 + 0.42 * (p.warpStrength ?? 0.35);
        const warpTilt = wAmp * Math.pow(r / rEff, 1.38) * Math.sin(phi - 0.42);
        const lx = r * Math.cos(phi);
        const ly = r * Math.sin(phi);
        const lz = warpTilt * rEff + g2 * 0.022 * rEff;
        const laneTilt = p.prolate ? 1.34 : 1.24 + 0.18 * Math.min(p.warpStrength ?? 0.35, 1.0);
        const ct = Math.cos(laneTilt);
        const st = Math.sin(laneTilt);
        x = lx;
        y = ct * ly - st * lz;
        z = st * ly + ct * lz;
        sz = (0.008 + 0.014 * Math.pow(u0, 2)) * rEff;
        w = (0.55 + 1.8 * Math.pow(u0, 2.5)) * evalQuench(r);
        age = 6.55 + 0.95 * u0;
        logZ = -0.12;
      } else {
        const collShare = 0.65 * coll;
        const ramShare = 0.45 * ram;
        const sepShare = 0.44 * sepStr;
        const polarMult = ctx.armsEff === 0 ? 0.88 : 0.48;
        const polarShare = polarMult * polar;
        const barShare = 0.16 * smoothstep01(0.45, 0.85, p.bar) * (1.0 - ctx.wEllip);

        let cursor = collShare;
        if (collShare > 1e-4 && uRole < cursor) {
          // Off-centre eccentric Cartwheel Expanding Shock Age Stratification (`cxRim = +0.24, cyRim = -0.09, qRim = 0.85, paRim = 0.34`):
          // youngest OB right at beaded outer shock rim (`r = 2.34`), older post-shock B/A clusters trailing inward!
          const cxRim = 0.24;
          const cyRim = -0.09;
          const rRimBase = 2.34;
          const qRim = 0.85;
          const paRim = 0.34;
          const cPa = Math.cos(paRim);
          const sPa = Math.sin(paRim);
          const beadIdx = i % 18;
          const beadCenter = ((beadIdx + 0.5) / 18.0) * 2.0 * Math.PI + 0.09 * Math.sin(beadIdx * 2.7 + seed);
          const phi = u0 < 0.72 ? beadCenter + g1 * 0.058 : 2.0 * Math.PI * u1;
          const drBehind = 0.38 * Math.pow(u2, 1.55);
          const rLoc = rRimBase - drBehind + g2 * 0.022 + 0.04 * Math.sin(3.0 * phi + 1.1);
          const lx = rLoc * Math.cos(phi);
          const ly = rLoc * qRim * Math.sin(phi);
          x = cxRim + cPa * lx - sPa * ly;
          y = cyRim + sPa * lx + cPa * ly;
          z = g3 * 0.018;
          sz = 0.010 + 0.015 * u0;
          const crescent = 1.0 + 0.36 * Math.cos(phi - 0.55);
          w = (1.85 - 0.85 * (drBehind / 0.38)) * crescent * evalQuench(rLoc);
          age = 6.38 + 2.25 * drBehind;
          logZ = -0.25;
        } else if (ramShare > 1e-4 && uRole < (cursor += ramShare)) {
          const cRam = Math.cos(ctx.ramAngleRad);
          const sRam = Math.sin(ctx.ramAngleRad);
          const tentId = i % 6;
          const latBase = ((tentId - 2.5) / 2.5) * 0.92;
          const dist = 0.55 + 3.75 * Math.pow(u1, 0.9);
          const lat =
            latBase * (1 + 0.14 * dist) + 0.11 * Math.sin(dist * 2.6 + tentId * 1.7) + g1 * 0.048;
          x = cRam * dist - sRam * lat;
          y = sRam * dist + cRam * lat;
          z = -0.14 * dist + g2 * 0.035;
          sz = 0.012 + 0.016 * u2;
          w = 1.28 * Math.exp(-0.18 * dist);
          age = 6.55 + 0.78 * (dist / 4.3);
        } else if (sepShare > 1e-4 && uRole < (cursor += sepShare)) {
          const sepSafe = Math.max(sep, 0.35);
          const mAng = ((p.mergerAngleDeg ?? 38) * Math.PI) / 180;
          const cx = sepSafe * Math.cos(mAng);
          const cy = sepSafe * Math.sin(mAng);
          const cz = sepSafe * 0.16 * Math.sin(mAng * 1.5);
          const t = u1 < 0.6 ? 0.25 + 0.5 * u2 : 0.85 + 0.3 * u2;
          const bow = 0.2 * sepSafe * Math.sin(Math.PI * Math.min(t, 1.0));
          x = t * cx - Math.sin(mAng) * bow + g1 * 0.20;
          y = t * cy + Math.cos(mAng) * bow + g2 * 0.20;
          z = t * cz + g3 * 0.07;
          sz = 0.013 + 0.020 * Math.pow(u2, 2);
          w = 1.95;
          age = 6.50 + 0.65 * u1;
        } else if (polarShare > 1e-4 && uRole < (cursor += polarShare)) {
          // Polar-Ring 2-Arm Sapphire OB Clusters (NGC 4650A — fixes missing polarRing OB branch!)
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
          sz = 0.012 + 0.016 * u0;
          w = 1.35;
          age = 6.55 + 0.85 * u0;
          logZ = -0.35;
        } else if (barShare > 1e-4 && uRole < (cursor += barShare)) {
          // Clumpy x2 ILR Nuclear SSC Ring (35%), Inner Bar-Lane Young/Intermediate Clusters (25%), and Bar-Tip Ansae (40%)!
          const bLen = Math.max(p.barLen, 0.25);
          const cB = Math.cos(ctx.barAngleRad);
          const sB = Math.sin(ctx.barAngleRad);
          const aX2 = 0.22 * bLen;
          const bX2 = 0.80 * aX2;
          if (u1 < 0.35) {
            const th = 2.0 * Math.PI * u2;
            const lx = (bX2 + g1 * 0.030 * bLen) * Math.cos(th);
            const ly = (aX2 + g2 * 0.030 * bLen) * Math.sin(th);
            x = cB * lx - sB * ly;
            y = sB * lx + cB * ly;
            z = g3 * 0.016;
            const ringClump = 0.65 + 0.55 * Math.pow(0.5 + 0.5 * Math.cos(3.0 * th + 1.1), 2);
            sz = 0.008 + 0.009 * u0;
            w = 1.15 * ringClump * evalQuench(Math.hypot(x, y));
            age = 6.60 + 0.95 * u0;
            logZ = 0.12;
          } else if (u1 < 0.60) {
            const sideSign = i % 2 === 0 ? 1 : -1;
            const uBar = 0.22 + 0.66 * u2;
            const lx = sideSign * bLen * uBar + g1 * 0.060;
            const ly = chi * sideSign * (0.090 * bLen + barHook(uBar) * bLen * 0.65) + g2 * 0.055;
            x = cB * lx - sB * ly;
            y = sB * lx + cB * ly;
            z = g3 * 0.018;
            sz = 0.010 + 0.012 * u0;
            w = 0.68 * evalQuench(Math.hypot(x, y));
            age = 7.05 + 1.15 * u0;
          } else {
            const tipSign = i % 2 === 0 ? 1 : -1;
            const uTip = 0.78 + 0.24 * u2;
            const lx = tipSign * bLen * uTip + g1 * 0.068;
            const ly = chi * tipSign * barHook(Math.min(uTip, 1.0)) * bLen + g2 * 0.068;
            x = cB * lx - sB * ly;
            y = sB * lx + cB * ly;
            z = g3 * 0.018;
            sz = 0.012 + 0.015 * u0;
            w = 1.25 * evalQuench(Math.hypot(x, y));
            age = 6.65 + 0.95 * u0;
          }
        } else if (ctx.armsEff > 0 && (p.irregularMode ?? 0) < 0.35) {
          // Soneira-Peebles Hierarchical OB Associations + Grasha+17 Age-Coupled Downstream Dispersion!
          const aBlend = Math.pow(Math.min(Math.max(p.armStrength, 0.0), 1.0), 0.72);
          const aPos = smoothstep01(0.0, 0.38, Math.max(p.armStrength, 0.0));
          const bTip = barTipRadius(ctx);
          const rMin = 0.11;
          const r = rMin + (2.98 - rMin) * Math.pow(u1, 0.82);

          if (ctx.wFlocc > 0.15 && u0 < 0.72 * ctx.wFlocc && ctx.flocWavelets.length > 0) {
            const fw = ctx.flocWavelets[i % ctx.flocWavelets.length]!;
            const dPhi = (u1 * 2.0 - 1.0) * fw.dPhiHalf * 1.15;
            const phi = fw.phi0 + dPhi;
            const rFl = Math.max(
              0.14,
              fw.r0 * Math.exp(chi * dPhi * fw.tanPitchLocal) + 0.022 + g1 * fw.sigR * 0.52,
            );
            x = rFl * Math.cos(phi);
            y = rFl * Math.sin(phi);
            z = evalDiscWarpZ(ctx, rFl, phi) + g2 * 0.023;
            sz = (0.0065 + 0.013 * Math.pow(u2, 2.35)) * (1 + 0.5 * vdi);
            const outerFadeFl = 1.0 - smoothstep01(2.35, 3.05, rFl);
            w = (0.32 + 2.5 * Math.pow(u2, 2.7)) * outerFadeFl * evalQuench(rFl) * Math.exp(-0.38 * rFl);
            age = 6.55 + 1.15 * u2;
            obTang = phi + chi * (Math.PI * 0.5 - Math.atan(fw.tanPitchLocal)) + (u0 - 0.5) * 0.85;
            logZ = Math.min(Math.max(0.08 - 0.11 * rFl, -1.3), 0.22);
          } else if (u0 < 0.78 * aBlend && ctx.sfComplexes.length > 0) {
            const hub = sampleSfComplexHub(ctx, u1)!;
            const kin = evalSpiralKinematics(ctx, hub.rShock);
            age = 6.42 + 1.38 * u2;
            const tMyr = Math.min(Math.pow(10.0, age - 6.0), 48.0);
            const tDyn = 0.25 + tMyr * 0.034;
            const phiHub = hub.phiShock + kin.driftPerUnitTime * tDyn;
            const hx = hub.rShock * Math.cos(phiHub);
            const hy = hub.rShock * Math.sin(phiHub);
            const uEff = Math.max(randF32(seed, STREAM_PHOTO_KNOTS, id, 10), 0.12);
            const rLoc = Math.min(
              0.46 * hub.radius * Math.sqrt(Math.max(Math.pow(uEff, -1.15) - 1.0, 0.0)),
              2.7 * hub.radius,
            );
            // Older OB associations dissolve outward across the spiral arm (Grasha+17 PHANGS-HST)!
            const ageDisp = 0.0040 * Math.pow(tMyr, 0.88);
            const thLoc = 2.0 * Math.PI * randF32(seed, STREAM_PHOTO_KNOTS, id, 11);
            const ctH = Math.cos(hub.tangentAngle);
            const stH = Math.sin(hub.tangentAngle);
            const dPar = rLoc * Math.cos(thLoc) * 1.55 + g1 * (hub.radius * 0.26 + ageDisp);
            const dPerp = rLoc * Math.sin(thLoc) * 0.74 + g3 * (hub.radius * 0.22 + ageDisp * 0.92);
            const tx = hx + ctH * dPar - stH * dPerp;
            const ty = hy + stH * dPar + ctH * dPerp;
            const rCur = Math.max(Math.hypot(tx, ty), 0.08);
            const phiHubPt = Math.atan2(ty, tx);
            const phiDisc = 2.0 * Math.PI * u0;
            const phiCur = phiDisc + aPos * wrapAnglePi(phiHubPt - phiDisc);
            x = rCur * Math.cos(phiCur);
            y = rCur * Math.sin(phiCur);
            const hzOb = 0.020 + 0.014 * smoothstep01(6.65, 7.75, age);
            z = evalDiscWarpZ(ctx, rCur, phiCur) + g2 * hzOb;
            const uSz = randF32(seed, STREAM_PHOTO_KNOTS, id, 12);
            sz = (0.0062 + 0.0135 * Math.pow(uSz, 2.35)) * (1 + 0.5 * vdi);
            obTang = hub.tangentAngle + (uSz - 0.5) * 0.92;
            const shockMod = 1.0 - aBlend + aBlend * (0.34 + 0.78 * kin.shockGate);
            const barShearMod =
              1.0 -
              0.62 *
                ctx.wBar *
                smoothstep01(0.16, 0.34, rCur) *
                (1.0 - smoothstep01(0.72 * bTip, 1.04 * bTip, rCur));
            const outerFade = 1.0 - smoothstep01(2.35, 3.05, rCur);
            w =
              (0.28 + 2.85 * Math.pow(uSz, 2.8)) *
              shockMod *
              barShearMod *
              outerFade *
              evalQuench(rCur) *
              Math.exp(-0.40 * rCur);
            logZ = Math.min(Math.max(0.08 - 0.11 * rCur, -1.3), 0.22);
          } else {
            const armK = i % ctx.armsEff;
            const kin = evalSpiralKinematics(ctx, r);
            age = 6.45 + 1.35 * u2;
            const tMyr = Math.min(Math.pow(10.0, age - 6.0), 48.0);
            const tDyn = 0.25 + tMyr * 0.034;
            const phaseOb = kin.dustPhaseRad + kin.driftPerUnitTime * tDyn;
            const dispSpread = ((0.038 + 0.0038 * tMyr + 0.092 * p.flocc) / Math.max(r, 0.45)) * (2.0 - aBlend);
            const phiTarget = spiralArmAngleAtR(ctx, armK, r, phaseOb);
            const phiDisc = 2.0 * Math.PI * u0;
            const phi = phiDisc + aPos * wrapAnglePi(phiTarget + g1 * dispSpread - phiDisc);
            x = r * Math.cos(phi);
            y = r * Math.sin(phi);
            const hzOb = 0.020 + 0.014 * smoothstep01(6.65, 7.75, age);
            z = evalDiscWarpZ(ctx, r, phi) + g2 * hzOb;
            sz = (0.0065 + 0.014 * Math.pow(u0, 2.35)) * (1 + 0.5 * vdi);
            const pitchLoc = Math.atan(ctx.tanPitch * (ctx.arms[armK]?.pitchMult ?? 1));
            obTang = phi + chi * (Math.PI * 0.5 - pitchLoc) + (u2 - 0.5) * 0.85;
            const shockMod = 1.0 - aBlend + aBlend * (0.32 + 0.78 * kin.shockGate);
            const jeans1 = 0.5 + 0.5 * Math.sin(r * 4.7 + 2.0 * phi + (seed % 97) * 0.13);
            const jeans2 = 0.5 + 0.5 * Math.cos(r * 9.3 - 3.0 * phi + (seed % 53) * 0.29);
            const clumpGapMod = Math.max(0.12, Math.pow(0.58 * jeans1 + 0.42 * jeans2, 1.65) * 1.85);
            const barShearMod =
              1.0 -
              0.62 *
                ctx.wBar *
                smoothstep01(0.16, 0.34, r) *
                (1.0 - smoothstep01(0.72 * bTip, 1.04 * bTip, r));
            const outerFade = 1.0 - smoothstep01(2.35, 3.05, r);
            w =
              (0.32 + 2.6 * Math.pow(u0, 2.75)) *
              shockMod *
              clumpGapMod *
              barShearMod *
              outerFade *
              evalQuench(r) *
              Math.exp(-0.40 * r);
            logZ = Math.min(Math.max(0.08 - 0.11 * r, -1.3), 0.22);
          }
        } else {
          const r = 0.15 + 2.4 * Math.sqrt(u1);
          const phi = 2 * Math.PI * u2;
          x = r * Math.cos(phi) + 0.28 * (p.lopsidedM1 ?? 0);
          y = r * Math.sin(phi);
          z = evalDiscWarpZ(ctx, r, phi) + g2 * 0.035;
          const irrBoost = Math.max(vdi, p.irregularMode ?? 0);
          sz = (0.012 + 0.024 * Math.pow(u0, 2)) * (1 + 0.9 * irrBoost);
          w = (0.5 + 2.2 * Math.pow(u0, 2.4)) * evalQuench(r);
          age = 6.55 + 1.15 * u0;
          logZ = -0.15 - 0.80 * (1.0 - smoothstep01(0.02, 0.18, p.bulge)) * (ctx.armsEff === 0 ? 1 : 0);
        }
      }

      w = Math.max(w, 1e-5);

      if (i < nObActive) {
        const entrance = exact ? 1.0 : Math.min(Math.max(nObEff - i, 0.0), 1.0);
        wMaxSum += entrance * w;
        const o = i * OB_STRIDE;
        const qOb = quatFromTangentAndNormal(Math.cos(obTang), Math.sin(obTang), 0);
        const aspectOb = 1.06 + 0.36 * randF32(seed, STREAM_PHOTO_KNOTS, id, 13);
        scratch[o + 0] = x;
        scratch[o + 1] = y;
        scratch[o + 2] = z;
        scratch[o + 3] = sz;
        scratch[o + 4] = w;
        scratch[o + 5] = age;
        scratch[o + 6] = logZ;
        scratch[o + 7] = id;
        scratch[o + 8] = aspectOb;
        scratch[o + 9] = qOb[0];
        scratch[o + 10] = qOb[1];
        scratch[o + 11] = qOb[2];
        scratch[o + 12] = qOb[3];
      }
    }

    const denomOb = Math.max(wMaxSum, 1e-12);
    for (let i = 0; i < nObActive; i++) {
      const o = i * OB_STRIDE;
      const entrance = exact ? 1.0 : Math.min(Math.max(nObEff - i, 0.0), 1.0);
      const lum = entrance * ((budgets.obLum1e6LsunR * (scratch[o + 4] ?? 1)) / denomOb);
      if (lum <= 1e-9) continue;

      const rx = scratch[o + 0] ?? 0;
      const ry = scratch[o + 1] ?? 0;
      const rz = scratch[o + 2] ?? 0;
      const rSz = scratch[o + 3] ?? 0.004;
      const rAge = scratch[o + 5] ?? 6.8;
      const rLogZ = scratch[o + 6] ?? 0.0;

      const macroIndex = writer.emit({
        x: rx,
        y: ry,
        z: rz,
        sx: rSz,
        sy: rSz,
        sz: Math.min(rSz * 0.96, 0.025),
        qx: 0,
        qy: 0,
        qz: 0,
        qw: 1,
        lum1e6Lsun: lum,
        u0: rAge,
        u1: rLogZ,
        tauV0: 0,
        microDetail: 1.05,
        dustOrNeb: rAge < 6.75 ? 0.16 : 0.0,
        clsId: 1,
        component: SplatComponent.CLUMP,
        archetype: SplatArchetype.STAR_CLUSTER,
        seedId: 80000 + i,
      });
      // Keep the spatial anchor even if the macro writer is full.
      if (ctx.anchors.length < 1600 && entrance > 0.35) {
        ctx.anchors.push({
          x: rx,
          y: ry,
          z: rz,
          radius: Math.max(rSz * 6.5, 0.022),
          lum1e6Lsun: lum,
          logAge: rAge,
          logZ: rLogZ,
          kind: 1,
          ...(macroIndex >= 0 ? { macroRootSlot: macroIndex } : {}),
        });
      }
      if (donorCapture && macroIndex >= 0) {
        donorCapture.records.push({
          id: { family: 'ob-root', sceneRevision: donorCapture.sceneRevision, modelSeed: seed, candidateIndex: i },
          macroIndex,
          positionHr: [rx, ry, rz],
          logAgeYr: rAge,
          logZSolar: rLogZ,
          luminosity1e6LsunR: lum,
        });
      }
    }
  }
}
