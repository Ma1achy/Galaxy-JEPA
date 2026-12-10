/**
 * Stage S0 v5 Real-Time 3D Volumetric Dust/Gas Radiative Scattering & Crepuscular God-Ray Compiler.
 *
 * Precomputes:
 *  1. Draine (2003, ApJ 598, 1017, Figs. 4-5) wavelength-dependent single-scattering dust albedo
 *     `omega(lambda)` (including the 0.2175 um carbonaceous UV bump and mid-IR thermal decay) and
 *     Henyey-Greenstein forward-scattering asymmetry `g(lambda)` for the 3 active survey passbands.
 *  2. Wavelength-aware multi-phase H II ionization stratification tints (`[O III] 5007 A` inner
 *     wind-blown EUV cavity vs `Ha / [N II] / [S II]` & 3.3/7.7 um PAH outer ionization front).
 *  3. Dual-Cascade 96x96x64 3D Extinction Volume bounds (Cascade 0: macro galaxy; Cascade 1:
 *     zoom-adaptive camera-local parsec-scale Bok globules & elephant-trunk pillars).
 *  4. Zero-allocation Top-24 3D Luminous Source List (`VolumetricLightSource[24]`) combining
 *     the Galactic Bulge + collimated AGN Bicone, Companion Merger Core, Bar Ansae / x2 Nuclear
 *     Starburst Hotspots, and importance-ranked OB Super-Star Clusters & Giant H II Rosettes.
 */

import {
  cameraFocalPx,
  cameraRefOrigin,
  cameraRotationMatrix,
  type CameraState,
} from '../rosse-core/camera';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled } from './sim/merger-sim';
import {
  BAND_LUT_HEADER_VEC4S,
  BAND_LUT_N_AGE,
  BAND_LUT_N_STAR,
  resolveBandWavelengthsUm,
} from './spectra';
import {
  barTipAngle,
  barTipRadius,
  type ClusterNebulaAnchor,
  type GalaxyStructureContext,
} from './subsystems/galaxy-field';
import type { ObsState, ProceduralGalaxyParams } from './types';

export const MAX_VOLUMETRIC_LIGHTS = 24;
export const VOLUMETRIC_UNIFORM_FLOATS = 256; // 1024 bytes (header 40 floats + 24*8=192 floats + 24 pad)

const V_BAND_REF_RAW = (() => {
  const x0 = (0.55 - 0.2175) / 0.042;
  const dip0 = 1.0 - 0.34 / (1.0 + x0 * x0);
  return dip0 / ((1.0 + Math.pow(0.55 / 1.95, 2.35)) * (1.0 + Math.pow(0.135 / 0.55, 1.40)));
})();

/** Draine (2003, ApJ 598, 1017, Fig. 4) Milky Way R_V = 3.1 single-scattering dust albedo omega(lambda). */
export function draine2003DustAlbedo(lambdaUm: number, userOmegaV = 0.65): number {
  const lam = Math.max(lambdaUm, 0.09);
  // 2175 A carbonaceous graphite/PAH UV absorption feature lowers scattering albedo near 0.2175 um
  const xUv = (lam - 0.2175) / 0.042;
  const uvDip = 1.0 - 0.34 / (1.0 + xUv * xUv);
  const rawShape =
    uvDip /
    ((1.0 + Math.pow(lam / 1.95, 2.35)) * (1.0 + Math.pow(0.135 / lam, 1.40)));
  const omega = Math.min(Math.max(userOmegaV, 0.0), 0.94) * (rawShape / V_BAND_REF_RAW);
  return Math.min(Math.max(omega, 0.0), 0.94);
}

/** Draine (2003, ApJ 598, 1017, Fig. 5) forward-scattering asymmetry g(lambda) = <cos theta>. */
export function draine2003AsymmetryG(lambdaUm: number, userGV = 0.65): number {
  const lam = Math.max(lambdaUm, 0.09);
  const refFactor = 1.0 + Math.pow(0.55 / 1.45, 1.85);
  const gVal = userGV * (refFactor / (1.0 + Math.pow(lam / 1.45, 1.85)));
  return Math.min(Math.max(gVal, -0.55), 0.92);
}

function findLutInterval(lut: Float32Array, val: number, offset: number, count: number): [number, number, number] {
  const kFirst = lut[offset] ?? 0;
  const kLast = lut[offset + count - 1] ?? 1;
  const x = Math.min(Math.max(val, kFirst), kLast);
  let hi = 1;
  for (let i = 1; i < count - 1; i++) {
    if ((lut[offset + i] ?? 0) <= x) hi = i + 1;
  }
  const lo = hi - 1;
  const kLo = lut[offset + lo] ?? 0;
  const kHi = lut[offset + hi] ?? 1;
  const frac = Math.min(Math.max((x - kLo) / Math.max(kHi - kLo, 1e-8), 0), 1);
  return [lo, hi, frac];
}

function evalStarBandLutCpu(
  lut: Float32Array,
  lum1e6Lsun: number,
  log10AgeYr: number,
  log10ZSolar: number,
  fNeb: number,
  outRgb: [number, number, number],
): void {
  if (lum1e6Lsun <= 1e-9) {
    outRgb[0] = 0;
    outRgb[1] = 0;
    outRgb[2] = 0;
    return;
  }
  const [ia0, ia1, fa] = findLutInterval(lut, log10AgeYr, 5, 22);
  const [iz0, iz1, fz] = findLutInterval(lut, log10ZSolar, 0, 5);
  const offSc = BAND_LUT_HEADER_VEC4S * 4;
  const offSn = (BAND_LUT_HEADER_VEC4S + BAND_LUT_N_STAR) * 4;

  const s00 = (iz0 * BAND_LUT_N_AGE + ia0) * 4;
  const s01 = (iz0 * BAND_LUT_N_AGE + ia1) * 4;
  const s10 = (iz1 * BAND_LUT_N_AGE + ia0) * 4;
  const s11 = (iz1 * BAND_LUT_N_AGE + ia1) * 4;

  const w00 = (1 - fz) * (1 - fa);
  const w01 = (1 - fz) * fa;
  const w10 = fz * (1 - fa);
  const w11 = fz * fa;
  const fn = Math.min(Math.max(fNeb, 0), 1);

  for (let c = 0; c < 3; c++) {
    const sc =
      w00 * (lut[offSc + s00 + c] ?? 0) +
      w01 * (lut[offSc + s01 + c] ?? 0) +
      w10 * (lut[offSc + s10 + c] ?? 0) +
      w11 * (lut[offSc + s11 + c] ?? 0);
    const sn =
      w00 * (lut[offSn + s00 + c] ?? 0) +
      w01 * (lut[offSn + s01 + c] ?? 0) +
      w10 * (lut[offSn + s10 + c] ?? 0) +
      w11 * (lut[offSn + s11 + c] ?? 0);
    outRgb[c] = lum1e6Lsun * (sc + fn * sn);
  }
}

interface CandidateLight {
  x: number;
  y: number;
  z: number;
  rSoft: number;
  lum1e6: number;
  logAge: number;
  logZ: number;
  fNeb: number;
  coneWeight: number;
  score: number;
}

export class VolumetricLightingCompiler {
  private readonly uniformBuf = new Float32Array(new ArrayBuffer(VOLUMETRIC_UNIFORM_FLOATS * 4));
  private readonly candidates: CandidateLight[] = Array.from({ length: 96 }, () => ({
    x: 0,
    y: 0,
    z: 0,
    rSoft: 0.08,
    lum1e6: 0,
    logAge: 6.5,
    logZ: 0.0,
    fNeb: 0.0,
    coneWeight: 0.0,
    score: 0,
  }));
  private readonly selectedOrder = new Int32Array(96);
  private readonly scratchRgbA: [number, number, number] = [0, 0, 0];
  private readonly scratchRgbB: [number, number, number] = [0, 0, 0];

  private cachedAnchorsModelKey = '';
  private topObHiiAnchors: ClusterNebulaAnchor[] = [];

  setModelAnchors(modelKey: string, ctx: GalaxyStructureContext): void {
    if (modelKey === this.cachedAnchorsModelKey) return;
    this.cachedAnchorsModelKey = modelKey;
    // Keep top 48 highest-luminosity OB Super-Star Clusters (kind == 1) & Giant H II Rosettes (kind == 2)
    const relevant = ctx.anchors.filter((a) => a.kind === 1 || a.kind === 2);
    relevant.sort((a, b) => b.lum1e6Lsun - a.lum1e6Lsun);
    this.topObHiiAnchors = relevant.slice(0, 48);
  }

  compile(
    params: ProceduralGalaxyParams,
    ctx: GalaxyStructureContext,
    camera: CameraState,
    obs: ObsState,
    lut: Float32Array,
  ): Float32Array<ArrayBuffer> {
    const u = this.uniformBuf;
    u.fill(0);

    if (obs.presentMode === 0 || params.subjectMode === 'star' || params.subjectMode === 'artefact') {
      return u;
    }

    const volScat = Math.min(Math.max(obs.volumetricScattering ?? 1.0, 0.0), 2.5);
    const godRays = Math.min(Math.max(obs.godRayStrength ?? 0.85, 0.0), 2.5);
    const userOmegaV = Math.min(Math.max(obs.dustAlbedo ?? 0.65, 0.0), 0.94);
    const userGV = Math.min(Math.max(obs.hgAnisotropyG ?? 0.65, -0.5), 0.90);
    const msBoost = Math.min(Math.max(obs.multiScatterBoost ?? 1.0, 0.2), 1.6);
    const dustStr = obs.enableDust ? Math.max(params.dust, 0.0) : 0.0;

    // 1. Draine (2003) 3-band albedo & HG asymmetry at rest-frame wavelengths
    const effBandLams = resolveBandWavelengthsUm(obs);
    const inv1pZ = 1.0 / Math.max(1.0 + obs.redshiftZ, 1.0);
    const lamR = Math.max(effBandLams[0] * inv1pZ, 0.09);
    const lamG = Math.max(effBandLams[1] * inv1pZ, 0.09);
    const lamB = Math.max(effBandLams[2] * inv1pZ, 0.09);

    const omR = draine2003DustAlbedo(lamR, userOmegaV);
    const omG = draine2003DustAlbedo(lamG, userOmegaV);
    const omB = draine2003DustAlbedo(lamB, userOmegaV);

    const gR = draine2003AsymmetryG(lamR, userGV);
    const gG = draine2003AsymmetryG(lamG, userGV);
    const gB = draine2003AsymmetryG(lamB, userGV);
    const gMean = (omR * gR + omG * gG + omB * gB) / Math.max(omR + omG + omB, 1e-4);

    // 2. Multi-phase H II ionization zone tints (inner [O III] 0.501 um vs outer Ha/[N II]/[S II] 0.658 um & 3.3/7.7 um PAH)
    const lams = [lamR, lamG, lamB] as const;
    const oiiiTint: [number, number, number] = [1, 1, 1];
    const ifTint: [number, number, number] = [1, 1, 1];
    for (let c = 0; c < 3; c++) {
      const l = lams[c]!;
      const oiiiPeak = Math.exp(-Math.pow((l - 0.498) / 0.11, 2));
      const uvPeak = Math.exp(-Math.pow((l - 0.19) / 0.09, 2));
      const haNiiPeak = Math.exp(-Math.pow((l - 0.662) / 0.13, 2));
      const pahPeak = Math.exp(-Math.pow((Math.log10(l) - Math.log10(5.5)) / 0.38, 2));
      oiiiTint[c] = 0.84 + 0.52 * Math.max(oiiiPeak, uvPeak * 0.75) - 0.16 * haNiiPeak;
      ifTint[c] = 0.86 + 0.48 * Math.max(haNiiPeak, pahPeak * 0.85) - 0.14 * oiiiPeak;
    }

    // 3. Dual-Cascade 96x96x64 3D Extinction Volume centres & inverse half-extents
    const dynMerger = isDynamicalMergerEnabled(params) ? evaluateDynamicalMerger(params) : null;
    let c0x = 0;
    let c0y = 0;
    let c0z = 0;
    if (dynMerger) {
      const m1 = dynMerger.gals[0].mass;
      const m2 = dynMerger.gals[1].mass;
      const invM = 1.0 / Math.max(m1 + m2, 1e-5);
      c0x = (m1 * dynMerger.core0[0] + m2 * dynMerger.core1[0]) * invM;
      c0y = (m1 * dynMerger.core0[1] + m2 * dynMerger.core1[1]) * invM;
      c0z = (m1 * dynMerger.core0[2] + m2 * dynMerger.core1[2]) * invM;
    }
    const e0Xy = dynMerger ? 5.6 : 4.6;
    const e0Z = dynMerger ? 2.4 : 1.65;

    const isFly = camera.mode === 'fly';
    const rCam = cameraRotationMatrix(camera);
    const refOrig = cameraRefOrigin(camera);
    const fwdX = -(rCam[6] ?? 0);
    const fwdY = -(rCam[7] ?? 0);
    const fwdZ = -(rCam[8] ?? 1);
    const focalPx = cameraFocalPx(camera);
    const basePx256 = camera.baseScale256 * (Math.min(camera.width, camera.height) / 256);
    const effZoom = isFly
      ? Math.max(focalPx / Math.max(0.85 * basePx256, 1.0), 1.5)
      : Math.max(camera.zoom, 0.25);
    const rLoc = Math.min(Math.max(3.2 / effZoom, 0.016), 1.85);
    const e1Xy = rLoc;
    const e1Z = Math.max(0.58 * rLoc, 0.012);
    const c1x = isFly ? (refOrig[0] ?? 0) + 0.85 * rLoc * fwdX : (camera.panGal[0] ?? 0);
    const c1y = isFly ? (refOrig[1] ?? 0) + 0.85 * rLoc * fwdY : (camera.panGal[1] ?? 0);
    const c1z = isFly ? (refOrig[2] ?? 0) + 0.85 * rLoc * fwdZ : (camera.panGal[2] ?? 0);

    // 4. AGN / Nuclear Starburst Bicone axis & opening angle
    const agnStr = Math.min(Math.max(params.agnStrength ?? 0, 0), 1.0);
    const jetStr = Math.min(Math.max(params.jetStrength ?? 0, 0), 1.0);
    const tiltRad = (((jetStr > 0.05 ? (params.jetTiltDeg ?? 22) : 0) * Math.PI) / 180);
    const coneAxX = Math.sin(tiltRad) * 0.7071;
    const coneAxY = Math.sin(tiltRad) * 0.7071;
    const coneAxZ = Math.cos(tiltRad);
    const coneHalfRad = ((Math.min(Math.max(params.agnConeDeg ?? 32, 10), 75) * Math.PI) / 180);

    // 5. Gather & importance-rank Top-24 3D Luminous Sources
    let nCand = 0;
    const pushCand = (
      x: number,
      y: number,
      z: number,
      rSoft: number,
      lum1e6: number,
      logAge: number,
      logZ: number,
      fNeb: number,
      coneWeight: number,
      priorityMult = 1.0,
    ): void => {
      if (nCand >= this.candidates.length || lum1e6 <= 1e-4) return;
      const c = this.candidates[nCand++]!;
      c.x = x;
      c.y = y;
      c.z = z;
      c.rSoft = Math.max(rSoft, 0.008);
      c.lum1e6 = lum1e6;
      c.logAge = logAge;
      c.logZ = logZ;
      c.fNeb = fNeb;
      c.coneWeight = coneWeight;
      const dx = x - c1x;
      const dy = y - c1y;
      const dz = z - c1z;
      c.score = (lum1e6 * priorityMult) / (dx * dx + dy * dy + dz * dz + 0.08);
    };

    const lumTot = Math.max(params.intrinsicLum1e6LsunR, 100);
    const bulgeFrac = Math.min(Math.max(0.14 + 0.72 * params.bulge, 0.12), 0.92);
    const rEffBulge = Math.max(params.bulgeSize, 0.12);

    if (dynMerger) {
      const m1 = dynMerger.gals[0].mass;
      const m2 = dynMerger.gals[1].mass;
      const f1 = m1 / Math.max(m1 + m2, 1e-5);
      const f2 = 1.0 - f1;
      pushCand(
        dynMerger.core0[0],
        dynMerger.core0[1],
        dynMerger.core0[2],
        0.34 * rEffBulge,
        lumTot * f1 * 0.48,
        9.85,
        0.1,
        0.05,
        agnStr * 0.72,
        1e6,
      );
      pushCand(
        dynMerger.core1[0],
        dynMerger.core1[1],
        dynMerger.core1[2],
        0.34 * rEffBulge * Math.sqrt(Math.max(f2 / Math.max(f1, 0.1), 0.25)),
        lumTot * f2 * 0.48,
        9.82,
        0.05,
        0.05,
        0.0,
        5e5,
      );
      // Overlap shock starburst firestorm between colliding discs!
      if (dynMerger.gals[0].type === 'spiral' || dynMerger.gals[1].type === 'spiral') {
        const sep = Math.hypot(
          dynMerger.core1[0] - dynMerger.core0[0],
          dynMerger.core1[1] - dynMerger.core0[1],
          dynMerger.core1[2] - dynMerger.core0[2],
        );
        const shockGain = Math.exp(-sep / 1.45);
        if (shockGain > 0.08) {
          pushCand(
            0.5 * (dynMerger.core0[0] + dynMerger.core1[0]),
            0.5 * (dynMerger.core0[1] + dynMerger.core1[1]),
            0.5 * (dynMerger.core0[2] + dynMerger.core1[2]),
            0.22,
            lumTot * 0.24 * shockGain,
            6.35,
            0.0,
            0.85,
            0.0,
            2e5,
          );
        }
      }
    } else {
      // Slot 0: Primary Galactic Bulge / Nucleus (+ AGN if active)
      const agnLum = lumTot * 0.36 * agnStr;
      const coreLum = lumTot * bulgeFrac * 0.56 + agnLum;
      const coreSoft = Math.max(0.36 * rEffBulge * (1.0 - 0.55 * agnStr), 0.032);
      pushCand(
        0,
        0,
        0,
        coreSoft,
        coreLum,
        agnStr > 0.25 ? 9.85 - 2.6 * agnStr : 9.88,
        0.12,
        agnStr * 0.65,
        Math.min(agnStr * 0.85 + Math.max(params.knots - 0.55, 0) * 0.35, 0.92),
        1e6,
      );

      // Optional interacting companion (mergerSep > 0)
      if ((params.mergerSep ?? 0) > 0.08) {
        const sep = params.mergerSep ?? 1.2;
        const mAng = ((params.mergerAngleDeg ?? 36) * Math.PI) / 180;
        const qM = Math.min(Math.max(params.mergerMassRatio ?? 0.5, 0.1), 1.0);
        pushCand(
          sep * Math.cos(mAng),
          sep * Math.sin(mAng),
          sep * 0.16 * Math.sin(mAng * 1.5),
          0.26,
          lumTot * 0.32 * qM,
          9.75,
          0.0,
          0.15,
          0.0,
          5e5,
        );
      }

      // Bar-tip ansae + x2 ILR nuclear starburst twin peaks when bar is prominent
      if (ctx.wBar > 0.12 && ctx.wEllip < 0.75) {
        const rTip = barTipRadius(ctx);
        const ansaeLum = lumTot * 0.065 * ctx.wBar * (1.0 - ctx.wEllip);
        for (let k = 0; k < 2; k++) {
          const th = barTipAngle(ctx, k);
          pushCand(rTip * Math.cos(th), rTip * Math.sin(th), 0, 0.16, ansaeLum, 9.45, 0.08, 0.12, 0.0, 25.0);
        }
        if (params.knots > 0.08) {
          const aX2 = 0.17 * Math.max(params.barLen, 0.45);
          const barPhi = ctx.barAngleRad + Math.PI * 0.5;
          const x2Lum = lumTot * 0.075 * ctx.wBar * Math.min(params.knots, 1.0);
          pushCand(aX2 * Math.cos(barPhi), aX2 * Math.sin(barPhi), 0, 0.065, x2Lum, 6.42, 0.1, 0.82, 0.0, 40.0);
          pushCand(-aX2 * Math.cos(barPhi), -aX2 * Math.sin(barPhi), 0, 0.065, x2Lum, 6.42, 0.1, 0.82, 0.0, 40.0);
        }
      }
    }

      // Add top OB Super-Star Clusters (blue reflection nebulae!) & Giant H II Rosettes along spiral arms / rings
    const anchorBoost = 1.15;
    for (let i = 0; i < this.topObHiiAnchors.length && nCand < this.candidates.length; i++) {
      const a = this.topObHiiAnchors[i]!;
      const isOb = a.kind === 1;
      pushCand(
        a.x,
        a.y,
        a.z,
        Math.max(a.radius * 0.72, 0.024),
        a.lum1e6Lsun * anchorBoost,
        isOb ? Math.min(Math.max(a.logAge, 6.15), 7.4) : 6.32,
        a.logZ,
        isOb ? 0.35 : 0.92,
        0.0,
        1.0,
      );
    }

    for (let i = 0; i < nCand; i++) this.selectedOrder[i] = i;
    // Partial selection sort for top 24 lights (96 items * 24 = ~1,100 comparisons, zero JS array allocations!)
    const nKeep = Math.min(nCand, MAX_VOLUMETRIC_LIGHTS);
    for (let i = 0; i < nKeep; i++) {
      let bestIdx = i;
      let bestScore = this.candidates[this.selectedOrder[i]!]!.score;
      for (let j = i + 1; j < nCand; j++) {
        const sc = this.candidates[this.selectedOrder[j]!]!.score;
        if (sc > bestScore) {
          bestScore = sc;
          bestIdx = j;
        }
      }
      if (bestIdx !== i) {
        const tmp = this.selectedOrder[i]!;
        this.selectedOrder[i] = this.selectedOrder[bestIdx]!;
        this.selectedOrder[bestIdx] = tmp;
      }
    }

    // Write 40-float header (10 x vec4<f32>)
    u[0] = volScat;
    u[1] = godRays;
    u[2] = msBoost;
    u[3] = dustStr;

    u[4] = omR;
    u[5] = omG;
    u[6] = omB;
    u[7] = gMean;

    u[8] = gR;
    u[9] = gG;
    u[10] = gB;
    u[11] = nKeep;

    u[12] = c0x;
    u[13] = c0y;
    u[14] = c0z;
    u[15] = 1.0 / e0Xy;

    u[16] = c1x;
    u[17] = c1y;
    u[18] = c1z;
    u[19] = 1.0 / e1Xy;

    u[20] = 1.0 / e0Z;
    u[21] = 1.0 / e1Z;
    u[22] = e1Xy;
    u[23] = (2.0 * e1Xy) / 96.0; // Cascade-1 voxel size in h_R

    u[24] = coneAxX;
    u[25] = coneAxY;
    u[26] = coneAxZ;
    u[27] = Math.cos(coneHalfRad);

    u[28] = oiiiTint[0];
    u[29] = oiiiTint[1];
    u[30] = oiiiTint[2];
    u[31] = 0.85; // H II stratification strength

    u[32] = ifTint[0];
    u[33] = ifTint[1];
    u[34] = ifTint[2];
    u[35] = dynMerger ? 6.0 : 5.0; // Volumetric bounding ellipsoid XY semi-axis

    u[36] = c0x;
    u[37] = c0y;
    u[38] = c0z;
    u[39] = agnStr;

    // Write up to 24 VolumetricLightSource structs (8 floats = 32 bytes each, starting at float 40)
    const base256 = Math.max(camera.baseScale256, 1.0);
    // Physical 1/(4*pi) isotropic radiation dilution in base256^-2 surface-brightness units (zero artificial UV boost!)
    const inv4PiBase2 = 1.0 / (4.0 * Math.PI * base256 * base256);

    for (let i = 0; i < nKeep; i++) {
      const c = this.candidates[this.selectedOrder[i]!]!;
      // Smooth C1 rank taper on slots 20..23 prevents subtle light pop during rapid fly-throughs
      const rankTaper = nKeep < MAX_VOLUMETRIC_LIGHTS || i < 20 ? 1.0 : (24.5 - i) / 4.5;
      if (i === 0 && agnStr > 0.05 && !dynMerger) {
        // Blend warm golden bulge continuum + hot blue/emission-line AGN power-law spectrum!
        const bulgeLum = lumTot * bulgeFrac * 0.56;
        const agnLum = lumTot * 0.36 * agnStr;
        evalStarBandLutCpu(lut, bulgeLum, 9.88, 0.12, 0.0, this.scratchRgbA);
        evalStarBandLutCpu(lut, agnLum, 6.25, 0.05, 0.9, this.scratchRgbB);
        this.scratchRgbA[0] += this.scratchRgbB[0];
        this.scratchRgbA[1] += this.scratchRgbB[1];
        this.scratchRgbA[2] += this.scratchRgbB[2];
      } else {
        evalStarBandLutCpu(lut, c.lum1e6, c.logAge, c.logZ, c.fNeb, this.scratchRgbA);
      }

      const base = 40 + i * 8;
      u[base + 0] = c.x;
      u[base + 1] = c.y;
      u[base + 2] = c.z;
      u[base + 3] = c.rSoft * c.rSoft; // pre-squared r_soft^2 in h_R^2
      u[base + 4] = this.scratchRgbA[0] * inv4PiBase2 * rankTaper;
      u[base + 5] = this.scratchRgbA[1] * inv4PiBase2 * rankTaper;
      u[base + 6] = this.scratchRgbA[2] * inv4PiBase2 * rankTaper;
      u[base + 7] = c.coneWeight;
    }

    return u;
  }
}
