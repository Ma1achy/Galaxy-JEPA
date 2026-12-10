import {
  cameraFocalPx,
  cameraRotationMatrix,
  cameraScalePx,
  projectPoint3DToScreen,
  type CameraState,
} from '../rosse-core/camera';
import { evaluateDynamicalMerger, isDynamicalMergerEnabled } from './sim/merger-sim';
import { resolveBandWavelengthsUm } from './spectra';
import type {
  ArtefactOverlayMode,
  DiffractionSpikeMode,
  ObsState,
  ProceduralGalaxyParams,
  StrongLensMode,
  ViewSurveyModeId,
} from './types';

export function viewSurveyModeToIndex(mode: ViewSurveyModeId | undefined): number {
  switch (mode ?? 'mode_a') {
    case 'mode_a':
      return 0;
    case 'sdss':
      return 1;
    case 'decals':
      return 2;
    case 'hst':
      return 3;
    case 'jwst':
      return 4;
    case 'euclid':
      return 5;
    case 'roman':
      return 6;
    case 'galex':
      return 7;
  }
}

export function spikeModeToIndex(mode: DiffractionSpikeMode | undefined): number {
  switch (mode ?? 'hst_4vane') {
    case 'jwst_6plus2':
      return 0;
    case 'hst_4vane':
      return 1;
    case 'ground_moffat':
      return 2;
    case 'clean':
      return 3;
    case 'roman_6vane':
      return 4;
    case 'euclid_6vane':
      return 5;
  }
}

export function lensModeToIndex(mode: StrongLensMode | undefined): number {
  switch (mode ?? 'single') {
    case 'single':
      return 0;
    case 'quasar_cross':
      return 1;
    case 'cluster':
      return 2;
    case 'double_ring':
      return 3;
  }
}

export function artefactModeToIndex(mode: ArtefactOverlayMode | undefined): number {
  switch (mode ?? 'none') {
    case 'none':
      return 0;
    case 'trail':
      return 1;
    case 'ghost':
      return 2;
    case 'cosmic':
      return 3;
  }
}

/**
 * Flat-LambdaCDM angular-diameter distance lensing efficiency ratio eta(z_l, z_s) = D_ls / D_s
 * (Omega_m = 0.30, Omega_Lambda = 0.70, accurate 16-point Simpson comoving distance integral).
 */
export function lensingDistanceRatioEta(zLens: number, zSource: number): number {
  const zl = Math.max(zLens, 0.005);
  const zs = Math.max(zSource, zl + 0.02);
  const comovingChi = (zMax: number): number => {
    const N = 16;
    const h = zMax / N;
    const ezInv = (z: number): number => {
      const zp1 = 1.0 + z;
      return 1.0 / Math.sqrt(0.3 * zp1 * zp1 * zp1 + 0.7);
    };
    let s = ezInv(0) + ezInv(zMax);
    for (let i = 1; i < N; i++) {
      s += (i % 2 === 1 ? 4.0 : 2.0) * ezInv(i * h);
    }
    return (s * h) / 3.0;
  };
  const chiL = comovingChi(zl);
  const chiS = Math.max(comovingChi(zs), 1e-5);
  // In spatially flat FLRW: D_A(z1, z2) = (chi(z2) - chi(z1)) / (1 + z2) => D_ls / D_s === (chi_s - chi_l) / chi_s!
  return Math.min(Math.max((chiS - chiL) / chiS, 0.05), 0.98);
}

export interface CompiledLensAndSkyUniforms {
  /** [enable_lensing, einstein_r_px, lens_q, lens_core_px] */
  lensCfg0: [number, number, number, number];
  /** [cos_pa, sin_pa, shear_g1, shear_g2] */
  lensCfg1: [number, number, number, number];
  /** [enable_deep_field, enable_mw_stars, spike_mode, spike_strength] */
  skyCfg: [number, number, number, number];
  /** 32 floats (128 bytes, 8 x vec4<f32>) matching WGSL SkyLensExtraUniform. */
  extraUniformF32: Float32Array<ArrayBuffer>;
}

/**
 * Compile Keeton (2001) multi-mode NIE + External Shear strong lensing, Tolman surface-brightness
 * calibration, and 4-pi deep-field sky uniforms projected consistently through Orbit or 6-DOF Fly.
 */
export function compileLensAndSkyUniforms(
  params: ProceduralGalaxyParams,
  camera: CameraState,
  obs: ObsState,
  showCritCaustics = false,
): CompiledLensAndSkyUniforms {
  // Keep lensing pipeline active whenever checkbox is checked (even at einsteinRadius = 0 so scrubbing 0 -> 1.5 is pop-free!)
  const enableLensing = Boolean(obs.enableLensing);

  let primary3D: [number, number, number] = [0, 0, 0];
  let secondary3D: [number, number, number] | null = null;
  let secondaryMassRatio = params.mergerMassRatio ?? 0.45;

  if (isDynamicalMergerEnabled(params)) {
    const mState = evaluateDynamicalMerger(params);
    primary3D = mState.core0;
    secondary3D = mState.core1;
    secondaryMassRatio = mState.gals[1].mass;
  } else if ((params.mergerSep ?? 0) > 0.02) {
    const sep = params.mergerSep ?? 1.9;
    const mAng = ((params.mergerAngleDeg ?? 38) * Math.PI) / 180;
    secondary3D = [
      sep * Math.cos(mAng),
      sep * Math.sin(mAng),
      sep * 0.16 * Math.sin(mAng * 1.5),
    ];
  }

  const projPrimary = projectPoint3DToScreen(camera, primary3D[0], primary3D[1], primary3D[2]);
  const lensCx = projPrimary ? projPrimary[0] : camera.width * 0.5;
  const lensCy = projPrimary ? projPrimary[1] : camera.height * 0.5;

  let sLensPx = cameraScalePx(camera);
  if (camera.mode === 'fly') {
    const depth = projPrimary ? Math.max(projPrimary[2], 0.25) : 6.0;
    sLensPx = cameraFocalPx(camera) / depth;
  }

  // Smooth C1 lens redshift mapping (eliminates [0.00..0.18] redshiftZ deadzone!)
  const zLens = 0.035 + 0.965 * Math.max(obs.redshiftZ, 0.0);
  const zSrc = Math.max(obs.sourceRedshiftZ ?? 1.85, zLens + 0.20);
  const etaPrimary = lensingDistanceRatioEta(zLens, zSrc);
  const etaScale = enableLensing ? etaPrimary / 0.76 : 0.0;
  const thetaEPx = enableLensing ? Math.max(obs.einsteinRadius ?? 0, 0.0) * sLensPx * etaScale : 0.0;
  const lensQ = Math.min(Math.max(obs.lensAxisRatioQ ?? 0.78, 0.18), 0.9999);
  // Physical SLACS de Vaucouleurs/cuspy nuclear core (~0.004 h_R default instead of over-soft 0.04)
  const corePx = Math.max(obs.lensCoreRadius ?? 0.004, 0.0) * sLensPx;

  const paRad = (((obs.lensPaDeg ?? 0) + camera.paDeg) * Math.PI) / 180;
  const cosPa = Math.cos(paRad);
  const sinPa = Math.sin(paRad);

  const gamma = enableLensing ? Math.min(Math.max(obs.shearGamma ?? 0.035, 0.0), 0.45) : 0.0;
  const phiG = ((obs.shearPhiDeg ?? 25) * Math.PI) / 180;
  const g1 = gamma * Math.cos(2 * phiG);
  const g2 = gamma * Math.sin(2 * phiG);

  let compEnable = 0.0;
  let compCx = camera.width * 0.5;
  let compCy = camera.height * 0.5;
  let compEinsteinPx = 0.0;
  if (enableLensing && secondary3D) {
    const projComp = projectPoint3DToScreen(
      camera,
      secondary3D[0],
      secondary3D[1],
      secondary3D[2],
    );
    if (projComp) {
      compEnable = 1.0;
      compCx = projComp[0];
      compCy = projComp[1];
      compEinsteinPx =
        thetaEPx * Math.sqrt(Math.min(Math.max(secondaryMassRatio, 0.08), 1.0));
    }
  }

  const rCam = cameraRotationMatrix(camera);
  const sPx = Math.max(cameraScalePx(camera), 1e-4);
  const pxPerRad =
    camera.mode === 'fly' ? Math.max(cameraFocalPx(camera), 128) : Math.max(sPx * 14, 128);
  let panVxPx = 0;
  let panVyPx = 0;
  if (camera.mode !== 'fly') {
    const pgx = camera.panGal[0] ?? 0;
    const pgy = camera.panGal[1] ?? 0;
    const pgz = camera.panGal[2] ?? 0;
    panVxPx = ((rCam[0] ?? 1) * pgx + (rCam[1] ?? 0) * pgy + (rCam[2] ?? 0) * pgz) * sPx;
    panVyPx = ((rCam[3] ?? 0) * pgx + (rCam[4] ?? 1) * pgy + (rCam[5] ?? 0) * pgz) * sPx;
  }

  const offXPx = (obs.sourceOffsetX ?? 0.04) * sLensPx;
  const offYPx = (obs.sourceOffsetY ?? 0.02) * sLensPx;

  let wx = 0;
  let wy = 0;
  let wz = -1;
  if (obs.lensLock === false) {
    // World-sphere-locked background source: orbiting the foreground lens slides the source across caustics!
    const offRadX = ((obs.sourceOffsetX ?? 0.04) * sLensPx) / pxPerRad;
    const offRadY = ((obs.sourceOffsetY ?? 0.02) * sLensPx) / pxPerRad;
    const nrm = Math.hypot(offRadX, offRadY, 1.0);
    wx = offRadX / nrm;
    wy = -1.0 / nrm;
    wz = offRadY / nrm;
  } else {
    // Lens-sky-locked alignment: center on mass-weighted two-halo barycentre when a companion halo is active!
    const wComp = compEnable > 0.5 ? secondaryMassRatio / (1.0 + secondaryMassRatio) : 0.0;
    const anchorCx = lensCx * (1.0 - wComp) + compCx * wComp;
    const anchorCy = lensCy * (1.0 - wComp) + compCy * wComp;
    const dvx = (anchorCx + offXPx - camera.width * 0.5 + panVxPx) / pxPerRad;
    const dvy = (anchorCy + offYPx - camera.height * 0.5 + panVyPx) / pxPerRad;
    const dvz = -1.0;
    const dvn = Math.hypot(dvx, dvy, dvz);
    const ux = dvx / dvn;
    const uy = dvy / dvn;
    const uz = dvz / dvn;
    wx = (rCam[0] ?? 1) * ux + (rCam[3] ?? 0) * uy + (rCam[6] ?? 0) * uz;
    wy = (rCam[1] ?? 0) * ux + (rCam[4] ?? 1) * uy + (rCam[7] ?? 0) * uz;
    wz = (rCam[2] ?? 0) * ux + (rCam[5] ?? 0) * uy + (rCam[8] ?? 1) * uz;
  }

  const srcAngScale = Math.max(((obs.sourceScale ?? 0.14) * sLensPx) / pxPerRad, 0.002);
  const enableSrc = (obs.enableLensedSource ?? enableLensing) && enableLensing ? 1.0 : 0.0;

  // Calibrated Tolman AB surface brightness (nMgy / ref-px)
  const distScale = Math.pow(100.0 / Math.max(obs.distanceMpc, 10.0), 2.0);
  const tolmanAb = Math.pow((1.0 + 1.85) / (1.0 + zSrc), 3.0);
  const lensFluxCalibNmgyPx = 0.24 * distScale * tolmanAb;

  // Secondary redshift plane ratio for Double Einstein Ring (scales smoothly with zSrc — zero [0.5..2.04] deadzone!)
  const zInnerSrc = Math.max(zLens + 0.18, 0.28 + 0.26 * zSrc);
  const etaInnerRing = lensingDistanceRatioEta(zLens, Math.min(zInnerSrc, zSrc * 0.82)) / Math.max(etaPrimary, 0.1);

  // Smooth C1 elliptical weight (eliminates 0 -> 0.55 SBF cliff at bulge = 0.75!)
  const armAct = params.armStrength * Math.min(Math.max(0, Math.round(params.arms)), 1);
  const tBulge = Math.min(Math.max((params.bulge - 0.55) / 0.33, 0.0), 1.0);
  const tArm = Math.min(Math.max(armAct / 0.28, 0.0), 1.0);
  const wEll = tBulge * tBulge * (3.0 - 2.0 * tBulge) * (1.0 - tArm * tArm * (3.0 - 2.0 * tArm));
  const isEllip = wEll;
  const sbfStrength = params.sbfStrength ?? 0.55 * wEll;

  const effLambdas = resolveBandWavelengthsUm(obs);
  const extra = new Float32Array(new ArrayBuffer(128));
  // vec4 0..3 (indices 0..15): backward-compatible with S0 v3 layout
  extra.set([lensCx, lensCy, compEnable, compEinsteinPx], 0);
  extra.set([compCx, compCy, enableSrc, srcAngScale], 4);
  extra.set([wx, wy, wz, zSrc], 8);
  extra.set(
    [
      effLambdas[1],
      obs.deepFieldDensity ?? 0.35,
      showCritCaustics ? 1.0 : 0.0,
      camera.zoom,
    ],
    12,
  );
  // vec4 4 (indices 16..19): all 3 active survey band wavelengths + lens topology mode
  extra.set(
    [
      effLambdas[0],
      effLambdas[1],
      effLambdas[2],
      lensModeToIndex(obs.lensMode),
    ],
    16,
  );
  // vec4 5 (indices 20..23): cosmological distance ratios + dynamical mTime + lens scale px
  extra.set([etaPrimary, etaInnerRing, params.mTime ?? 10.0, sLensPx], 20);
  // vec4 6 (indices 24..27): SBF grain, IFN cirrus (off in canonical linear readback unless explicitly requested), pupil glare rings, CCD bleed
  const defaultCirrus = obs.presentMode === 2 ? 0.0 : 0.04;
  extra.set(
    [
      sbfStrength,
      obs.cirrusStrength ?? defaultCirrus,
      obs.starRings ?? 0.0,
      obs.ccdBleed ?? 0.0,
    ],
    24,
  );
  // vec4 7 (indices 28..31): detector artefact mode, calibrated lens flux scale, elliptical flag, Mode B post-process ID
  extra.set(
    [
      artefactModeToIndex(obs.artefactMode),
      lensFluxCalibNmgyPx,
      isEllip,
      viewSurveyModeToIndex(obs.viewSurveyMode),
    ],
    28,
  );

  const isModeA = (obs.viewSurveyMode ?? 'mode_a') === 'mode_a';
  let effSpikeIdx = spikeModeToIndex(obs.spikeMode);
  let effSpikeStr = obs.spikeStrength ?? 0.85;
  if (isModeA && obs.telescopeOptics !== undefined) {
    if (obs.telescopeOptics === 'off') {
      effSpikeIdx = 3; // clean (0 diffraction spikes, perfect optics)
      effSpikeStr = 0.0;
    } else if (obs.telescopeOptics === 'hst') {
      effSpikeIdx = 1; // HST 4-vane spider spikes
      effSpikeStr = obs.spikeStrength ?? 0.85;
    } else if (obs.telescopeOptics === 'jwst') {
      effSpikeIdx = 0; // JWST 6+2 hexagonal spikes
      effSpikeStr = obs.spikeStrength ?? 0.85;
    }
  }

  return {
    lensCfg0: [enableLensing ? 1.0 : 0.0, thetaEPx, lensQ, corePx],
    lensCfg1: [cosPa, sinPa, g1, g2],
    skyCfg: [
      obs.enableDeepField !== false && (obs.deepFieldDensity ?? 0.35) > 1e-4 ? 1.0 : 0.0,
      obs.enableMilkyWayStars !== false ? 1.0 : 0.0,
      effSpikeIdx,
      effSpikeStr,
    ],
    extraUniformF32: extra,
  };
}
