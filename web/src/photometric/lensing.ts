import {
  cameraFocalPx,
  cameraRotationMatrix,
  cameraScalePx,
  projectPoint3DToScreen,
  type CameraState,
} from '../rosse-core/camera';
import type { DiffractionSpikeMode, ObsState, ProceduralGalaxyParams } from './types';

export function spikeModeToIndex(mode: DiffractionSpikeMode | undefined): number {
  switch (mode ?? 'jwst_6plus2') {
    case 'jwst_6plus2':
      return 0;
    case 'hst_4vane':
      return 1;
    case 'ground_moffat':
      return 2;
    case 'clean':
      return 3;
  }
}

export interface CompiledLensAndSkyUniforms {
  /** [enable_lensing, einstein_r_px, lens_q, lens_core_px] */
  lensCfg0: [number, number, number, number];
  /** [cos_pa, sin_pa, shear_g1, shear_g2] */
  lensCfg1: [number, number, number, number];
  /** [enable_deep_field, enable_mw_stars, spike_mode, spike_strength] */
  skyCfg: [number, number, number, number];
  /** 16 floats (64 bytes) matching WGSL SkyLensExtraUniform. */
  extraUniformF32: Float32Array<ArrayBuffer>;
}

/**
 * Compile Keeton (2001) NIE + External Shear lensing & 4-pi deep-field sky uniforms
 * projected consistently through the active Orbit or 6-DOF Fly camera.
 */
export function compileLensAndSkyUniforms(
  params: ProceduralGalaxyParams,
  camera: CameraState,
  obs: ObsState,
  showCritCaustics = false,
): CompiledLensAndSkyUniforms {
  const enableLensing = (obs.enableLensing ?? false) && (obs.einsteinRadius ?? 0) > 1e-4;
  const projPrimary = projectPoint3DToScreen(camera, 0, 0, 0);
  const lensCx = projPrimary ? projPrimary[0] : camera.width * 0.5;
  const lensCy = projPrimary ? projPrimary[1] : camera.height * 0.5;

  // Angular pixel scale at the primary lens plane
  let sLensPx = cameraScalePx(camera);
  if (camera.mode === 'fly') {
    const depth = projPrimary ? Math.max(projPrimary[2], 0.25) : 6.0;
    sLensPx = cameraFocalPx(camera) / depth;
  }

  const thetaEPx = enableLensing ? (obs.einsteinRadius ?? 0) * sLensPx : 0.0;
  const lensQ = Math.min(Math.max(obs.lensAxisRatioQ ?? 0.78, 0.18), 0.9999);
  const corePx = Math.max(obs.lensCoreRadius ?? 0.04, 0.0) * sLensPx;

  const paRad = (((obs.lensPaDeg ?? 0) + camera.paDeg) * Math.PI) / 180;
  const cosPa = Math.cos(paRad);
  const sinPa = Math.sin(paRad);

  const gamma = enableLensing ? Math.min(Math.max(obs.shearGamma ?? 0.04, 0.0), 0.45) : 0.0;
  const phiG = ((obs.shearPhiDeg ?? 25) * Math.PI) / 180;
  const g1 = gamma * Math.cos(2 * phiG);
  const g2 = gamma * Math.sin(2 * phiG);

  // Secondary companion halo during galaxy mergers (bimodal lens potential!)
  let compEnable = 0.0;
  let compCx = camera.width * 0.5;
  let compCy = camera.height * 0.5;
  let compEinsteinPx = 0.0;
  const sep = params.mergerSep ?? 0;
  if (enableLensing && sep > 0.15) {
    const mAng = ((params.mergerAngleDeg ?? 38) * Math.PI) / 180;
    const cx3 = sep * Math.cos(mAng);
    const cy3 = sep * Math.sin(mAng);
    const cz3 = sep * 0.16 * Math.sin(mAng * 1.5);
    const projComp = projectPoint3DToScreen(camera, cx3, cy3, cz3);
    if (projComp) {
      compEnable = 1.0;
      compCx = projComp[0];
      compCy = projComp[1];
      compEinsteinPx = thetaEPx * Math.sqrt(Math.min(Math.max(params.mergerMassRatio ?? 0.45, 0.08), 1.0));
    }
  }

  // World celestial direction of the dedicated lensed background source galaxy (matching WGSL pixel_to_world_dir)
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
  const offXPx = (obs.sourceOffsetX ?? 0.055) * sLensPx;
  const offYPx = (obs.sourceOffsetY ?? 0.025) * sLensPx;
  const dvx = (lensCx + offXPx - camera.width * 0.5 + panVxPx) / pxPerRad;
  const dvy = (lensCy + offYPx - camera.height * 0.5 + panVyPx) / pxPerRad;
  const dvz = -1.0;
  const dvn = Math.hypot(dvx, dvy, dvz);
  const ux = dvx / dvn;
  const uy = dvy / dvn;
  const uz = dvz / dvn;
  // R_cam^T * u_view
  const wx = (rCam[0] ?? 1) * ux + (rCam[3] ?? 0) * uy + (rCam[6] ?? 0) * uz;
  const wy = (rCam[1] ?? 0) * ux + (rCam[4] ?? 1) * uy + (rCam[7] ?? 0) * uz;
  const wz = (rCam[2] ?? 0) * ux + (rCam[5] ?? 0) * uy + (rCam[8] ?? 1) * uz;

  const srcAngScale = Math.max(((obs.sourceScale ?? 0.16) * sLensPx) / pxPerRad, 0.003);
  const enableSrc = (obs.enableLensedSource ?? enableLensing) && enableLensing ? 1.0 : 0.0;

  const extra = new Float32Array(new ArrayBuffer(64));
  extra.set([lensCx, lensCy, compEnable, compEinsteinPx], 0);
  extra.set([compCx, compCy, enableSrc, srcAngScale], 4);
  extra.set([wx, wy, wz, obs.sourceRedshiftZ ?? 1.85], 8);
  extra.set(
    [
      obs.bandWavelengthsUm[1] ?? 0.55,
      obs.deepFieldDensity ?? 1.0,
      showCritCaustics ? 1.0 : 0.0,
      camera.zoom,
    ],
    12,
  );

  return {
    lensCfg0: [enableLensing ? 1.0 : 0.0, thetaEPx, lensQ, corePx],
    lensCfg1: [cosPa, sinPa, g1, g2],
    skyCfg: [
      obs.enableDeepField !== false ? 1.0 : 0.0,
      obs.enableMilkyWayStars !== false ? 1.0 : 0.0,
      spikeModeToIndex(obs.spikeMode),
      obs.spikeStrength ?? 1.0,
    ],
    extraUniformF32: extra,
  };
}
