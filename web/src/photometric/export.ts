import type { CameraState, GoToFlightState } from '../rosse-core/camera';
import {
  RADIATIVE_SPLAT_3D_FLOATS,
  type DebugOverlayConfig,
  type ObsState,
  type PersistentGalaxyState,
  type ProceduralGalaxyParams,
} from './types';

/** Serialise persistent galaxy state cleanly to formatted JSON. */
export function serializeGalaxyState(state: PersistentGalaxyState): string {
  return JSON.stringify(state, null, 2);
}

const sceneFields = [
  'seed', 'nStellar', 'nDustEmit', 'nFgStars', 'bulge', 'bulgeSize', 'bulgeFlat', 'sersicN', 'thick',
  'halo', 'arms', 'pitchDeg', 'armStrength', 'armWidth', 'flocc', 'bar', 'barLen', 'barAngleDeg', 'ring',
  'ringR', 'nRings', 'dust', 'knots', 'intrinsicLum1e6LsunR', 'photometricLit', 'scaffoldOnly',
  'unrestricted', 'qualityTier', 'enableDiffuseStellar', 'enableFractalDust', 'enableHiiNebulae',
  'enableStarClusters', 'enableCameraStars', 'bpPseudobulge', 'warpStrength', 'warpAngleDeg', 'lopsidedM1',
  'quenchRadius', 'agnStrength', 'agnConeDeg', 'clumpVdi', 'tidalShells', 'streamStrength', 'mergerSep',
  'mergerAngleDeg', 'mergerMassRatio', 'collisionalRing', 'polarRing', 'polarTiltDeg', 'ramPressure',
  'ramAngleDeg', 'gcSwarm', 'winding', 'vary', 'prolate', 'boxyA4', 'isophoteTwistDeg', 'coreBreak',
  'sbfStrength', 'jetStrength', 'jetTiltDeg', 'shellTime', 'shellAxisDeg', 'streamCount', 'outerTail',
  'irregularMode', 'mergerActive', 'mStage', 'mTime', 'mPeri', 'mSpin1', 'mSpin2', 'mTilt', 'mEcc',
  'mFriction', 'mType1', 'mType2', 'mArms1', 'mArms2', 'mBar1', 'mBar2', 'companions', 'ovStar',
  'ovStarDist', 'ovStarAngleDeg', 'subjectMode', 'starSubjectBright',
] as const satisfies readonly (keyof ProceduralGalaxyParams)[];

const observationFields = [
  'surveyPreset', 'bandIds', 'bandWavelengthsUm', 'bandLabels', 'distanceMpc', 'redshiftZ',
  'displayPsfSigmaPx', 'exposureScale', 'enableDust', 'presentMode', 'viewSurveyMode', 'telescopeOptics',
  'provenanceFilter', 'dustStepsPerSlab', 'displayGainMult', 'halphaNarrowbandWeight', 'shaderDebugMode',
  'enableDeepField', 'deepFieldDensity', 'enableMilkyWayStars', 'spikeMode', 'spikeStrength',
  'enableLensing', 'einsteinRadius', 'lensAxisRatioQ', 'lensCoreRadius', 'lensPaDeg', 'shearGamma',
  'shearPhiDeg', 'enableLensedSource', 'sourceOffsetX', 'sourceOffsetY', 'sourceScale', 'sourceRedshiftZ',
  'lensMode', 'lensLock', 'cirrusStrength', 'artefactMode', 'starRings', 'ccdBleed', 'luptonQ',
  'volumetricScattering', 'godRayStrength', 'dustAlbedo', 'hgAnisotropyG', 'multiScatterBoost',
  'cameraPreset', 'apertureDiameterM', 'focalLengthM', 'exposureTimeSec', 'stackCount',
  'fullWellElectrons', 'readNoiseElectrons', 'skyMagArcsec2', 'enableDetectorNoise',
  'enableSaturationBleed', 'tonemapMode', 'autoExposure', 'meteringMode', 'adaptationTimeSec',
  'preferHdrDisplay', 'motionBlurStrength',
] as const satisfies readonly (keyof ObsState)[];

const cameraFields = [
  'inclDeg', 'azDeg', 'paDeg', 'winding', 'zoom', 'width', 'height', 'baseScale256', 'persp', 'panGal',
  'mode', 'flyPos', 'flyQuat', 'fovYDeg', 'flySpeed', 'nearClip', 'flyBankRad', 'freeZeroGFly',
  'autoPersp', 'flyVel', 'autoDistanceSpeed', 'goToFlight',
] as const satisfies readonly (keyof CameraState)[];

const flightFields = [
  'startPos', 'endPos', 'targetPos', 'startQuat', 'endQuat', 'startBankRad', 'elapsedSec', 'durationSec',
] as const satisfies readonly (keyof GoToFlightState)[];

const overlayFields = [
  'shaderDebugMode', 'showAxesAndDustBox', 'showDepthSlabPlanes', 'showMortonBricks', 'showHierarchyTree',
  'showSplatEllipses', 'ellipseColorBy', 'maxEllipses', 'ellipseSigma', 'showFlyReticle',
  'showCriticalCaustics',
] as const satisfies readonly (keyof DebugOverlayConfig)[];

function capturePrimitive(value: unknown): boolean {
  return value === null || typeof value === 'number' || typeof value === 'string' || typeof value === 'boolean';
}

function captureFields<T extends object>(state: T, fields: readonly (keyof T)[]): Partial<T> {
  const result: Partial<T> = {};
  for (const key of fields) {
    const value = state[key];
    if (capturePrimitive(value)) result[key] = value;
    else if (Array.isArray(value) && value.every(capturePrimitive)) result[key] = value.slice() as T[typeof key];
  }
  return result;
}

/** Export only the documented viewport settings, including from an imported share link. */
export function snapshotViewportState(state: PersistentGalaxyState, overlay: DebugOverlayConfig | null) {
  const camera = captureFields(state.camera, cameraFields);
  if (state.camera.goToFlight && typeof state.camera.goToFlight === 'object') {
    Object.assign(camera, { goToFlight: captureFields(state.camera.goToFlight, flightFields) });
  }
  return {
    scene: {
      version: state.version,
      params: captureFields(state.params, sceneFields),
      camera,
      obs: captureFields(state.obs, observationFields),
    },
    debugOverlay: overlay ? captureFields(overlay, overlayFields) : null,
  };
}

/** Add uncompressed UTF-8 provenance before IEND, preserving the existing PNG chunks. */
export async function embedViewportMetadata(png: Blob, json: string): Promise<Blob> {
  // A canvas-created PNG ends with the fixed, zero-length IEND chunk.
  const iend = Uint8Array.of(0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130);
  const endStart = png.size - iend.length;
  const end = new Uint8Array(await png.slice(endStart).arrayBuffer());
  if (endStart < 8 || end.length !== iend.length || !iend.every((byte, i) => end[i] === byte)) {
    throw new Error('Viewport PNG has no terminal IEND chunk');
  }

  const data = new TextEncoder().encode('Rosse viewport\0\0\0\0\0' + json);
  const chunk = new Uint8Array(data.length + 12);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length);
  chunk.set([105, 84, 88, 116], 4); // iTXt
  chunk.set(data, 8);
  let crc = 0xffffffff;
  for (const byte of chunk.subarray(4, -4)) {
    crc ^= byte;
    for (let i = 0; i < 8; i++) {
      crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
    }
  }
  view.setUint32(chunk.length - 4, (crc ^ 0xffffffff) >>> 0);
  return new Blob([png.slice(0, endStart), chunk, end], { type: 'image/png' });
}

/** Encode state into a shareable URL hash string. */
export function encodeStateToHash(state: PersistentGalaxyState): string {
  const bytes = new TextEncoder().encode(JSON.stringify(state));
  let bin = '';
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i] ?? 0);
  }
  return '#state=' + btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** Decode state from a URL hash string (returns null if invalid/absent). */
export function decodeStateFromHash(hash: string): PersistentGalaxyState | null {
  if (!hash.startsWith('#state=')) return null;
  try {
    const b64 = hash.slice(7).replace(/-/g, '+').replace(/_/g, '/');
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const parsed = JSON.parse(new TextDecoder().decode(bytes)) as PersistentGalaxyState;
    return parsed?.version === 'galaxy-jepa-s0-v2' ||
      parsed?.version === 'galaxy-jepa-s0-v3' ||
      parsed?.version === 'galaxy-jepa-s0-v4' ||
      parsed?.version === 'galaxy-jepa-s0-v5'
      ? parsed
      : null;
  } catch {
    return null;
  }
}

/**
 * Export standard binary little-endian 3DGS `.ply` file (compatible with Blender / SuperSplat).
 */
export function exportSplatsToPly(splats: Float32Array, count: number): Uint8Array<ArrayBuffer> {
  const header = [
    'ply',
    'format binary_little_endian 1.0',
    `element vertex ${count}`,
    'property float x',
    'property float y',
    'property float z',
    'property float f_dc_0',
    'property float f_dc_1',
    'property float f_dc_2',
    'property float opacity',
    'property float scale_0',
    'property float scale_1',
    'property float scale_2',
    'property float rot_0',
    'property float rot_1',
    'property float rot_2',
    'property float rot_3',
    'end_header\n',
  ].join('\n');

  const headerBytes = new TextEncoder().encode(header);
  const floatsPerVertex = 14;
  const bodyBytes = count * floatsPerVertex * 4;
  const out = new Uint8Array(new ArrayBuffer(headerBytes.length + bodyBytes));
  out.set(headerBytes, 0);
  const view = new DataView(out.buffer, headerBytes.length);

  for (let i = 0; i < count; i++) {
    const s = i * RADIATIVE_SPLAT_3D_FLOATS;
    const off = i * floatsPerVertex * 4;
    const x = splats[s + 0] ?? 0;
    const y = splats[s + 1] ?? 0;
    const z = splats[s + 2] ?? 0;
    const sx = Math.log(Math.max(splats[s + 4] ?? 0.05, 1e-4));
    const sy = Math.log(Math.max(splats[s + 5] ?? 0.05, 1e-4));
    const sz = Math.log(Math.max(splats[s + 6] ?? 0.05, 1e-4));
    const qx = splats[s + 8] ?? 0;
    const qy = splats[s + 9] ?? 0;
    const qz = splats[s + 10] ?? 0;
    const qw = splats[s + 11] ?? 1;
    const logAmp = splats[s + 12] ?? 0;
    const lum = Math.min(Math.max(logAmp > 20 ? logAmp : Math.log1p(Math.exp(logAmp)), 0.01), 50);
    const dc = (Math.min(lum * 0.08, 1.0) - 0.5) / 0.28209479;

    view.setFloat32(off + 0, x, true);
    view.setFloat32(off + 4, y, true);
    view.setFloat32(off + 8, z, true);
    view.setFloat32(off + 12, dc, true);
    view.setFloat32(off + 16, dc, true);
    view.setFloat32(off + 20, dc, true);
    view.setFloat32(off + 24, 0.5, true);
    view.setFloat32(off + 28, sx, true);
    view.setFloat32(off + 32, sy, true);
    view.setFloat32(off + 36, sz, true);
    view.setFloat32(off + 40, qw, true);
    view.setFloat32(off + 44, qx, true);
    view.setFloat32(off + 48, qy, true);
    view.setFloat32(off + 52, qz, true);
  }
  return out;
}

/**
 * Export compact 32-byte-per-splat `.splat` format.
 */
export function exportSplatsToDotSplat(splats: Float32Array, count: number): Uint8Array<ArrayBuffer> {
  const bytesPerSplat = 32;
  const out = new Uint8Array(new ArrayBuffer(count * bytesPerSplat));
  const dv = new DataView(out.buffer);
  for (let i = 0; i < count; i++) {
    const s = i * RADIATIVE_SPLAT_3D_FLOATS;
    const o = i * bytesPerSplat;
    dv.setFloat32(o + 0, splats[s + 0] ?? 0, true);
    dv.setFloat32(o + 4, splats[s + 1] ?? 0, true);
    dv.setFloat32(o + 8, splats[s + 2] ?? 0, true);
    dv.setFloat32(o + 12, splats[s + 4] ?? 0.05, true);
    dv.setFloat32(o + 16, splats[s + 5] ?? 0.05, true);
    dv.setFloat32(o + 20, splats[s + 6] ?? 0.05, true);
    out[o + 24] = 220;
    out[o + 25] = 210;
    out[o + 26] = 240;
    out[o + 27] = 160;
    out[o + 28] = Math.round(((splats[s + 11] ?? 1) * 0.5 + 0.5) * 255);
    out[o + 29] = Math.round(((splats[s + 8] ?? 0) * 0.5 + 0.5) * 255);
    out[o + 30] = Math.round(((splats[s + 9] ?? 0) * 0.5 + 0.5) * 255);
    out[o + 31] = Math.round(((splats[s + 10] ?? 0) * 0.5 + 0.5) * 255);
  }
  return out;
}
