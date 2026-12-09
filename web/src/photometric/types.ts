import type { CameraState } from '../rosse-core/camera';

export const RADIATIVE_SPLAT_3D_FLOATS = 16; // 64 bytes
export const SPLAT_RESIDUAL_FLOATS = 16; // 64 bytes
export const PROJECTED_SPLAT_2D_FLOATS = 12; // 48 bytes

export const SplatComponent = {
  BULGE: 0,
  HALO: 1,
  BAR: 2,
  RING: 3,
  DISC: 4,
  STREAM: 5,
  CLUMP: 6,
  DUST_EMISSION: 7,
  SHELL: 8,
  TIDAL: 9,
} as const;

export const SplatProvenance = {
  PROCEDURAL_SCAFFOLD: 0,
  LEARNED_RESIDUAL: 1,
  PROCEDURAL_SUB_PSF_LOD: 2,
  LEARNED_SUB_PSF_LOD: 3,
} as const;

export type SurveyPresetId =
  | 'galex_uv'
  | 'sdss_opt'
  | 'hst_opt'
  | 'euclid_vis_nir'
  | 'roman_wfi'
  | 'jwst_nircam'
  | 'jwst_miri'
  | 'herschel_fir'
  | 'custom_lambda';

export interface ProceduralGalaxyParams {
  seed: number;
  nStellar: number;
  nDustEmit: number;
  bulge: number;
  bulgeSize: number;
  bulgeFlat: number;
  sersicN: number;
  thick: number;
  halo: number;
  arms: number;
  pitchDeg: number;
  armStrength: number;
  armWidth: number;
  flocc: number;
  bar: number;
  barLen: number;
  barAngleDeg: number;
  ring: number;
  ringR: number;
  nRings: number;
  dust: number;
  knots: number;
  totalFluxNmgy: number;
  photometricLit: boolean;
  scaffoldOnly: boolean;
  unrestricted: boolean;
}

export interface ObsState {
  surveyPreset: SurveyPresetId;
  bandWavelengthsUm: [number, number, number];
  bandLabels: [string, string, string];
  psfSigmaPx: number;
  exposureScale: number;
  enableDust: boolean;
  redshiftZ: number;
  spikeMode: 0 | 1 | 2; // 0=off, 1=HST 4-spike, 2=JWST 6-spike
  provenanceFilter: -1 | 0 | 1 | 2; // -1 = all, 0 = scaffold, 1 = residual, 2 = sub-PSF LOD
  observedBandNote: 'Simulated Procedural' | 'Observed Band' | 'Predicted Band';
}

export interface PersistentGalaxyState {
  version: 'galaxy-jepa-s0-v1';
  params: ProceduralGalaxyParams;
  camera: CameraState;
  obs: ObsState;
}

/** Float32 -> IEEE-754 float16 (uint16) matching WGSL pack2x16float. */
export function f32ToF16Bits(val: number): number {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0] ?? 0;
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x7fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x800000) >>> (1 - exp);
    return sign | ((m + 0x1000) >>> 13);
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x1000) >>> 13);
}

/** Pack two floats into a float32 bit-pattern matching WGSL pack2x16float. */
export function packHalf2x16AsF32(a: number, b: number): number {
  const u = new Uint32Array(1);
  const f = new Float32Array(u.buffer);
  u[0] = (f32ToF16Bits(a) | (f32ToF16Bits(b) << 16)) >>> 0;
  return f[0] ?? 0;
}

export function u32BitsAsF32(v: number): number {
  const u = new Uint32Array(1);
  const f = new Float32Array(u.buffer);
  u[0] = v >>> 0;
  return f[0] ?? 0;
}

export function packPopulationWord(
  clsId: number,
  component: number,
  provenance = 0,
  flags = 0,
): number {
  return (
    ((clsId & 0xff) |
      ((component & 0xf) << 8) |
      ((provenance & 0x3) << 12) |
      ((flags & 0x3ffff) << 14)) >>>
    0
  );
}
