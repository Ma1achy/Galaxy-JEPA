import type { CameraState } from '../rosse-core/camera';

export const RADIATIVE_SPLAT_3D_FLOATS = 16; // 64 bytes (measured via wgsl_reflect)
export const SPLAT_RESIDUAL_FLOATS = 16; // 64 bytes (measured via wgsl_reflect)
export const PROJECTED_SPLAT_2D_FLOATS = 16; // 64 bytes (expanded with 4-slab weights vec4<f32>)

export const SplatComponent = {
  BULGE: 0,
  HALO: 1,
  BAR: 2,
  RING: 3,
  DISC: 4,
  STREAM: 5,
  CLUMP: 6,
  DUST_EMISSION: 7,
  FOREGROUND_STAR: 8,
} as const;

export const SplatProvenance = {
  PROCEDURAL_SCAFFOLD: 0,
  LEARNED_RESIDUAL: 1,
  PROCEDURAL_SUB_PSF_LOD: 2,
  LEARNED_SUB_PSF_LOD: 3,
} as const;

export const SplatFlags = {
  IS_DUST_EMISSION: 1,
  IS_FOREGROUND_STAR: 2,
} as const;

export type SurveyPresetId =
  | 'sdss_opt'
  | 'nir_roman_jwst'
  | 'galex_uv'
  | 'jwst_miri'
  | 'custom_bands'
  | 'custom_lambda';

/**
 * GPU shader inspection modes (packed in ObsUniform.counts_pad.w when presentMode == 1):
 * 0 = Photometric Radiative Composite
 * 1 = 3D Dust Optical Depth tau_V Heatmap (Inferno)
 * 2 = Shared 4-Slab View-Depth Slice Map (Cyan/Green/Amber/Magenta)
 * 3 = 4-Ary Splat Hierarchy Level False-Colour (L0 Blue / L1 Green / L2 Gold / L3 Magenta)
 * 4 = Astrophysical Component ID False-Colour (Bulge/Disc/Bar/Ring/SF Clump/Halo/Dust/FG)
 * 5 = Splat Footprint Overdraw Heatmap (Turbo)
 */
export type ShaderDebugMode = 0 | 1 | 2 | 3 | 4 | 5;

export interface DebugOverlayConfig {
  shaderDebugMode: ShaderDebugMode;
  showAxesAndDustBox: boolean;
  showDepthSlabPlanes: boolean;
  showMortonBricks: boolean;
  showHierarchyTree: boolean;
  showSplatEllipses: boolean;
  ellipseColorBy: 'component' | 'hierarchy';
  maxEllipses: number;
  ellipseSigma: number;
  showFlyReticle: boolean;
}

export interface ProceduralGalaxyParams {
  seed: number;
  nStellar: number;
  nDustEmit: number;
  nFgStars: number;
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
  /** Intrinsic rest-frame SDSS r-band luminosity in units of 10^6 L_{sun,r}. */
  intrinsicLum1e6LsunR: number;
  photometricLit: boolean;
  scaffoldOnly: boolean;
  unrestricted: boolean;
}

export interface ObsState {
  surveyPreset: SurveyPresetId;
  bandIds: [string, string, string];
  bandWavelengthsUm: [number, number, number];
  bandLabels: [string, string, string];
  /** Luminosity distance D_L in Mpc (converts intrinsic L_r -> observed nMgy). */
  distanceMpc: number;
  redshiftZ: number;
  /** Display-only viewport PSF smoothing sigma (px); ignored in canonical linear mode. */
  displayPsfSigmaPx: number;
  exposureScale: number;
  enableDust: boolean;
  /** 0 = canonical linear pre-tonemap output (nMgy/px); 1 = presentation Lupton tonemap. */
  presentMode: 0 | 1;
  provenanceFilter: -1 | 0 | 1 | 2;
  /** Raymarch samples per view-depth slab (default 10; configurable 4..24 in debug GUI). */
  dustStepsPerSlab?: number;
  /** Presentation Lupton brightness gain multiplier (default 1.0). */
  displayGainMult?: number;
  /** GPU false-colour shader inspection mode (0 = normal photometric). */
  shaderDebugMode?: ShaderDebugMode;
}

export interface PersistentGalaxyState {
  version: 'galaxy-jepa-s0-v2';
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
  return u32BitsAsF32(
    ((clsId & 0xff) | ((component & 0xf) << 8) | ((provenance & 0x3) << 12) | ((flags & 0x3ffff) << 14)) >>> 0,
  );
}
