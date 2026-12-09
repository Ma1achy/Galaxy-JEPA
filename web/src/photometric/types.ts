import type { CameraState } from '../rosse-core/camera';

export const RADIATIVE_SPLAT_3D_FLOATS = 16; // 64 bytes (measured via wgsl_reflect)
export const SPLAT_RESIDUAL_FLOATS = 16; // 64 bytes (measured via wgsl_reflect)
export const PROJECTED_SPLAT_2D_FLOATS = 16; // 64 bytes (measured via wgsl_reflect)
export const TILE_PROJECTED_PRIM_FLOATS = 20; // 80 bytes (5 x vec4<f32>)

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
  FOREGROUND_STAR: 10,
} as const;

export const SplatProvenance = {
  PROCEDURAL_SCAFFOLD: 0,
  LEARNED_RESIDUAL: 1,
  PROCEDURAL_SUB_PSF_LOD: 2,
  LEARNED_SUB_PSF_LOD: 3,
} as const;

export const SplatArchetype = {
  DIFFUSE_STELLAR: 0,
  FRACTAL_DUST: 1,
  HII_NEBULA: 2,
  STAR_CLUSTER: 3,
  POINT_STAR: 4,
  AGN_OUTFLOW: 5,
} as const;

export const SplatFlags = {
  IS_DUST_EMISSION: 1,
  IS_FOREGROUND_STAR: 2,
  IS_DUST_EXTINCTION: 4,
} as const;

export function packSplatFlags(opts: {
  isDustEmission?: boolean;
  isForegroundStar?: boolean;
  isDustExtinction?: boolean;
  hierarchyLevel?: number;
  archetype?: number;
}): number {
  let f = 0;
  if (opts.isDustEmission) f |= SplatFlags.IS_DUST_EMISSION;
  if (opts.isForegroundStar) f |= SplatFlags.IS_FOREGROUND_STAR;
  if (opts.isDustExtinction) f |= SplatFlags.IS_DUST_EXTINCTION;
  f |= ((opts.hierarchyLevel ?? 0) & 0x3) << 4;
  f |= ((opts.archetype ?? 0) & 0x7) << 6;
  return f >>> 0;
}

export type SurveyPresetId =
  | 'hst_true_halpha'
  | 'sdss_opt'
  | 'nir_roman_jwst'
  | 'galex_uv'
  | 'jwst_miri'
  | 'custom_bands'
  | 'custom_lambda';

export type QualityTierId = 'laptop_32k' | 'desktop_96k' | 'ultra_180k';

export type DiffractionSpikeMode = 'jwst_6plus2' | 'hst_4vane' | 'ground_moffat' | 'clean';

/**
 * GPU shader inspection modes:
 * 0 = Photometric Radiative Composite (+ Lensing & Deep Field)
 * 1 = 3D Dust Optical Depth tau_V Heatmap (Inferno)
 * 2 = 3D Foreground Transmittance T_fg RGB Map
 * 3 = Multi-Scale Hierarchy / Octree Cell Level False-Colour
 * 4 = Compositional Archetype & Component ID False-Colour
 * 5 = Tile Primitive Overdraw Heatmap (Turbo)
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
  showCriticalCaustics?: boolean;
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

  // --- Stage S0 v3 Compositional Subsystems & IllustrisTNG Baryonic Physics ---
  qualityTier?: QualityTierId;
  enableDiffuseStellar?: boolean;
  enableFractalDust?: boolean;
  enableHiiNebulae?: boolean;
  enableStarClusters?: boolean;
  enableCameraStars?: boolean;

  /** Boxy/peanut X-shaped pseudobulge strength in [0, 1] (bar buckling). */
  bpPseudobulge?: number;
  /** Outer disc 3D integral-sign S-warp amplitude in [0, 1.5] h_R. */
  warpStrength?: number;
  /** Azimuthal line of nodes of outer disc warp (deg). */
  warpAngleDeg?: number;
  /** m=1 azimuthal lopsidedness amplitude in [0, 0.7]. */
  lopsidedM1?: number;
  /** TNG50 kinetic-AGN inside-out star-formation quenching radius in h_R (0 = unquenched). */
  quenchRadius?: number;
  /** Central AGN point luminosity & bipolar ionization/dust cone strength in [0, 1]. */
  agnStrength?: number;
  /** Half-opening angle of AGN ionization cone (deg). */
  agnConeDeg?: number;
  /** High-z violent disc instability (VDI) giant star-forming clumpiness in [0, 1]. */
  clumpVdi?: number;
  /** Phase-wrapped apocentre tidal shells (Pop+18) strength in [0, 1]. */
  tidalShells?: number;
  /** 3D Rosetta minor-merger stellar stream strength in [0, 1]. */
  streamStrength?: number;
  /** Major/minor interacting companion separation in h_R (0 = isolated single galaxy). */
  mergerSep?: number;
  /** Companion orbital phase angle (deg) & inclination tilt. */
  mergerAngleDeg?: number;
  /** Companion-to-primary mass ratio in [0.1, 1.0]. */
  mergerMassRatio?: number;
  /** Expanding collisional ring (Cartwheel) strength in [0, 1]. */
  collisionalRing?: number;
  /** Orthogonal polar-ring gas/stellar disc (Smirnov+23) strength in [0, 1]. */
  polarRing?: number;
  /** Polar ring tilt relative to host midplane (deg, typically ~86°). */
  polarTiltDeg?: number;
  /** ICM ram-pressure stripping ("Jellyfish", Yun+19) wake strength in [0, 1]. */
  ramPressure?: number;
  /** ICM wind vector angle in galaxy frame (deg). */
  ramAngleDeg?: number;
  /** Intracluster light (ICL) cD envelope + globular cluster swarm strength in [0, 1]. */
  gcSwarm?: number;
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
  /** Legacy compatibility field. */
  dustStepsPerSlab?: number;
  /** Presentation Lupton brightness gain multiplier (default 1.0). */
  displayGainMult?: number;
  /** Optional rest-frame narrowband H-alpha line weight blended into R. */
  halphaNarrowbandWeight?: number;
  /** GPU false-colour shader inspection mode (0 = normal photometric). */
  shaderDebugMode?: ShaderDebugMode;

  // --- Stage S0 v3 Cosmological Deep Field, Milky Way Stars & Keeton (2001) Lensing ---
  enableDeepField?: boolean;
  deepFieldDensity?: number;
  enableMilkyWayStars?: boolean;
  spikeMode?: DiffractionSpikeMode;
  spikeStrength?: number;

  enableLensing?: boolean;
  /** Einstein radius theta_E in galaxy angular units (h_R equivalent on sky, 0..3.5). */
  einsteinRadius?: number;
  /** Lens projected minor-to-major axis ratio q_L in [0.2, 0.999]. */
  lensAxisRatioQ?: number;
  /** Non-singular isothermal core radius s_c in [0.0, 0.8]. */
  lensCoreRadius?: number;
  /** Lens major-axis position angle (deg). */
  lensPaDeg?: number;
  /** External tidal shear magnitude gamma_ext in [0.0, 0.35]. */
  shearGamma?: number;
  /** External tidal shear angle phi_gamma (deg). */
  shearPhiDeg?: number;
  /** Dedicated bright structured background source galaxy behind the lens! */
  enableLensedSource?: boolean;
  sourceOffsetX?: number;
  sourceOffsetY?: number;
  sourceScale?: number;
  sourceRedshiftZ?: number;
}

export interface PersistentGalaxyState {
  version: 'galaxy-jepa-s0-v2' | 'galaxy-jepa-s0-v3';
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
    ((clsId & 0xff) |
      ((component & 0xf) << 8) |
      ((provenance & 0x3) << 12) |
      ((flags & 0x3ffff) << 14)) >>>
      0,
  );
}
