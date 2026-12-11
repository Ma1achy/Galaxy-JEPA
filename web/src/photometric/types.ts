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
  const lvl = opts.hierarchyLevel ?? 0;
  if (opts.isDustEmission) f |= SplatFlags.IS_DUST_EMISSION;
  if (opts.isForegroundStar) f |= SplatFlags.IS_FOREGROUND_STAR;
  if (opts.isDustExtinction) f |= SplatFlags.IS_DUST_EXTINCTION;
  f |= (lvl & 0x3) << 4;
  f |= ((opts.archetype ?? 0) & 0x7) << 6;
  // Bit 9 extends hierarchyLevel to 0..7 while keeping bits 0..8 bit-identical for L0..L3!
  f |= ((lvl >>> 2) & 0x1) << 9;
  return f >>> 0;
}

export type SurveyPresetId =
  | 'hst_true_halpha'
  | 'phangs_jwst'
  | 'sdss_opt'
  | 'jwst_nircam'
  | 'jwst_miri'
  | 'galex_uv'
  | 'euclid_ero'
  | 'roman_wfi'
  | 'nir_roman_jwst'
  | 'custom_bands'
  | 'custom_lambda';

export type QualityTierId = 'laptop_32k' | 'desktop_96k' | 'ultra_180k';

export type DiffractionSpikeMode =
  | 'jwst_6plus2'
  | 'hst_4vane'
  | 'roman_6vane'
  | 'euclid_6vane'
  | 'ground_moffat'
  | 'clean';

export type MergerGalaxyType = 'spiral' | 'lenticular' | 'elliptical';
export type SubjectMode = 'galaxy' | 'star' | 'artefact';
export type ArtefactOverlayMode = 'none' | 'trail' | 'ghost' | 'cosmic';
export type StrongLensMode = 'single' | 'quasar_cross' | 'cluster' | 'double_ring';
export type ViewSurveyModeId =
  | 'mode_a'
  | 'sdss'
  | 'decals'
  | 'hst'
  | 'jwst'
  | 'euclid'
  | 'roman'
  | 'galex';

/**
 * Optional Mode A idealised space-telescope optics:
 * - 'off'   = perfect 0-PSF diffraction-free optics
 * - 'hst'   = tight screen-pixel diffraction-limited core + HST 4-vane Fourier PSF spikes
 * - 'jwst'  = tight screen-pixel diffraction-limited core + JWST 6+2 hexagonal Fourier PSF spikes
 * - 'roman' = tight screen-pixel diffraction-limited core + Roman WFI 6-strut 12-ray Fourier PSF spikes
 */
export type ModeATelescopeOpticsId = 'off' | 'hst' | 'jwst' | 'roman';

export type CameraPresetSelectionId =
  | 'ideal_space'
  | 'hst_acs'
  | 'jwst_nircam'
  | 'jwst_miri'
  | 'roman_wfi'
  | 'euclid_vis'
  | 'galex_uv'
  | 'decals_decam'
  | 'sdss_2p5m'
  | 'amateur_cmos'
  | 'human_eye';

/**
 * GPU shader inspection modes:
 * 0 = Photometric Radiative Composite (+ Lensing & Deep Field)
 * 1 = 3D Dust Optical Depth tau_V Heatmap (Inferno)
 * 2 = 3D Foreground Transmittance T_fg RGB Map
 * 3 = Multi-Scale Hierarchy / Octree Cell Level False-Colour
 * 4 = Compositional Archetype & Component ID False-Colour
 * 5 = Tile Primitive Overdraw Heatmap (Turbo)
 * 6 = Pure 3D Volumetric Dust/Gas In-Scattering & Crepuscular God-Ray Field
 */
export type ShaderDebugMode = 0 | 1 | 2 | 3 | 4 | 5 | 6;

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

  // --- Stage S0 v4 Astrophysical & Full Ma1achy/Rosse Scenario Extensions ---
  /** Spiral & bar chirality (+1 = CCW outward unwinding, -1 = CW outward unwinding). */
  winding?: 1 | -1;
  /** Azimuthal & per-arm structural variation amplitude in [0, 1]. */
  vary?: number;
  /** Prolate 3D spheroid flag for E6/E7 cigar ellipticals (two short axes = bulgeFlat, one long axis). */
  prolate?: boolean;
  /** Generalized-ellipse boxy (< 0) / discy (> 0) isophote parameter a4/a in [-0.06, +0.08]. */
  boxyA4?: number;
  /** Radial isophotal twist amplitude (deg) across 3D MGE elliptical shells. */
  isophoteTwistDeg?: number;
  /** Core-Sérsic break suppression in [0, 0.8] for core-scoured cD ellipticals. */
  coreBreak?: number;
  /** Tonry & Schneider (1988) Surface Brightness Fluctuation (SBF) stellar grain multiplier. */
  sbfStrength?: number;
  /** Collimated relativistic synchrotron radio/optical jet strength in [0, 1] (M87 / Her A). */
  jetStrength?: number;
  /** Jet polar tilt angle relative to minor axis (deg). */
  jetTiltDeg?: number;
  /** Phase-wrapped radial-infall shell age t_shell in [20, 140] (controls rung spacing & count). */
  shellTime?: number;
  /** Major-axis alignment of phase-wrapped shell cones (deg). */
  shellAxisDeg?: number;
  /** Number of independent Küpper tidal stellar streams (0, 1, or 2). */
  streamCount?: number;
  /** Outer asymmetric swept tidal tail strength in [0, 1]. */
  outerTail?: number;
  /** Pure noise-clump irregular galaxy mode in [0, 1]. */
  irregularMode?: number;

  // --- Dynamical Two-Galaxy KDK Merger Physics (ported from Rosse src/sim/merger.ts) ---
  /** Enable full two-galaxy dynamical KDK merger simulation (overrides static companion when > 0). */
  mergerActive?: boolean;
  /** Dynamical merger stage in [-1.5, 6.0] (-1 = first approach, 0.9 = Mice, 2.6 = Long Tails, 4.5 = Coalescing). */
  mStage?: number;
  /** Interactive timeline playback scrub coordinate in [0, 30] (modulates orbital evolution / quasar delay). */
  mTime?: number;
  /** Pericentre separation in h_R [0.5, 3.0]. */
  mPeri?: number;
  /** Spin-orbit angle of primary disc (deg, 0..180: <90 prograde long tails, >90 retrograde). */
  mSpin1?: number;
  /** Spin-orbit angle of companion disc (deg, 0..180). */
  mSpin2?: number;
  /** Mutual inclination tilt between companion orbital/disc plane and primary (deg, 0..90). */
  mTilt?: number;
  /** Orbital eccentricity [0.75, 1.25] (1.0 = parabolic, >1 = hyperbolic polar collision). */
  mEcc?: number;
  /** Chandrasekhar dynamical friction strength [0.0, 1.0]. */
  mFriction?: number;
  /** Primary & secondary morphological progenitor types. */
  mType1?: MergerGalaxyType;
  mType2?: MergerGalaxyType;
  mArms1?: number;
  mArms2?: number;
  mBar1?: number;
  mBar2?: number;
  /** Deterministic line-of-nodes azimuths in the orbital plane (deg) for reproducible Toomre encounter geometry. */
  mNode1Deg?: number;
  mNode2Deg?: number;

  // --- Nearby Dwarf Companions, Placed 3D Stars & Subject/Artefact Scenarios ---
  /** Nearby 3D dwarf satellite companion density in [0, 1] (spawns 1..3 dwarf satellites at 4..9 h_R). */
  companions?: number;
  /** Placed bright 3D Milky Way star overlay brightness in [0, 1] (Rosse 'Layered: *' presets). */
  ovStar?: number;
  /** Polar radial offset of placed 3D foreground star in h_R. */
  ovStarDist?: number;
  /** Polar azimuth angle of placed 3D foreground star (deg). */
  ovStarAngleDeg?: number;
  /** Primary scene subject ('galaxy' default, 'star' lone star, 'artefact' calibration exposure). */
  subjectMode?: SubjectMode;
  /** Lone star subject brightness in [0, 1]. */
  starSubjectBright?: number;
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
  /** 0 = canonical linear fg splat output; 1 = HDR display tonemap; 2 = linear full-scene Mode A readback. */
  presentMode: 0 | 1 | 2;
  /** Non-destructive post-process render mode ('mode_a' native clean default, or 'sdss'|'decals'|'hst'|'jwst'|'euclid'|'roman'|'galex' Mode B forward-model preview). */
  viewSurveyMode?: ViewSurveyModeId;
  /** Optional Mode A idealised space-telescope screen-pixel PSF + spider spikes ('off' = perfect 0-PSF optics). */
  telescopeOptics?: ModeATelescopeOpticsId;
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
  /** Multi-configuration strong lensing topology (single galaxy, Einstein cross quasar, cluster, double ring). */
  lensMode?: StrongLensMode;
  /** Whether background source is locked to lens sky vector (true) or world sphere (false, slides across caustics on orbit!). */
  lensLock?: boolean;
  /** Foreground Milky Way Integrated Flux Nebula (IFN) galactic dust cirrus intensity in [0, 1.5] (default 0.15). */
  cirrusStrength?: number;
  /** Physical telescope/detector exposure artefact overlay ('none' | 'trail' | 'ghost' | 'cosmic'). */
  artefactMode?: ArtefactOverlayMode;
  /** Optical pupil glare rings around bright saturated stars in [0, 1]. */
  starRings?: number;
  /** Vertical CCD saturation bleed column intensity on extreme bright stars in [0, 1]. */
  ccdBleed?: number;
  /** Lupton (2004) asinh softening parameter Q override (defaults to active survey preset Q). */
  luptonQ?: number;

  // --- Stage S0 v5 3D Volumetric Dust/Gas In-Scattering & Crepuscular God-Rays ---
  /** Tier-A 3D dust/PDR forward Mie + reflection-nebula in-scattering strength in [0, 2.5] (default 1.0). */
  volumetricScattering?: number;
  /** Tier-B half-res 3D volumetric crepuscular god-rays / ionization shadow shafts in [0, 2.5] (default 0.85). */
  godRayStrength?: number;
  /** Reference V-band Draine (2003) single-scattering dust albedo omega_V in [0, 0.92] (default 0.65). */
  dustAlbedo?: number;
  /** Reference optical Henyey-Greenstein forward-scattering asymmetry g in [-0.5, 0.90] (default 0.65). */
  hgAnisotropyG?: number;
  /** Wrenninge 3-octave multiple-scattering internal cloud glow multiplier in [0.2, 1.6] (default 1.0). */
  multiScatterBoost?: number;

  // --- Physically Based Camera, Fourier-Optics Pupil PSF, HDR & Auto-Exposure ---
  /** Unified instrument camera preset ('ideal_space' Mode A default, or HST/JWST/Roman/Euclid/DECam/SDSS/Amateur/Human Eye). */
  cameraPreset?: CameraPresetSelectionId;
  /** Primary mirror / pupil diameter D in metres (overrides preset default when set). */
  apertureDiameterM?: number;
  /** Effective focal length f in metres (overrides preset default when set). */
  focalLengthM?: number;
  /** Single-frame exposure time t_exp in seconds (overrides preset default when set). */
  exposureTimeSec?: number;
  /** Number of stacked exposures N_exp (overrides preset default when set). */
  stackCount?: number;
  /** Full-well capacity in electrons per pixel per exposure (overrides preset default when set). */
  fullWellElectrons?: number;
  /** RMS readout noise in electrons per exposure (overrides preset default when set). */
  readNoiseElectrons?: number;
  /** Sky background surface brightness in AB mag / arcsec^2 (overrides preset default when set). */
  skyMagArcsec2?: number;
  /** Optional physical detector shot + sky + read noise toggle in Mode A (off by default). */
  enableDetectorNoise?: boolean;
  /** Optional full-well saturation & CCD vertical bleed toggle in Mode A (off by default). */
  enableSaturationBleed?: boolean;
  /** HDR display tonemap operator ('lupton_asinh' astronomical default | 'filmic_aces' cinematic). */
  tonemapMode?: 'lupton_asinh' | 'filmic_aces';
  /** Enable GPU log2-luminance histogram auto-exposure with temporal eye-adaptation. */
  autoExposure?: boolean;
  /** Auto-exposure scene metering mode ('whole_frame' | 'centre_weighted' | 'spot_galaxy'). */
  meteringMode?: 'whole_frame' | 'centre_weighted' | 'spot_galaxy';
  /** Temporal eye-adaptation speed tau_adapt in seconds (default 0.85 s). */
  adaptationTimeSec?: number;
  /** Request float16 extended-range HDR WebGPU swapchain where supported by browser/display. */
  preferHdrDisplay?: boolean;
  /** Optional camera-velocity flight motion blur strength in [0, 1] (off = 0 by default). */
  motionBlurStrength?: number;
}

export interface PersistentGalaxyState {
  version:
    | 'galaxy-jepa-s0-v2'
    | 'galaxy-jepa-s0-v3'
    | 'galaxy-jepa-s0-v4'
    | 'galaxy-jepa-s0-v5';
  params: ProceduralGalaxyParams;
  camera: CameraState;
  obs: ObsState;
}

const _CONV_BUF = new ArrayBuffer(4);
const _CONV_F32 = new Float32Array(_CONV_BUF);
const _CONV_U32 = new Uint32Array(_CONV_BUF);

/** Float32 to IEEE-754 binary16 with round-to-nearest, ties-to-even. */
export function f32ToF16Bits(val: number): number {
  _CONV_F32[0] = val;
  const x = _CONV_U32[0] ?? 0;
  const sign = (x >>> 16) & 0x8000;
  const exp32 = (x >>> 23) & 0xff;
  const exp = exp32 - 127 + 15;
  const mant = x & 0x7fffff;
  if (exp32 === 255) return sign | (mant ? 0x7e00 : 0x7c00);
  if (exp >= 31) return sign | 0x7c00;
  if (exp < -10) return sign;
  if (exp <= 0) {
    const sig = mant | 0x800000;
    const shift = 14 - exp;
    const bias = (1 << (shift - 1)) - 1;
    return sign | ((sig + bias + ((sig >>> shift) & 1)) >>> shift);
  }
  const roundedMant = (mant + 0x0fff + ((mant >>> 13) & 1)) >>> 13;
  // When rounding yields 0x400, the carry increments the exponent.
  return sign | ((exp << 10) + roundedMant);
}

/** Raw uint32 matching the lane order of WGSL pack2x16float. */
export function packHalf2x16AsU32(a: number, b: number): number {
  return (f32ToF16Bits(a) | (f32ToF16Bits(b) << 16)) >>> 0;
}

/** Float32 carrier for canonical binary16 pairs. Use the integer form for packed storage. */
export function packHalf2x16AsF32(a: number, b: number): number {
  return u32BitsAsF32(packHalf2x16AsU32(a, b));
}

export function u32BitsAsF32(v: number): number {
  _CONV_U32[0] = v >>> 0;
  return _CONV_F32[0] ?? 0;
}

export function packPopulationBits(
  clsId: number,
  component: number,
  provenance = 0,
  flags = 0,
): number {
  return ((clsId & 0xff) |
    ((component & 0xf) << 8) |
    ((provenance & 0x3) << 12) |
    ((flags & 0x3ffff) << 14)) >>> 0;
}
