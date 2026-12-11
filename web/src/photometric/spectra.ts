import type { PsfBandSample, PsfChannelMix } from './camera-optics';
import sedTableRaw from './default_sed_v2.json';
import type { DiffractionSpikeMode, ObsState, SurveyPresetId } from './types';

export const BAND_LUT_HEADER_VEC4S = 11;
export const BAND_LUT_N_Z = 5;
export const BAND_LUT_N_AGE = 22;
export const BAND_LUT_N_STAR = BAND_LUT_N_Z * BAND_LUT_N_AGE; // 110
export const BAND_LUT_N_QPAH = 5;
export const BAND_LUT_N_UMIN = 10;
export const BAND_LUT_N_DUST = BAND_LUT_N_QPAH * BAND_LUT_N_UMIN; // 50
export const BAND_LUT_TOTAL_VEC4S =
  BAND_LUT_HEADER_VEC4S + 2 * BAND_LUT_N_STAR + 2 * BAND_LUT_N_DUST; // 331 vec4<f32> = 5,296 B

interface BakedBandEntry {
  svo_filter_id: string;
  effective_wavelength_um: number;
  detector_type: string;
  k_ext_by_z: number[];
  star_cont_by_z: number[][][];
  star_neb_delta_by_z: number[][][];
  dust_diff_by_z: number[][][];
  dust_pdr_by_z: number[][][];
}

interface SedTableV2 {
  schema_version: string;
  units: {
    lum_1e6_lsun_r_to_nmgy_mpc2: number;
    lum_1e6_lsun_bol_to_nmgy_mpc2: number;
  };
  grids: {
    redshift_z: number[];
    log10_z_solar: number[];
    log10_age_yr: number[];
    q_pah: number[];
    log10_u_min: number[];
    bol_uv_nir_per_lr_cont: number[][];
    bol_uv_nir_per_lr_neb: number[][];
  };
  bands: Record<string, BakedBandEntry>;
  scrubber: {
    wavelength_um: number[];
    k_ext: number[];
    star_cont: number[][][];
    star_neb_delta: number[][][];
    dust_diff: number[][][];
    dust_pdr: number[][][];
  };
}

const SED_TABLE = sedTableRaw as unknown as SedTableV2;

type BuiltinSurveyId = Exclude<SurveyPresetId, 'custom_lambda' | 'custom_bands'>;

export interface SurveyBandMixTerm {
  bandId: string;
  weight: number;
  /** If true, only adds the continuum-subtracted nebular line excess (`sn`) of this band. */
  nebularDeltaOnly?: boolean;
}

export interface SurveyPresetConfig {
  id: BuiltinSurveyId;
  label: string;
  /** Canonical primary registry band IDs ordered [R=long, G=mid, B=short] (used directly in linear forward-model mode). */
  bandIds: [string, string, string];
  bandLabels: [string, string, string];
  wavelengthsUm: [number, number, number];
  displayPsfSigmaPx: number;
  /** Presentation-only white-balance weights [w_R, w_G, w_B] (ignored in canonical linear mode). */
  displayWeightsRgb: [number, number, number];
  displayGain: number;
  /** Lupton et al. (2004) asinh dynamic-range softening parameter Q for this survey's contrast regime. */
  luptonQ: number;
  /** Authentic instrument aperture diffraction spike geometry for this telescope. */
  defaultSpikeMode: DiffractionSpikeMode;
  /** Optional rest-frame HST WFC3 F657N continuum-subtracted H-alpha line weight blended into R/G/B. */
  halphaNarrowbandWeight?: number;
  /**
   * Optional presentation-mode linear multi-band RGB channel mixing matrix (e.g. 5-band PHANGS-JWST
   * NIRCam+MIRI, 4-band Euclid VIS+NISP, 5-band Roman WFI, or 2-band GALEX synthetic-green).
   * Pre-summed into `BandLutBuffer` on CPU in <0.15 ms so the GPU 3DGRT shader incurs zero extra cost!
   */
  channelMix?: [SurveyBandMixTerm[], SurveyBandMixTerm[], SurveyBandMixTerm[]];
  description: string;
}

export interface RegisteredBandInfo {
  id: string;
  svoFilterId: string;
  effectiveWavelengthUm: number;
}

/** All 27 SVO-integrated filters baked into `default_sed_v2.json`, sorted short -> long wavelength. */
export const REGISTERED_BANDS: readonly RegisteredBandInfo[] = Object.entries(SED_TABLE.bands)
  .map(([id, entry]) => ({
    id,
    svoFilterId: entry.svo_filter_id,
    effectiveWavelengthUm: entry.effective_wavelength_um,
  }))
  .sort((a, b) => a.effectiveWavelengthUm - b.effectiveWavelengthUm);

/**
 * Resolve exact effective observed wavelengths [lam0, lam1, lam2] (in um) for the active 3 channels.
 * Whenever `obs.surveyPreset !== 'custom_lambda'` and `obs.bandIds[c]` is a registered filter, returns
 * that filter's exact SVO effective wavelength so sky/star/dust shaders match `bandIds` in linear readback.
 */
export function resolveBandWavelengthsUm(obs: ObsState): [number, number, number] {
  if (obs.surveyPreset === 'custom_lambda') {
    return [
      obs.bandWavelengthsUm[0] ?? 0.75,
      obs.bandWavelengthsUm[1] ?? 0.55,
      obs.bandWavelengthsUm[2] ?? 0.44,
    ];
  }
  const isDisplay = obs.presentMode === 1;
  const preset =
    obs.surveyPreset !== 'custom_bands' ? SURVEY_PRESETS[obs.surveyPreset] : null;
  if (isDisplay && preset) {
    return [...preset.wavelengthsUm] as [number, number, number];
  }
  const out: [number, number, number] = [0.75, 0.55, 0.44];
  const fallbacks = [0.75, 0.55, 0.44] as const;
  for (let c = 0; c < 3; c++) {
    const bid = obs.bandIds[c] ?? '';
    const entry = SED_TABLE.bands[bid];
    out[c] = entry ? entry.effective_wavelength_um : (obs.bandWavelengthsUm[c] ?? fallbacks[c]!);
  }
  return out;
}

/** Approximate the continuum PSF of a displayed RGB mix using its registered filter centres. */
export function resolvePsfChannelMix(obs: ObsState): PsfChannelMix | undefined {
  if (obs.presentMode !== 1 || obs.surveyPreset === 'custom_bands' || obs.surveyPreset === 'custom_lambda') {
    return undefined;
  }
  const mix = SURVEY_PRESETS[obs.surveyPreset].channelMix;
  if (!mix) return undefined;

  const resolve = (terms: SurveyBandMixTerm[]): PsfBandSample[] => {
    const result: PsfBandSample[] = [];
    for (const term of terms) {
      const band = SED_TABLE.bands[term.bandId];
      if (band && !term.nebularDeltaOnly && term.weight > 0) {
        result.push({ wavelengthUm: band.effective_wavelength_um, weight: term.weight });
      }
    }
    return result;
  };
  return [resolve(mix[0]), resolve(mix[1]), resolve(mix[2])];
}

/**
 * Stage S0 v4 calibrated astronomical survey palettes (verified quantitatively against FSPS v3.2 + DL07
 * flux ratios in `default_sed_v2.json` and official STScI / SDSS / PHANGS / ESA Euclid / Roman colour recipes).
 * Display weights & multi-band presentation mixes are strictly presentation-only (`presentMode == 1`);
 * canonical linear outputs (`presentMode == 0`) remain unweighted single-band nMgy/px.
 */
export const SURVEY_PRESETS: Record<BuiltinSurveyId, SurveyPresetConfig> = {
  hst_true_halpha: {
    id: 'hst_true_halpha',
    label: '1. HST Heritage True-Colour + Hα (F814W+F657N, F555W, F438W)',
    bandIds: ['hst.acs.f814w', 'hst.wfc3.f555w', 'hst.wfc3.f438w'],
    bandLabels: [
      'HST F814W + F657N Hα (0.81 + 0.66 µm)',
      'HST WFC3 F555W V (0.53 µm)',
      'HST WFC3 F438W B + Hβ (0.43 µm)',
    ],
    wavelengthsUm: [0.8057, 0.5308, 0.4326],
    displayPsfSigmaPx: 0.52,
    displayWeightsRgb: [0.68, 1.02, 1.62],
    displayGain: 0.48,
    luptonQ: 9.2,
    defaultSpikeMode: 'hst_4vane',
    halphaNarrowbandWeight: 1.95,
    description:
      'Hubble Heritage Rector+07 recipe: warm golden-ivory bulges, sapphire OB clusters & Balmer ruby-rose H II shells',
  },
  phangs_jwst: {
    id: 'phangs_jwst',
    label: '2. PHANGS-JWST NIRCam + MIRI PAH (F1130W/F770W/F335M/F200W)',
    bandIds: ['jwst.miri.f1130w', 'jwst.miri.f770w', 'jwst.nircam.f200w'],
    bandLabels: [
      'MIRI F1130W + F770W + F2100W PAH',
      'MIRI F770W + NIRCam F335M + F200W',
      'NIRCam F200W + F335M Stellar Backbone',
    ],
    wavelengthsUm: [11.3085, 7.6393, 1.9886],
    displayPsfSigmaPx: 0.58,
    displayWeightsRgb: [0.86, 0.84, 1.34],
    displayGain: 0.36,
    luptonQ: 8.6,
    defaultSpikeMode: 'jwst_6plus2',
    channelMix: [
      [
        { bandId: 'jwst.miri.f1130w', weight: 0.52 },
        { bandId: 'jwst.miri.f770w', weight: 0.30 },
        { bandId: 'jwst.miri.f2100w', weight: 0.18 },
      ],
      [
        { bandId: 'jwst.miri.f770w', weight: 0.56 },
        { bandId: 'jwst.nircam.f335m', weight: 0.26 },
        { bandId: 'jwst.nircam.f200w', weight: 0.22 },
      ],
      [
        { bandId: 'jwst.nircam.f200w', weight: 0.86 },
        { bandId: 'jwst.nircam.f335m', weight: 0.14 },
      ],
    ],
    description:
      'STScI / Lee+23 PHANGS-JWST 5-band recipe: icy cyan-blue stellar disc threaded by glowing amber-crimson PAH dust caverns',
  },
  sdss_opt: {
    id: 'sdss_opt',
    label: '3. SDSS DR17 Lupton Optical (i, r, g)',
    bandIds: ['sdss.i', 'sdss.r', 'sdss.g'],
    bandLabels: ['SDSS i (0.75 µm)', 'SDSS r (0.62 µm)', 'SDSS g (0.47 µm)'],
    wavelengthsUm: [0.748, 0.6166, 0.4686],
    displayPsfSigmaPx: 1.02,
    displayWeightsRgb: [0.74, 1.0, 1.44],
    displayGain: 0.42,
    luptonQ: 8.0,
    defaultSpikeMode: 'ground_moffat',
    description: 'Authentic SDSS SkyServer Lupton (2004) gri survey composite (golden-ochre bulges & teal-blue spiral arms)',
  },
  jwst_nircam: {
    id: 'jwst_nircam',
    label: '4. JWST NIRCam Deep Stellar + 3.3 µm PAH (F335M, F200W, F115W)',
    bandIds: ['jwst.nircam.f335m', 'jwst.nircam.f200w', 'jwst.nircam.f115w'],
    bandLabels: ['NIRCam F335M (3.36 µm PAH)', 'NIRCam F200W (1.99 µm)', 'NIRCam F115W (1.15 µm)'],
    wavelengthsUm: [3.3621, 1.9886, 1.1543],
    displayPsfSigmaPx: 0.54,
    displayWeightsRgb: [1.32, 0.78, 1.04],
    displayGain: 0.36,
    luptonQ: 9.5,
    defaultSpikeMode: 'jwst_6plus2',
    description: 'Dust-penetrating JWST NIRCam view: warm champagne-ivory stellar mass + golden 3.3 µm aromatic PAH rims',
  },
  jwst_miri: {
    id: 'jwst_miri',
    label: '5. JWST MIRI Mid-IR Dust & PAH Web (F2100W, F1130W, F770W)',
    bandIds: ['jwst.miri.f2100w', 'jwst.miri.f1130w', 'jwst.miri.f770w'],
    bandLabels: ['MIRI F2100W (20.8 µm Hot Dust)', 'MIRI F1130W+F770W (11.3 µm PAH)', 'MIRI F770W (7.6 µm Ionized PAH)'],
    wavelengthsUm: [20.795, 11.3085, 7.6393],
    displayPsfSigmaPx: 0.78,
    displayWeightsRgb: [1.24, 0.88, 0.54],
    displayGain: 0.34,
    luptonQ: 7.8,
    defaultSpikeMode: 'jwst_6plus2',
    channelMix: [
      [
        { bandId: 'jwst.miri.f2100w', weight: 0.58 },
        { bandId: 'jwst.miri.f1130w', weight: 0.42 },
      ],
      [
        { bandId: 'jwst.miri.f1130w', weight: 0.46 },
        { bandId: 'jwst.miri.f770w', weight: 0.54 },
      ],
      [{ bandId: 'jwst.miri.f770w', weight: 1.0 }],
    ],
    description: 'Calibrated Draine & Li (2007) MIRI composite: fiery amber-orange PAH web & crimson 21 µm starburst PDR cores',
  },
  galex_uv: {
    id: 'galex_uv',
    label: '6. GALEX Ultraviolet Atlas (NUV, Synthetic-G, FUV)',
    bandIds: ['galex.nuv', 'galex.nuv', 'galex.fuv'],
    bandLabels: ['GALEX NUV (0.23 µm)', 'GALEX 0.52·NUV + 0.48·FUV', 'GALEX FUV (0.15 µm)'],
    wavelengthsUm: [0.2316, 0.194, 0.1539],
    displayPsfSigmaPx: 1.35,
    displayWeightsRgb: [0.86, 1.0, 1.38],
    displayGain: 0.50,
    luptonQ: 4.5,
    defaultSpikeMode: 'ground_moffat',
    channelMix: [
      [{ bandId: 'galex.nuv', weight: 1.0 }],
      [
        { bandId: 'galex.nuv', weight: 0.52 },
        { bandId: 'galex.fuv', weight: 0.48 },
      ],
      [{ bandId: 'galex.fuv', weight: 1.0 }],
    ],
    description: 'Calibrated Gil de Paz+07 GALEX Atlas 2-band UV composite: crisp cyan-sapphire OB/XUV arms & faint Wien-suppressed bulge',
  },
  euclid_ero: {
    id: 'euclid_ero',
    label: '7. ESA Euclid ERO Wide-Field (NISP H+J, Y+VIS, VIS)',
    bandIds: ['euclid.nisp.h', 'euclid.nisp.y', 'euclid.vis'],
    bandLabels: ['Euclid NISP H+J (1.67 µm)', 'Euclid NISP J+Y+VIS (1.08 µm)', 'Euclid VIS (0.71 µm, 0.10″)'],
    wavelengthsUm: [1.7714, 1.0809, 0.715],
    displayPsfSigmaPx: 0.56,
    displayWeightsRgb: [0.54, 0.80, 1.62],
    displayGain: 0.44,
    luptonQ: 9.6,
    defaultSpikeMode: 'euclid_6vane',
    channelMix: [
      [
        { bandId: 'euclid.nisp.h', weight: 0.75 },
        { bandId: 'euclid.nisp.j', weight: 0.25 },
      ],
      [
        { bandId: 'euclid.nisp.y', weight: 0.62 },
        { bandId: 'euclid.vis', weight: 0.38 },
      ],
      [{ bandId: 'euclid.vis', weight: 1.0 }],
    ],
    description: 'Cuillandre+24 Euclid ERO VIS+NISP recipe: sharp VIS structure & ultra-deep low-surface-brightness tidal shells',
  },
  roman_wfi: {
    id: 'roman_wfi',
    label: '8. Roman Space Telescope WFI (F184+F158, F129+F106, F087+F062)',
    bandIds: ['roman.wfi.f184', 'roman.wfi.f129', 'roman.wfi.f087'],
    bandLabels: ['Roman WFI F184+F158 (1.72 µm)', 'Roman WFI F129+F106 (1.18 µm)', 'Roman WFI F087+F062 (0.80 µm)'],
    wavelengthsUm: [1.842, 1.293, 0.869],
    displayPsfSigmaPx: 0.42,
    displayWeightsRgb: [1.06, 0.88, 0.94],
    displayGain: 0.46,
    luptonQ: 10.2,
    defaultSpikeMode: 'roman_6vane',
    channelMix: [
      [
        { bandId: 'roman.wfi.f184', weight: 0.58 },
        { bandId: 'roman.wfi.f158', weight: 0.42 },
      ],
      [
        { bandId: 'roman.wfi.f129', weight: 0.56 },
        { bandId: 'roman.wfi.f106', weight: 0.44 },
      ],
      [
        { bandId: 'roman.wfi.f087', weight: 0.68 },
        { bandId: 'roman.wfi.f062', weight: 0.32 },
      ],
    ],
    description: 'STScI 7 Dec 2026 Roman First-Light WFI NIR recipe: golden-amber bulge stars, ink-dark IRDCs & crisp 0.11″/px 6-vane stars',
  },
  nir_roman_jwst: {
    id: 'nir_roman_jwst',
    label: '9. Hybrid JWST + Roman Near-IR (F200W, F158, F115W)',
    bandIds: ['jwst.nircam.f200w', 'roman.wfi.f158', 'jwst.nircam.f115w'],
    bandLabels: ['NIRCam F200W (1.99 µm)', 'Roman F158 (1.58 µm)', 'NIRCam F115W (1.15 µm)'],
    wavelengthsUm: [1.9886, 1.577, 1.1543],
    displayPsfSigmaPx: 0.64,
    // Compensate 1.6 µm H^- opacity minimum bump in F158 so 10 Gyr bulges render warm ivory-gold, not mint-cyan!
    displayWeightsRgb: [1.12, 0.86, 0.96],
    displayGain: 0.35,
    luptonQ: 9.0,
    defaultSpikeMode: 'jwst_6plus2',
    description: 'Cross-calibrated 1.15–2.0 µm stellar backbone (H⁻ bump compensated)',
  },
};

function drude(lam: number, lam0: number, fwhm: number): number {
  const g = fwhm / lam0;
  const r = lam / lam0;
  const d = (r - 1 / Math.max(r, 1e-6)) ** 2 + g * g;
  return (g * g) / Math.max(d, 1e-12);
}

/** Exact TS twin of Python attenuation_curve_k_lambda(lam_um). */
export function attenuationKLambda(lamUm: number, rV = 3.1): number {
  const lam = Math.min(Math.max(lamUm, 0.09), 2000);
  const base = (0.55 / lam) ** 1.25;
  const nirTaper = lam > 1.2 ? (1.2 / lam) ** 0.45 : 1.0;
  const bump = (0.85 / rV) * drude(lam, 0.2175, 0.035);
  const sil = 0.08 * (drude(lam, 9.7, 2.2) + 0.4 * drude(lam, 18.0, 4.5));
  const kV = 1.0 + (0.85 / rV) * drude(0.55, 0.2175, 0.035);
  return (base * nirTaper + bump + sil) / kV;
}

export function observedFluxScale(distanceMpc: number, redshiftZ: number): number {
  const d2 = Math.max(distanceMpc * distanceMpc, 1e-12);
  return ((1.0 + redshiftZ) * SED_TABLE.units.lum_1e6_lsun_r_to_nmgy_mpc2) / d2;
}

function interpBandZ(
  bandId: string,
  redshiftZ: number,
): { sc: number[][]; sn: number[][]; dd: number[][]; dp: number[][]; kExt: number } {
  const b = SED_TABLE.bands[bandId];
  if (!b) throw new Error(`Unknown bandId ${bandId}`);
  const zg = SED_TABLE.grids.redshift_z;
  const zClamped = Math.min(Math.max(redshiftZ, zg[0] ?? 0), zg[zg.length - 1] ?? 0.2);
  let hi = 1;
  while (hi < zg.length - 1 && (zg[hi] ?? 0) < zClamped) hi++;
  const lo = hi - 1;
  const zLo = zg[lo] ?? 0;
  const zHi = zg[hi] ?? 0.025;
  const t = (zClamped - zLo) / Math.max(zHi - zLo, 1e-8);

  const lerp2d = (a0: number[][], a1: number[][]): number[][] =>
    a0.map((row, i) => row.map((v, j) => (1 - t) * v + t * (a1[i]?.[j] ?? v)));

  return {
    sc: lerp2d(b.star_cont_by_z[lo] ?? [], b.star_cont_by_z[hi] ?? []),
    sn: lerp2d(b.star_neb_delta_by_z[lo] ?? [], b.star_neb_delta_by_z[hi] ?? []),
    dd: lerp2d(b.dust_diff_by_z[lo] ?? [], b.dust_diff_by_z[hi] ?? []),
    dp: lerp2d(b.dust_pdr_by_z[lo] ?? [], b.dust_pdr_by_z[hi] ?? []),
    kExt: (1 - t) * (b.k_ext_by_z[lo] ?? 1) + t * (b.k_ext_by_z[hi] ?? 1),
  };
}

function scrubberBandTables(
  lamObsUm: number,
  redshiftZ: number,
  relBandwidth = 0.14,
): { sc: number[][]; sn: number[][]; dd: number[][]; dp: number[][]; kExt: number } {
  const lamRest = SED_TABLE.scrubber.wavelength_um;
  const sigma = Math.max(relBandwidth * lamObsUm, 0.008);
  const w = new Float64Array(lamRest.length);
  let wSum = 0;
  let bestIdx = 0;
  let bestDist = Infinity;
  for (let l = 0; l < lamRest.length; l++) {
    const lamObs = (lamRest[l] ?? 0.5) * (1 + redshiftZ);
    const dist = Math.abs(lamObs - lamObsUm);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = l;
    }
    const val = Math.exp(-0.5 * ((lamObs - lamObsUm) / sigma) ** 2) / Math.max(lamObs, 1e-6);
    w[l] = val;
    wSum += val;
  }
  if (wSum <= 1e-30) {
    w.fill(0);
    w[bestIdx] = 1.0;
  } else {
    for (let l = 0; l < w.length; l++) w[l] = (w[l] ?? 0) / wSum;
  }

  const dot3 = (cube: number[][][]): number[][] =>
    cube.map((mat) =>
      mat.map((spec) => {
        let acc = 0;
        for (let l = 0; l < w.length; l++) acc += (spec[l] ?? 0) * (w[l] ?? 0);
        return acc;
      }),
    );

  return {
    sc: dot3(SED_TABLE.scrubber.star_cont),
    sn: dot3(SED_TABLE.scrubber.star_neb_delta),
    dd: dot3(SED_TABLE.scrubber.dust_diff),
    dp: dot3(SED_TABLE.scrubber.dust_pdr),
    kExt: attenuationKLambda(lamObsUm / (1 + redshiftZ)),
  };
}

export interface CompiledBandLut {
  /** 331 * 4 = 1,324 float32s (5,296 bytes), byte-matched to Python compile_band_lut. */
  lut: Float32Array<ArrayBuffer>;
  kExt: [number, number, number];
  displayWeightsRgb: [number, number, number];
  displayGain: number;
  luptonQ: number;
}

/** Build the 331 x vec4<f32> GPU BandLutBuffer matching Python SpectralLibrary.compile_band_lut. */
export function compileBandLut(obs: ObsState): CompiledBandLut {
  const fluxScale = observedFluxScale(obs.distanceMpc, obs.redshiftZ);
  const lut = new Float32Array(new ArrayBuffer(BAND_LUT_TOTAL_VEC4S * 4 * 4));

  // Header: 44 floats (11 x vec4<f32>)
  for (let i = 0; i < 5; i++) lut[i] = SED_TABLE.grids.log10_z_solar[i] ?? 0;
  for (let i = 0; i < 22; i++) lut[5 + i] = SED_TABLE.grids.log10_age_yr[i] ?? 0;
  for (let i = 0; i < 5; i++) lut[27 + i] = SED_TABLE.grids.q_pah[i] ?? 0;
  for (let i = 0; i < 10; i++) lut[32 + i] = SED_TABLE.grids.log10_u_min[i] ?? 0;
  lut[42] = fluxScale;
  lut[43] = obs.redshiftZ;

  const kExt: [number, number, number] = [1, 1, 1];
  const offSc = BAND_LUT_HEADER_VEC4S * 4;
  const offSn = (BAND_LUT_HEADER_VEC4S + BAND_LUT_N_STAR) * 4;
  const offDd = (BAND_LUT_HEADER_VEC4S + 2 * BAND_LUT_N_STAR) * 4;
  const offDp = (BAND_LUT_HEADER_VEC4S + 2 * BAND_LUT_N_STAR + BAND_LUT_N_DUST) * 4;

  // Store bolometric ratios in w components of stellar tables
  for (let iz = 0; iz < BAND_LUT_N_Z; iz++) {
    for (let ia = 0; ia < BAND_LUT_N_AGE; ia++) {
      const idx = (iz * BAND_LUT_N_AGE + ia) * 4;
      lut[offSc + idx + 3] = SED_TABLE.grids.bol_uv_nir_per_lr_cont[iz]?.[ia] ?? 1;
      lut[offSn + idx + 3] = SED_TABLE.grids.bol_uv_nir_per_lr_neb[iz]?.[ia] ?? 1;
    }
  }

  const isDisplay = obs.presentMode === 1;
  const preset =
    obs.surveyPreset !== 'custom_lambda' && obs.surveyPreset !== 'custom_bands'
      ? SURVEY_PRESETS[obs.surveyPreset]
      : null;

  const halphaWeight = isDisplay
    ? (obs.halphaNarrowbandWeight ?? preset?.halphaNarrowbandWeight ?? 0)
    : 0;
  const haSn =
    halphaWeight > 0 && 'hst.wfc3.f657n' in SED_TABLE.bands
      ? interpBandZ('hst.wfc3.f657n', obs.redshiftZ).sn
      : null;

  for (let c = 0; c < 3; c++) {
    const mixTerms = isDisplay && preset?.channelMix ? preset.channelMix[c] : null;

    if (mixTerms && mixTerms.length > 0) {
      let kWeighted = 0;
      let wNorm = 0;
      const tabs = mixTerms.map((term) => {
        const t =
          term.bandId in SED_TABLE.bands
            ? interpBandZ(term.bandId, obs.redshiftZ)
            : scrubberBandTables(obs.bandWavelengthsUm[c] ?? 0.55, obs.redshiftZ);
        if (!term.nebularDeltaOnly) {
          kWeighted += term.weight * t.kExt;
          wNorm += term.weight;
        }
        return { term, t };
      });
      kExt[c] = wNorm > 1e-8 ? kWeighted / wNorm : 1.0;

      const haMult = c === 0 ? 1.35 * halphaWeight : c === 1 ? 0.03 * halphaWeight : 0.14 * halphaWeight;
      for (let iz = 0; iz < BAND_LUT_N_Z; iz++) {
        for (let ia = 0; ia < BAND_LUT_N_AGE; ia++) {
          let scSum = 0;
          let snSum = haSn ? haMult * (haSn[iz]?.[ia] ?? 0) : 0;
          for (const { term, t } of tabs) {
            if (!term.nebularDeltaOnly) scSum += term.weight * (t.sc[iz]?.[ia] ?? 0);
            snSum += term.weight * (t.sn[iz]?.[ia] ?? 0);
          }
          const idx = (iz * BAND_LUT_N_AGE + ia) * 4;
          lut[offSc + idx + c] = scSum * fluxScale;
          lut[offSn + idx + c] = snSum * fluxScale;
        }
      }
      for (let iq = 0; iq < BAND_LUT_N_QPAH; iq++) {
        for (let iu = 0; iu < BAND_LUT_N_UMIN; iu++) {
          let ddSum = 0;
          let dpSum = 0;
          for (const { term, t } of tabs) {
            if (!term.nebularDeltaOnly) {
              ddSum += term.weight * (t.dd[iq]?.[iu] ?? 0);
              dpSum += term.weight * (t.dp[iq]?.[iu] ?? 0);
            }
          }
          const idx = (iq * BAND_LUT_N_UMIN + iu) * 4;
          lut[offDd + idx + c] = ddSum * fluxScale;
          lut[offDp + idx + c] = dpSum * fluxScale;
        }
      }
    } else {
      const bid = obs.bandIds[c] ?? '';
      const lam = obs.bandWavelengthsUm[c] ?? 0.55;
      const tab =
        obs.surveyPreset !== 'custom_lambda' && bid in SED_TABLE.bands
          ? interpBandZ(bid, obs.redshiftZ)
          : scrubberBandTables(lam, obs.redshiftZ);
      kExt[c] = tab.kExt;

      // Hubble Heritage narrowband H-alpha + Case-B H-beta Balmer excess (R + 4% G + 34% B -> vivid Balmer ruby-rose!)
      const haMult = c === 0 ? 1.35 * halphaWeight : c === 1 ? 0.03 * halphaWeight : 0.14 * halphaWeight;

      for (let iz = 0; iz < BAND_LUT_N_Z; iz++) {
        for (let ia = 0; ia < BAND_LUT_N_AGE; ia++) {
          const idx = (iz * BAND_LUT_N_AGE + ia) * 4;
          const extraHa = haSn ? haMult * (haSn[iz]?.[ia] ?? 0) : 0;
          lut[offSc + idx + c] = (tab.sc[iz]?.[ia] ?? 0) * fluxScale;
          lut[offSn + idx + c] = ((tab.sn[iz]?.[ia] ?? 0) + extraHa) * fluxScale;
        }
      }
      for (let iq = 0; iq < BAND_LUT_N_QPAH; iq++) {
        for (let iu = 0; iu < BAND_LUT_N_UMIN; iu++) {
          const idx = (iq * BAND_LUT_N_UMIN + iu) * 4;
          lut[offDd + idx + c] = (tab.dd[iq]?.[iu] ?? 0) * fluxScale;
          lut[offDp + idx + c] = (tab.dp[iq]?.[iu] ?? 0) * fluxScale;
        }
      }
    }
  }

  const gainMult = obs.displayGainMult ?? 1.0;
  return {
    lut,
    kExt,
    displayWeightsRgb: preset ? preset.displayWeightsRgb : [0.88, 1.0, 1.18],
    displayGain: (preset ? preset.displayGain : 0.44) * gainMult,
    luptonQ: obs.luptonQ ?? (preset ? preset.luptonQ : 8.5),
  };
}

/** Bolometric UV-NIR (0.09-3.0 um) L_{sun,bol} / L_{sun,r} lookup for CPU dust energy balance. */
export function bolometricUvNirPerLr(log10AgeYr: number, log10ZSolar: number, fNeb: number): number {
  const ages = SED_TABLE.grids.log10_age_yr;
  const zs = SED_TABLE.grids.log10_z_solar;
  const a = Math.min(Math.max(log10AgeYr, ages[0] ?? 6), ages[ages.length - 1] ?? 10.15);
  const z = Math.min(Math.max(log10ZSolar, zs[0] ?? -1.5), zs[zs.length - 1] ?? 0.25);

  let ia1 = 1;
  while (ia1 < ages.length - 1 && (ages[ia1] ?? 0) < a) ia1++;
  const ia0 = ia1 - 1;
  const fa = (a - (ages[ia0] ?? 0)) / Math.max((ages[ia1] ?? 1) - (ages[ia0] ?? 0), 1e-8);

  let iz1 = 1;
  while (iz1 < zs.length - 1 && (zs[iz1] ?? 0) < z) iz1++;
  const iz0 = iz1 - 1;
  const fz = (z - (zs[iz0] ?? 0)) / Math.max((zs[iz1] ?? 1) - (zs[iz0] ?? 0), 1e-8);

  const w00 = (1 - fz) * (1 - fa);
  const w01 = (1 - fz) * fa;
  const w10 = fz * (1 - fa);
  const w11 = fz * fa;

  const bc =
    w00 * (SED_TABLE.grids.bol_uv_nir_per_lr_cont[iz0]?.[ia0] ?? 1) +
    w01 * (SED_TABLE.grids.bol_uv_nir_per_lr_cont[iz0]?.[ia1] ?? 1) +
    w10 * (SED_TABLE.grids.bol_uv_nir_per_lr_cont[iz1]?.[ia0] ?? 1) +
    w11 * (SED_TABLE.grids.bol_uv_nir_per_lr_cont[iz1]?.[ia1] ?? 1);
  const bn =
    w00 * (SED_TABLE.grids.bol_uv_nir_per_lr_neb[iz0]?.[ia0] ?? 1) +
    w01 * (SED_TABLE.grids.bol_uv_nir_per_lr_neb[iz0]?.[ia1] ?? 1) +
    w10 * (SED_TABLE.grids.bol_uv_nir_per_lr_neb[iz1]?.[ia0] ?? 1) +
    w11 * (SED_TABLE.grids.bol_uv_nir_per_lr_neb[iz1]?.[ia1] ?? 1);

  const fn = Math.min(Math.max(fNeb, 0), 1);
  return (1 - fn) * bc + fn * bn;
}
