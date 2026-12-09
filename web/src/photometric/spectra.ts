import sedTableRaw from './default_sed_v2.json';
import type { ObsState, SurveyPresetId } from './types';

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

export interface SurveyPresetConfig {
  id: BuiltinSurveyId;
  label: string;
  /** Canonical registry band IDs ordered [R=long, G=mid, B=short] for display mapping. */
  bandIds: [string, string, string];
  bandLabels: [string, string, string];
  wavelengthsUm: [number, number, number];
  displayPsfSigmaPx: number;
  /** Presentation-only white-balance weights [w_R, w_G, w_B] (ignored in canonical linear mode). */
  displayWeightsRgb: [number, number, number];
  displayGain: number;
  /** Optional rest-frame HST WFC3 F657N continuum-subtracted H-alpha line weight blended into R. */
  halphaNarrowbandWeight?: number;
  description: string;
}

export interface RegisteredBandInfo {
  id: string;
  svoFilterId: string;
  effectiveWavelengthUm: number;
}

/** All 19 SVO-integrated filters baked into `default_sed_v2.json`, sorted short -> long wavelength. */
export const REGISTERED_BANDS: readonly RegisteredBandInfo[] = Object.entries(SED_TABLE.bands)
  .map(([id, entry]) => ({
    id,
    svoFilterId: entry.svo_filter_id,
    effectiveWavelengthUm: entry.effective_wavelength_um,
  }))
  .sort((a, b) => a.effectiveWavelengthUm - b.effectiveWavelengthUm);

/**
 * S0 v3 display palettes: HST / Astrophotography True-Colour + H-alpha (default), SDSS Optical,
 * JWST/Roman NIR, GALEX UV, and JWST MIRI dust-emission diagnostic.
 * Display weights are strictly presentation-only; canonical linear outputs are unweighted nMgy/px.
 */
export const SURVEY_PRESETS: Record<BuiltinSurveyId, SurveyPresetConfig> = {
  hst_true_halpha: {
    id: 'hst_true_halpha',
    label: 'HST True-Colour + Hα (F814W+F657N, F555W, F438W)',
    bandIds: ['hst.acs.f814w', 'hst.wfc3.f555w', 'hst.wfc3.f438w'],
    bandLabels: [
      'HST F814W + F657N Hα (0.80 + 0.66 µm)',
      'HST WFC3 F555W V (0.53 µm)',
      'HST WFC3 F438W B (0.43 µm)',
    ],
    wavelengthsUm: [0.8057, 0.5308, 0.4326],
    displayPsfSigmaPx: 0.65,
    displayWeightsRgb: [0.74, 0.96, 1.66],
    displayGain: 0.50,
    halphaNarrowbandWeight: 0.16,
    description: 'Hubble Heritage B-V-I + narrowband F657N Hα (ruby-pink H II nebulae & blue OB stars)',
  },
  sdss_opt: {
    id: 'sdss_opt',
    label: 'SDSS Optical (i, r, g)',
    bandIds: ['sdss.i', 'sdss.r', 'sdss.g'],
    bandLabels: ['SDSS i (0.75 µm)', 'SDSS r (0.62 µm)', 'SDSS g (0.47 µm)'],
    wavelengthsUm: [0.748, 0.6166, 0.4686],
    displayPsfSigmaPx: 1.05,
    displayWeightsRgb: [0.78, 1.0, 1.38],
    displayGain: 0.42,
    description: 'SDSS Lupton (i, r, g) optical survey colour balance',
  },
  nir_roman_jwst: {
    id: 'nir_roman_jwst',
    label: 'Near-IR (F200W, Roman F158, F115W)',
    bandIds: ['jwst.nircam.f200w', 'roman.wfi.f158', 'jwst.nircam.f115w'],
    bandLabels: ['NIRCam F200W (1.99 µm)', 'Roman F158 (1.58 µm)', 'NIRCam F115W (1.15 µm)'],
    wavelengthsUm: [1.9886, 1.577, 1.1543],
    displayPsfSigmaPx: 0.72,
    displayWeightsRgb: [0.88, 1.0, 1.15],
    displayGain: 0.34,
    description: 'Dust-penetrating near-IR stellar mass view',
  },
  galex_uv: {
    id: 'galex_uv',
    label: 'GALEX UV (SDSS g, NUV, FUV)',
    bandIds: ['sdss.g', 'galex.nuv', 'galex.fuv'],
    bandLabels: ['SDSS g (0.47 µm)', 'GALEX NUV (0.23 µm)', 'GALEX FUV (0.15 µm)'],
    wavelengthsUm: [0.4686, 0.2316, 0.1539],
    displayPsfSigmaPx: 1.45,
    displayWeightsRgb: [0.36, 1.15, 1.65],
    displayGain: 0.65,
    description: 'Young OB complexes & strong UV dust extinction',
  },
  jwst_miri: {
    id: 'jwst_miri',
    label: 'JWST MIRI Dust Diagnostic (21, 11.3, 7.7 µm)',
    bandIds: ['jwst.miri.f2100w', 'jwst.miri.f1130w', 'jwst.miri.f770w'],
    bandLabels: ['MIRI F2100W (20.8 µm)', 'MIRI F1130W (11.3 µm)', 'MIRI F770W (7.6 µm)'],
    wavelengthsUm: [20.795, 11.3085, 7.6393],
    displayPsfSigmaPx: 0.9,
    displayWeightsRgb: [0.85, 1.0, 1.15],
    displayGain: 0.55,
    description: 'Draine & Li (2007) PAH & warm dust emission diagnostic',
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

  const preset =
    obs.surveyPreset !== 'custom_lambda' && obs.surveyPreset !== 'custom_bands'
      ? SURVEY_PRESETS[obs.surveyPreset]
      : null;

  const halphaWeight = obs.halphaNarrowbandWeight ?? preset?.halphaNarrowbandWeight ?? 0;

  for (let c = 0; c < 3; c++) {
    const bid = obs.bandIds[c] ?? '';
    const lam = obs.bandWavelengthsUm[c] ?? 0.55;
    const tab =
      obs.surveyPreset !== 'custom_lambda' && bid in SED_TABLE.bands
        ? interpBandZ(bid, obs.redshiftZ)
        : scrubberBandTables(lam, obs.redshiftZ);
    kExt[c] = tab.kExt;

    // Hubble Heritage narrowband H-alpha + Case-B H-beta Balmer excess (100% into Red, 16% into Blue -> ruby-pink!)
    const haMult = c === 0 ? halphaWeight : c === 2 ? 0.16 * halphaWeight : 0;
    const haSn =
      haMult > 0 && 'hst.wfc3.f657n' in SED_TABLE.bands
        ? interpBandZ('hst.wfc3.f657n', 0.0).sn
        : null;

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

  const gainMult = obs.displayGainMult ?? 1.0;
  return {
    lut,
    kExt,
    displayWeightsRgb: preset ? preset.displayWeightsRgb : [0.88, 1.0, 1.18],
    displayGain: (preset ? preset.displayGain : 0.42) * gainMult,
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
