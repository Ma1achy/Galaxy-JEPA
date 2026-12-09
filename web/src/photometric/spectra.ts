import type { ObsState, SurveyPresetId } from './types';

export interface SpectralUniformMatrices {
  kExt: [number, number, number];
  starMeanRgb: [number, number, number];
  starPcaR: [number, number, number, number];
  starPcaG: [number, number, number, number];
  starPcaB: [number, number, number, number];
  nebRgb: [number, number, number];
  dustMatR: [number, number, number, number];
  dustMatG: [number, number, number, number];
  dustMatB: [number, number, number, number];
}

export interface SurveyPresetConfig {
  id: SurveyPresetId;
  label: string;
  bandLabels: [string, string, string];
  wavelengthsUm: [number, number, number]; // displayed as [R, G, B] = [long, mid, short]
  psfSigmaPx: number;
  spikeMode: 0 | 1 | 2;
  description: string;
}

export const SURVEY_PRESETS: Record<Exclude<SurveyPresetId, 'custom_lambda'>, SurveyPresetConfig> = {
  galex_uv: {
    id: 'galex_uv',
    label: 'GALEX UV',
    bandLabels: ['SDSS g (0.47 µm)', 'GALEX NUV (0.23 µm)', 'GALEX FUV (0.15 µm)'],
    wavelengthsUm: [0.4686, 0.2316, 0.1539],
    psfSigmaPx: 2.2,
    spikeMode: 0,
    description: 'Young OB spiral arms & strong UV dust absorption',
  },
  sdss_opt: {
    id: 'sdss_opt',
    label: 'SDSS Optical (i, r, g)',
    bandLabels: ['SDSS i (0.75 µm)', 'SDSS r (0.62 µm)', 'SDSS g (0.47 µm)'],
    wavelengthsUm: [0.748, 0.6166, 0.4686],
    psfSigmaPx: 1.45,
    spikeMode: 0,
    description: 'Canonical Galaxy Zoo 2 optical colour balance',
  },
  hst_opt: {
    id: 'hst_opt',
    label: 'HST ACS Optical',
    bandLabels: ['F814W (0.81 µm)', 'F555W (0.54 µm)', 'F435W (0.43 µm)'],
    wavelengthsUm: [0.8057, 0.536, 0.4328],
    psfSigmaPx: 0.75,
    spikeMode: 1,
    description: 'Sharp space optical with crisp dark dust lanes & 4-spikes',
  },
  euclid_vis_nir: {
    id: 'euclid_vis_nir',
    label: 'Euclid VIS + NISP',
    bandLabels: ['NISP H (1.77 µm)', 'NISP Y (1.08 µm)', 'VIS (0.72 µm)'],
    wavelengthsUm: [1.77, 1.08, 0.715],
    psfSigmaPx: 0.9,
    spikeMode: 0,
    description: 'Wide optical VIS paired with near-IR old stellar light',
  },
  roman_wfi: {
    id: 'roman_wfi',
    label: 'Roman WFI NIR',
    bandLabels: ['F213 (2.13 µm)', 'F158 (1.58 µm)', 'F106 (1.06 µm)'],
    wavelengthsUm: [2.13, 1.577, 1.06],
    psfSigmaPx: 0.85,
    spikeMode: 0,
    description: 'Dust-penetrating near-IR revealing smooth bars & bulges',
  },
  jwst_nircam: {
    id: 'jwst_nircam',
    label: 'JWST NIRCam',
    bandLabels: ['F335M PAH (3.36 µm)', 'F200W (1.99 µm)', 'F115W (1.15 µm)'],
    wavelengthsUm: [3.362, 1.989, 1.154],
    psfSigmaPx: 0.6,
    spikeMode: 2,
    description: 'Ultra-sharp NIR stars + 3.3 µm PAH dust filaments & 6-spikes',
  },
  jwst_miri: {
    id: 'jwst_miri',
    label: 'JWST MIRI Dust',
    bandLabels: ['F2100W VSG (21 µm)', 'F1130W PAH (11.3 µm)', 'F770W PAH (7.7 µm)'],
    wavelengthsUm: [20.795, 11.31, 7.639],
    psfSigmaPx: 1.05,
    spikeMode: 2,
    description: 'Stars fade; dark optical dust lanes invert into glowing PAH webs',
  },
  herschel_fir: {
    id: 'herschel_fir',
    label: 'Herschel FIR',
    bandLabels: ['SPIRE 250 µm', 'PACS 160 µm', 'PACS 70 µm'],
    wavelengthsUm: [250.0, 160.0, 70.0],
    psfSigmaPx: 3.2,
    spikeMode: 0,
    description: 'Diffuse cold thermal dust continuum (22–45 K)',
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

function planckRel(lamUm: number, tempK: number): number {
  const x = Math.min(Math.max(14387.76877 / (Math.max(lamUm, 0.05) * tempK), 1e-5), 600);
  // Scaled by lambda_peak^3 so optical/NIR/MIR peak intensities are O(1)
  const b = (lamUm ** -3) / Math.expm1(x);
  const lamPeak = 2897.8 / tempK;
  const xPeak = 14387.76877 / (lamPeak * tempK);
  const bPeak = (lamPeak ** -3) / Math.expm1(xPeak);
  return b / Math.max(bPeak, 1e-30);
}

function mbbRel(lamUm: number, tempK: number, beta = 1.8): number {
  const lamPeak = (2897.8 / tempK) * (3 / (3 + beta));
  const num = planckRel(lamUm, tempK) * (lamPeak / Math.max(lamUm, 0.1)) ** beta;
  return Math.min(num, 4.0);
}

function evalChannelSpectralRow(lamRestUm: number): {
  starMean: number;
  starPca: [number, number, number, number];
  neb: number;
  dust: [number, number, number, number];
} {
  // Stellar continuum: old (3850 K) vs intermediate (5800 K) vs young OB (16000 K)
  const sOld = planckRel(lamRestUm, 3850) * (1 - 0.5 / (1 + Math.exp(Math.min(Math.max((lamRestUm - 0.4) / 0.025, -40), 40))));
  const sMid = planckRel(lamRestUm, 5900);
  const sYoung = planckRel(lamRestUm, 15500);
  // Suppress stellar Rayleigh-Jeans flux smoothly in MIR/FIR so dust dominates > 5 um
  const irSuppress = 1 / (1 + (lamRestUm / 4.8) ** 3);
  const starMean = Math.max(0.55 * sMid + 0.45 * sOld, 1e-5) * irSuppress;
  // u0 controls young-vs-old age gradient (+u0 = bluer/UV, -u0 = redder/old bulge)
  const dAge = (sYoung - sOld) * 0.65 * irSuppress;
  const dMetal = (sOld - sMid) * 0.25 * irSuppress;

  // Nebular lines (H-alpha 0.656, [O III] 0.501, [O II] 0.373, Pa-alpha 1.875)
  const neb =
    (1.2 * Math.exp(-0.5 * ((lamRestUm - 0.6563) / 0.07) ** 2) +
      0.95 * Math.exp(-0.5 * ((lamRestUm - 0.5007) / 0.06) ** 2) +
      0.5 * Math.exp(-0.5 * ((lamRestUm - 0.3727) / 0.05) ** 2) +
      0.35 * Math.exp(-0.5 * ((lamRestUm - 1.8751) / 0.12) ** 2) +
      0.15 * sYoung) *
    irSuppress;

  // 4-component Draine & Li / THEMIS dust emission: [PAH, warm VSG, 45K warm MBB, 22K cold MBB]
  const pah =
    (0.45 * drude(lamRestUm, 3.3, 0.35) +
      0.75 * drude(lamRestUm, 6.22, 0.5) +
      1.35 * drude(lamRestUm, 7.7, 1.1) +
      1.1 * drude(lamRestUm, 11.3, 0.9) +
      0.4 * drude(lamRestUm, 17.0, 1.8)) *
    (lamRestUm > 2.2 ? 1.0 : 0.0);
  const vsg = 1.1 * mbbRel(lamRestUm, 145, 1.5) * (lamRestUm > 4.0 ? 1.0 : 0.0);
  const warmMbb = 1.0 * mbbRel(lamRestUm, 45, 1.8) * (lamRestUm > 15.0 ? 1.0 : 0.0);
  const coldMbb = 1.0 * mbbRel(lamRestUm, 22, 1.8) * (lamRestUm > 35.0 ? 1.0 : 0.0);

  return {
    starMean,
    starPca: [dAge, dMetal, 0.0, 0.0],
    neb,
    dust: [pah, vsg, warmMbb, coldMbb],
  };
}

/** Compile the ~128-byte spectral projection matrices for the active 3 bands (< 0.05 ms). */
export function compileObsSpectralMatrices(obs: ObsState): SpectralUniformMatrices {
  const z1 = 1 + Math.max(0, obs.redshiftZ);
  const r0 = evalChannelSpectralRow(obs.bandWavelengthsUm[0] / z1);
  const r1 = evalChannelSpectralRow(obs.bandWavelengthsUm[1] / z1);
  const r2 = evalChannelSpectralRow(obs.bandWavelengthsUm[2] / z1);

  return {
    kExt: [
      attenuationKLambda(obs.bandWavelengthsUm[0] / z1),
      attenuationKLambda(obs.bandWavelengthsUm[1] / z1),
      attenuationKLambda(obs.bandWavelengthsUm[2] / z1),
    ],
    starMeanRgb: [r0.starMean, r1.starMean, r2.starMean],
    starPcaR: r0.starPca,
    starPcaG: r1.starPca,
    starPcaB: r2.starPca,
    nebRgb: [r0.neb, r1.neb, r2.neb],
    dustMatR: r0.dust,
    dustMatG: r1.dust,
    dustMatB: r2.dust,
  };
}

/** Build a continuous 3-band triplet centred around any wavelength in [0.15, 400] µm. */
export function continuousWavelengthTriplet(centerUm: number): [number, number, number] {
  const c = Math.min(Math.max(centerUm, 0.15), 400);
  return [c * 1.28, c, c * 0.78];
}
