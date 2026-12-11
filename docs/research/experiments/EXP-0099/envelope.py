"""CPU-only reference scales for exact packed camera F814W source weights."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

root = Path(sys.argv[1]).resolve()
base = Path(sys.argv[2]).resolve()
experiment_dir = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(experiment_dir / 'EXP-0094'), str(experiment_dir / 'EXP-0090')]
from attribute import band, checked_buffer, label
from compact import KPC_PER_ARCSEC, PIX, PSF, exact_distances

input_manifest = (base / 'inputs.json').read_bytes()
expected_digests = dict(
    (name, digest)
    for digest, name in (
        line.split(maxsplit=1)
        for line in (experiment_dir / 'EXP-0094/manifest.sha256').read_text().splitlines()
    )
)
input_digest = sha256(input_manifest).hexdigest()
if input_digest != expected_digests['inputs.json']:
    raise ValueError('Packed input manifest differs from the archived EXP-0094 manifest')
metadata = json.loads(input_manifest)
lut = checked_buffer(base, metadata['compiledLut'])
profile_dir = root / 'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
sky_pc = KPC_PER_ARCSEC * 1000
fwhm_to_sigma = np.sqrt(8 * np.log(2))
distance_pc = metadata['obs']['distanceMpc'] * 1e6
assert np.isclose(distance_pc / 206264.806, sky_pc)
distance_modulus = 5 * np.log10(distance_pc / 10)
# ACS/WFC F814W approximate AB–Vega, STScI ACS ISR 2007-02 table 5.
ab_offset = 25.921 - 25.498
thresholds = {
    'legus_disk_f814w_90pct': 22.70 + ab_offset,
    'legus_f814w_lf_cut': 22.25 + ab_offset,
    'legus_f814w_lf_break': 20.73 + ab_offset,
}
point_sigma = np.hypot(PSF / fwhm_to_sigma, np.sqrt(.13) * PIX) * sky_pc

def weighted_quantile(v, w, q):
    order = np.argsort(v)
    return np.interp(q, (np.cumsum(w[order]) - 0.5 * w[order]) / w.sum(), v[order])

def summarize(w, age):
    m = 22.5 - 2.5 * np.log10(w)
    bins = [(0, 7), (7, 7.5), (7.5, 8.4), (8.4, 14)]
    total = w.sum()
    young_bright = (age < 7) & (m <= thresholds['legus_f814w_lf_break'])
    return {
        'n': len(w), 'sum_model_pre_transfer_nmgy': total,
        'model_pre_transfer_apparent_ab_min_q01_q05_q50': np.quantile(m, [0, .01, .05, .5]).tolist(),
        'model_pre_transfer_absolute_ab_min_q01_q05_q50': (np.quantile(m, [0, .01, .05, .5]) - distance_modulus).tolist(),
        'flux_weighted_ab_q10_q50_q90': weighted_quantile(m, w, [.1, .5, .9]).tolist(),
        'count_weighted_log_age_q10_q50_q90': np.quantile(age, [.1, .5, .9]).tolist(),
        'flux_weighted_log_age_q10_q50_q90': weighted_quantile(age, w, [.1, .5, .9]).tolist(),
        'flux_weighted_mean_log_age': np.average(age, weights=w),
        'flux_weighted_mean_age_myr': np.average(10 ** (age - 6), weights=w),
        'age_bin_log_yr_count_and_flux_fraction': {
            f'[{lo}, {hi})': [int(np.count_nonzero(k)), w[k].sum() / total]
            for lo, hi in bins for k in [(age >= lo) & (age < hi)]
        },
        'young_lt10myr_and_brighter_than_legus_lf_break': {
            'n': int(young_bright.sum()), 'flux_fraction': w[young_bright].sum() / total,
        },
        'threshold': {
            label: {'model_apparent_ab': threshold,
                    'count_at_or_brighter': int(np.count_nonzero(k)),
                    'fraction_of_model_flux_at_or_brighter': w[k].sum() / total,
                    'weighted_median_log_age_at_or_brighter': weighted_quantile(age[k], w[k], .5) if k.any() else None}
            for label, threshold in thresholds.items() for k in [m <= threshold]
        },
    }

def kernel(sigma_pc):
    final_sigma = np.hypot(point_sigma, sigma_pc)
    return {'added_axis_sigma_pc': sigma_pc,
            'added_axis_variance_pc2': sigma_pc**2,
            'final_axis_variance_pc2': final_sigma**2,
            'added_gaussian_half_light_radius_pc': np.sqrt(2 * np.log(2)) * sigma_pc,
            'effective_fwhm_arcsec': final_sigma * fwhm_to_sigma / sky_pc,
            'gaussian_isolated_center_fraction_of_original_fixed_flux': (point_sigma / final_sigma)**2,
            'four_equal_taps_radius_pc': np.sqrt(2) * sigma_pc,
            'four_equal_taps_relative_intensity_at_original_center': np.exp(-(sigma_pc / point_sigma)**2)}

out = {
    'source_inputs_sha256': input_digest,
    'compiled_lut_sha256': metadata['compiledLut']['sha256'],
    'scale_pc_per_arcsec': sky_pc, 'model_distance_modulus_ab': distance_modulus,
    'point_proxy_native_axis_sigma_pc': np.sqrt(.13) * PIX * sky_pc,
    'matched_point_axis_sigma_pc': point_sigma, 'approx_acs_f814w_ab_minus_vega': ab_offset,
    'legend': 'All source quantities are unattenuated model camera packets. Matched kernels are analytic infinite-plane sensitivity only.',
    'thresholds': thresholds,
    'matched_kernel_cases': [kernel(s) for s in (0, 2.1 / np.sqrt(2*np.log(2)), 10 / np.sqrt(2*np.log(2)), 10, 20, 30, 45, 60, 75, 6 * sky_pc / fwhm_to_sigma)],
    'seeds': {},
}
project = np.array(metadata['cameraMatrix']).reshape(3, 3)[:2]
project[1] /= np.cos(np.deg2rad(22))
sky_scale = metadata['cameraScalePx'] * metadata['scenePixelArcsec']
for seed, spec in metadata['seeds'].items():
    src = spec['paths']['base']
    records = checked_buffer(base, src).reshape(-1, metadata['stride'])
    _, flags, _ = label(records, 'base', metadata)
    weights, neb = band(records, flags, lut)
    np.testing.assert_array_equal(neb, 0)
    age = records.view('<u4')[:, 13].copy().view('<f2').reshape(-1, 2)[:, 0].astype(float)
    profile = profile_dir / f'analysis-{seed}' / 'continuum_tracks.npz'
    with np.load(profile) as data:
        radii = data['radius_arcsec']
        theta = data['arm_angle_rad']
        lines = np.stack((radii * np.cos(theta), radii * np.sin(theta)), axis=-1)
    loc = records[:, :3] @ project.T * sky_scale
    distances, index = zip(*(exact_distances(loc, line) for line in lines), strict=True)
    arm = np.argmin(distances, axis=0)
    rows = np.rint(np.choose(arm, index)).astype(int)
    distance = np.choose(arm, distances)
    radius = radii[rows]
    radial = (radius >= 65) & (radius < 125) & (weights > 0)
    corridor = radial & (distance <= 6)
    side = radial & (distance >= 12) & (distance <= 20)
    out['seeds'][seed] = {
        'packed_sha256': src['sha256'], 'track_sha256': sha256(profile.read_bytes()).hexdigest(),
        'arm': summarize(weights[corridor], age[corridor]),
        'side': summarize(weights[side], age[side]),
    }
print(json.dumps(out, indent=2))
