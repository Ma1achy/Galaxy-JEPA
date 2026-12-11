"""Measure native base-point attribution using the frozen EXP-0090 detector."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('worktree', type=Path)
parser.add_argument('capture', type=Path)
parser.add_argument('--compact-tools', type=Path, required=True)
parser.add_argument('--proxy-tools', type=Path, required=True)
args = parser.parse_args()
sys.path[:0] = [str(args.compact_tools), str(args.proxy_tools)]
from compact import CUTS, PSF, SMOOTHS, STRATA, Frame, block_draws, load
from attribute import match_stats, peaks, point_addition

frames, inputs, _ = load(args.worktree)
for frame in frames.values():
    for smooth in SMOOTHS:
        frame.extract(smooth)
common = np.logical_and.reduce([frame.density_support() for frame in frames.values()])
observation = {}
for name in ('M51_I', 'M51_R'):
    frame = frames[name]
    observation[name] = []
    for lo, hi in STRATA:
        count, blocks, select = block_draws(frame.rad, common, lo, hi)
        if select is None:
            continue
        observation[name].append({'range_arcsec': [lo, hi], 'n_blocks': count,
            'densities': {str(cut): frame.peak_density(common, blocks, select, 6., cut, 'arm')
                          for cut in CUTS}})

track_dir = args.worktree/'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
capture_manifest = (args.capture/'output-manifest.json').read_bytes()
capture_metadata = json.loads(capture_manifest)
seeds = {}
for seed in ('628', '7', '941'):
    print('Measuring native F814W seed '+seed, file=sys.stderr, flush=True)
    digests = {}
    native = {}
    for variant in ('control', 'without', 'only', 'restore'):
        content = (args.capture/f'{variant}-{seed}.f32').read_bytes()
        digests[variant] = sha256(content).hexdigest()
        registered = capture_metadata['captures'][seed][variant]
        assert registered['sha256'] == digests[variant]
        assert registered['slots'] == {'macro': 8951, 'macroAndLodSlots': 41719,
                                       'base': 26000, 'activeTotalSlots': 67719}
        native[variant] = np.frombuffer(content, dtype='<f4').reshape(3, 1280, 1280).astype(float)
    assert digests['control'] == digests['restore']
    control = native['control']
    without = native['without']
    only = native['only']
    for values in (control, without, only):
        assert np.isfinite(values).all() and (values >= 0).all()
    closure = control - without - only
    summed = lambda values: values.sum(axis=(1, 2))
    flux = summed(control)
    budget = {
        'control_native_channel_sums': flux.tolist(),
        'only_native_channel_sums': summed(only).tolist(),
        'without_native_channel_sums': summed(without).tolist(),
        'only_flux_fraction': (summed(only) / flux).tolist(),
        'closure_absolute_L1_fraction': (summed(np.abs(closure)) / flux).tolist(),
        'closure_max_absolute': np.max(np.abs(closure), axis=(1, 2)).tolist(),
    }
    redistributed = control[2] - only[2] + point_addition(only[2])
    np.testing.assert_allclose(redistributed.sum(), flux[2], rtol=1e-13)
    assert (redistributed >= 0).all()
    budget['equal_flux_smoothed_base_native_F814W_sum'] = float(redistributed.sum())
    stats = {}
    reference = frames['synthetic_'+seed]
    variants = {'control':control[2], 'without_base':without[2], 'equal_flux_smoothed_base':redistributed}
    track = track_dir / f'analysis-{seed}/continuum_tracks.npz'
    for name, raw in variants.items():
        frame = Frame(name, raw, np.isfinite(raw), 0, ((raw.shape[0]-1)/2,)*2, track, False)
        frame.extract(6.)
        stats[name] = []
        for lo, hi in STRATA:
            count, blocks, select = block_draws(reference.rad, common, lo, hi)
            if select is None:
                continue
            used = np.zeros_like(common)
            for arm, rows in blocks:
                used[arm, rows] = True
            densities = {}
            for cut in CUTS:
                metrics = frame.peak_density(used, blocks, select, 6., cut, 'arm')
                metrics.update(match_stats(peaks(reference, used, lo, hi, cut), peaks(frame, used, lo, hi, cut)))
                densities[str(cut)] = metrics
            stats[name].append({'range_arcsec': [lo, hi], 'n_blocks': count, 'densities': densities})
    seeds[seed] = {'hashes':digests, 'budget':budget, 'metrics':stats}

report = {
    'capture_manifest_sha256':sha256(capture_manifest).hexdigest(),
    'input_sha256':{str(Path(key).relative_to(args.worktree)): value for key, value in inputs.items()},
    'method':{'channel':'hst.acs.f814w', 'analysis_gaussian_fwhm_arcsec':PSF,
              'compact_detector_broad_fwhm_arcsec':6., 'base_diagnostic_gaussian_fwhm_arcsec':6.,
              'base_diagnostic_boundary':'reflect', 'base_diagnostic_stage':'native detector plane before analysis matching',
              'cuts':CUTS, 'nominal_strata':STRATA, 'comparison':'EXP-0090 common DEV support, fixed continuum tracks'},
    'observational_proxies':observation,
    'seeds':seeds,
}
print(json.dumps(report, indent=2, allow_nan=False))
