"""Age-gated compact-source redistribution on the exact EXP-0094 thin proxy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(EXPERIMENTS / 'EXP-0094'), str(EXPERIMENTS / 'EXP-0090'),
                str(EXPERIMENTS / 'EXP-0076')]
from attribute import band, checked_buffer, label, match_stats, point_addition, project, source_maps
from compact import (CUTS, KINDS, KPC_PER_ARCSEC, PIX, PSF, SMOOTHS, STRATA,
                     Frame, block_draws, load, model_sigma, profile_helper)

THRESHOLD_LOG_AGE = 7.0
SIGMAS_PC = (20, 30, 45)
FRACTIONS = (.25, .50)
PC_PER_PIXEL = KPC_PER_ARCSEC * 1000 * PIX

def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()

def source_projection(row, metadata, lut, input_dir):
    packed = checked_buffer(input_dir, row['paths']['base']).reshape(-1, metadata['stride'])
    _, flags, point = label(packed, 'base', metadata)
    flux, nebular = band(packed, flags, lut)
    assert point.all()
    np.testing.assert_array_equal(nebular, 0)
    age = packed.view('<u4')[:, 13].copy().view('<f2').reshape(-1, 2)[:, 0].astype(float)
    mask = (age < THRESHOLD_LOG_AGE) & (flux > 0)
    side = metadata['camera']['width']
    assert side == metadata['camera']['height']
    matrix = np.asarray(metadata['cameraMatrix']).reshape(3, 3)[:2]
    centers = packed[mask, :3].astype(float) @ matrix.T * metadata['cameraScalePx'] + (side - 1) / 2
    return centers, flux[mask], flux, side

def render_group(centers, flux, side, sigma_pc):
    axis_var = .13 + model_sigma(PSF)**2 + (sigma_pc / PC_PER_PIXEL)**2
    covariance = np.broadcast_to(axis_var * np.eye(2), (len(flux), 2, 2))
    return project(centers, covariance, flux, side)

def finite_centroid(image):
    x = np.arange(image.shape[1]) @ image.sum(axis=0)
    y = np.arange(image.shape[0]) @ image.sum(axis=1)
    return np.array([x, y]) / image.sum()

def compact_frame(image, track):
    center = ((image.shape[0] - 1) / 2,) * 2
    frame = Frame('proxy', image, np.ones_like(image, dtype=bool), PSF, center, track, False)
    for smoothing in SMOOTHS:
        frame.extract(smoothing)
    return frame

def point_rows(frame, support, smooth, cut, corridor):
    band = frame.bands[smooth]
    arm, row = band['arm'], band['row']
    d = band['distance']
    selected = (d <= 6.) if corridor == 'arm' else ((d >= 12.) & (d <= 20.))
    selected &= support[arm, row] & (band['field'][band['yy'], band['xx']] >= cut)
    coordinates = np.column_stack((band['xx'][selected], band['yy'][selected]))
    lattice = np.zeros_like(frame.length, dtype=int)
    np.add.at(lattice, (arm[selected], row[selected]), 1)
    return coordinates, lattice

def count_blocks(frame, blocks, support, smooth, cut, corridor):
    xy, lattice = point_rows(frame, support, smooth, cut, corridor)
    return xy, np.array([lattice[a, indices].sum() for a, indices in blocks])

def evaluate(frame, common, width_support, width, baseline, reference):
    profiles, _ = frame.get_profiles()
    result = []
    for lo, hi in STRATA:
        block_counts, blocks, selection = block_draws(frame.rad, common, lo, hi)
        if selection is None:
            continue
        support = np.zeros_like(common)
        for arm, indices in blocks:
            support[arm, indices] = True
        lengths = np.array([frame.length[a, indices].sum() for a, indices in blocks]) * KPC_PER_ARCSEC
        resampled_lengths = lengths[selection].sum(axis=1)
        width_metrics = {}
        for smooth in SMOOTHS:
            smooth_name = str(smooth)
            selected_width = width_support[smooth_name] & (frame.rad >= lo) & (frame.rad < hi)
            width_blocks, rows, width_draws = block_draws(frame.rad, selected_width, lo, hi)
            if width_draws is not None:
                summary = {}
                for field in ('matched', smooth_name):
                    median = np.median(np.concatenate([profiles[field][a, ids] for a, ids in rows]), axis=0)
                    summary[field] = float(width(median)[0])
                summary['n_blocks_per_arm'] = width_blocks
                width_metrics[smooth_name] = summary
        stats = {}
        for smooth in SMOOTHS:
            stats[str(smooth)] = {}
            for cut in CUTS:
                stats[str(smooth)][str(cut)] = {}
                for corridor in KINDS:
                    coords, count = count_blocks(frame, blocks, support, smooth, cut, corridor)
                    base_coords, base_count = count_blocks(baseline, blocks, support, smooth, cut, corridor)
                    ref_coords, _ = count_blocks(reference, blocks, support, smooth, cut, corridor)
                    draws = count[selection].sum(axis=1) / resampled_lengths
                    delta_draws = (count - base_count)[selection].sum(axis=1) / resampled_lengths
                    match = match_stats(ref_coords, coords)
                    stats[str(smooth)][str(cut)][corridor] = {
                        'count': int(count.sum()), 'baseline_count': int(base_count.sum()),
                        'usable_primary_kpc': lengths.sum(), 'counts_per_primary_kpc': count.sum() / lengths.sum(),
                        'ci95': np.percentile(draws, [2.5, 97.5]).tolist(),
                        'paired_delta_per_primary_kpc': (count.sum() - base_count.sum()) / lengths.sum(),
                        'paired_delta_ci95': np.percentile(delta_draws, [2.5, 97.5]).tolist(),
                        'archive_matches': match,
                        'proxy_baseline_matches': match_stats(base_coords, coords),
                    }
        result.append({'range_arcsec': [lo, hi], 'blocks_per_arm': block_counts, 'counts': stats, 'width_arcsec': width_metrics})
    return result

def run(root, input_dir):
    capture = input_dir / 'inputs.json'
    metadata = json.loads(capture.read_text())
    audit_path = root / 'docs/research/experiments/EXP-0072/results.json'
    audit = json.loads(audit_path.read_text())
    previous_path = EXPERIMENTS / 'EXP-0094/report.json'
    previous = json.loads(previous_path.read_text())
    lut = checked_buffer(input_dir, metadata['compiledLut'])
    assert sha256(lut.tobytes()).hexdigest() == audit['lutSha256']
    frames, data, width_src = load(root)
    width = profile_helper(width_src)
    for frame in frames.values():
        for smooth in SMOOTHS:
            frame.extract(smooth)
    common = np.logical_and.reduce([frame.density_support() for frame in frames.values()])
    archived_profiles = [frame.get_profiles()[1] for frame in frames.values()]
    width_support = {
        str(smooth): np.logical_and.reduce([s[str(smooth)] & s['matched'] for s in archived_profiles])
        for smooth in SMOOTHS
    }
    profile_dir = root / 'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
    results = {}
    for case in audit['cases']:
        if case['variant'] != 'baseline':
            continue
        seed = str(case['seed'])
        print('projecting seed ' + seed, file=sys.stderr, flush=True)
        reference = frames['synthetic_' + seed]
        track = profile_dir / f'analysis-{seed}' / 'continuum_tracks.npz'
        _, maps, max_error = source_maps(seed, metadata, case, input_dir)
        total = sum(maps.values())
        all_points = maps['basePoint']
        centers, flux, all_point_fluxes, side = source_projection(metadata['seeds'][seed], metadata, lut, input_dir)
        unchanged = render_group(centers, flux, side, 0)
        assert np.max(unchanged - all_points) < 1e-10
        base = compact_frame(total, track)
        baseline_eval = evaluate(base, common, width_support, width, base, reference)
        young_sum = unchanged.sum()
        baseline_centroid = finite_centroid(unchanged)
        records = {
            'n_young_points': len(flux), 'n_all_points': len(all_point_fluxes),
            'young_unattenuated_f814w_fraction_of_all_point_weights': flux.sum() / all_point_fluxes.sum(),
            'young_unattenuated_f814w_nmgy': flux.sum(),
            'all_point_unattenuated_f814w_nmgy': all_point_fluxes.sum(),
            'young_finite_image_f814w_nmgy': young_sum,
            'total_finite_image_f814w_nmgy': total.sum(),
            'budget_audit_max_relative_error': max_error,
            'variants': {'unchanged': baseline_eval}
        }
        stress = compact_frame(total - all_points + point_addition(all_points), track)
        records['variants']['all_points_low_pass_6arcsec'] = evaluate(stress, common, width_support, width, base, reference)
        del stress
        for key, previous_key in (('unchanged', 'all_sources'), ('all_points_low_pass_6arcsec', 'blurred_basePoint')):
            for current, prior in zip(records['variants'][key], previous['maps'][seed]['variants'][previous_key], strict=True):
                assert current['range_arcsec'] == prior['range_arcsec']
                for cut in CUTS:
                    old = prior['densities'][str(cut)]
                    new = current['counts']['6.0'][str(cut)]['arm']
                    assert old['count'] == new['count']
                    assert old['recall_count'] == new['archive_matches']['recall_count']
        for sigma in SIGMAS_PC:
            broad = render_group(centers, flux, side, sigma)
            normalization = young_sum / broad.sum()
            broad *= normalization
            np.testing.assert_allclose(young_sum, broad.sum(), rtol=1e-13)
            for fraction in FRACTIONS:
                name = f'young_{int(fraction * 100)}pct_sigma{sigma}pc'
                image = total + fraction * (broad - unchanged)
                assert image.min() >= -1e-12
                np.testing.assert_allclose(image.sum(), total.sum(), rtol=1e-13)
                stats = evaluate(compact_frame(image, track), common, width_support, width, base, reference)
                records['variants'][name] = stats
                records.setdefault('variant_audits', {})[name] = {
                    'flux_moved_unattenuated_before_crop_nmgy': fraction * flux.sum(),
                    'intrinsic_flux_relative_drift': (flux * (1 - fraction) + flux * fraction).sum() / flux.sum() - 1,
                    'redistributed_young_finite_image_normalization_factor': normalization,
                    'total_finite_image_relative_drift': image.sum() / total.sum() - 1,
                    'young_finite_image_centroid_delta_px': (fraction * (finite_centroid(broad) - baseline_centroid)).tolist(),
                    'added_axis_variance_pc2_per_affected_source': fraction * sigma**2,
                }
                print(seed + ' completed ' + name, file=sys.stderr, flush=True)
        results[seed] = records
    return {
        'scope': 'Exact F814W camera base inputs in finite matched thin CPU projection.',
        'input_sha256': digest_file(capture), 'exp0094_report_sha256': digest_file(previous_path),
        'source_budget_audit_sha256': digest_file(audit_path),
        'tool_sha256': {path: digest_file(EXPERIMENTS / path) for path in
                        ('EXP-0094/attribute.py', 'EXP-0090/compact.py', 'EXP-0076/phase_scan.py')},
        'dev_input_sha256': data, 'pc_per_pixel': PC_PER_PIXEL, 'nominal_matched_psf_fwhm_arcsec': PSF,
        'age_gate_log10_years_strict_upper_bound': THRESHOLD_LOG_AGE,
        'counts': results,
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('worktree', type=Path)
    parser.add_argument('input_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.worktree.resolve(), args.input_dir), indent=2, allow_nan=False))
