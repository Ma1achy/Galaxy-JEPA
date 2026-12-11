"""Screen young association representations at fixed source flux in the thin projection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('worktree', type=Path)
parser.add_argument('--contact-sheet', type=Path)
args = parser.parse_args()
root = args.worktree.resolve()
experiments = root / 'docs/research/experiments'
sys.path[:0] = [str(experiments / name) for name in ('EXP-0094', 'EXP-0090', 'EXP-0076')]
from attribute import band, checked_buffer, label, match_stats, project, source_maps
from compact import CUTS, KPC_PER_ARCSEC, PIX, PSF, SMOOTHS, STRATA, Frame, block_draws, load, model_sigma

dev = root / 'datasets/splat_realism_bench/iteration16_takeover'
packed = dev / 'compact_peak_source_attribution'
native = dev / 'native_residual_knot_attribution'
metadata = json.loads((packed / 'inputs.json').read_bytes())
audit = json.loads((experiments / 'EXP-0072/results.json').read_bytes())
manifest = json.loads((native / 'output-manifest.json').read_bytes())
lut = checked_buffer(packed, metadata['compiledLut'])
assert metadata['compiledLut']['sha256'] == audit['lutSha256']
frames, _, _ = load(root)
for frame in frames.values():
    for smooth in SMOOTHS:
        frame.extract(smooth)
common = np.logical_and.reduce([frame.density_support() for frame in frames.values()])
pc_per_px = KPC_PER_ARCSEC * 1000 * PIX
camera = np.asarray(metadata['cameraMatrix']).reshape(3, 3)[:2]
scale = metadata['cameraScalePx']
side = metadata['camera']['width']
beam = np.eye(2) * (.09 + model_sigma(PSF)**2)


def get_frame(name, plane, track, matched):
    frame = Frame(name, plane, np.isfinite(plane), PSF if matched else 0,
                  ((side - 1) / 2,) * 2, track, False)
    frame.extract(6.)
    return frame


def coordinates(frame, support, cut, side_corridor):
    band_rows = frame.bands[6.]
    arm, row = band_rows['arm'], band_rows['row']
    distance = band_rows['distance']
    in_corridor = ((distance >= 12) & (distance <= 20)) if side_corridor else distance <= 6
    x, y = band_rows['xx'], band_rows['yy']
    use = support[arm, row] & in_corridor & (band_rows['field'][y, x] >= cut)
    return np.column_stack((x[use], y[use]))


def metrics(frame, proxy_ref, native_ref):
    results = []
    for lo, hi in STRATA:
        n_blocks, blocks, draws = block_draws(proxy_ref.rad, common, lo, hi)
        if draws is None:
            continue
        support = np.zeros_like(common)
        for arm, rows in blocks:
            support[arm, rows] = True
        bands = {}
        for cut in CUTS:
            for corridor in ('arm', 'side'):
                xy, prox_xy, native_xy = [coordinates(f, support, cut, corridor == 'side')
                                          for f in (frame, proxy_ref, native_ref)]
                values = frame.peak_density(support, blocks, draws, 6., cut, corridor)
                assert values['count'] == len(xy)
                bands[f'{corridor}_{cut}'] = {
                    **values, 'proxy_matches': match_stats(prox_xy, xy),
                    'native_matches': match_stats(native_xy, xy),
                }
        results.append({'range_arcsec': [lo, hi], 'blocks': n_blocks, 'metrics': bands})
    return results


report = {'analysis': {'band': 'F814W', 'matched_psf_arcsec': PSF,
                        'compact_detector_fwhm_arcsec': 6, 'fwhm_source': 'thin Gaussian proxy'},
          'input_manifest_sha256': sha256((packed/'inputs.json').read_bytes()).hexdigest(),
          'native_manifest_sha256': sha256((native/'output-manifest.json').read_bytes()).hexdigest(),
          'seeds': {}}
panel_names = ['native', 'control', 'same_second_moment_pair', '15pcnt_compact_wing_45pc',
               '15pcnt_compact_wing_75pc', 'all_compact_3pc_stress']
panel_labels = ['Native reference', 'Thin proxy', 'Same-moment pair', '15% core + 45 pc',
                '15% core + 75 pc', 'All compact stress']
if args.contact_sheet:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, len(panel_names), figsize=(14, 7), layout='constrained')

for case in audit['cases']:
    if case['variant'] != 'baseline':
        continue
    seed = str(case['seed'])
    print('rendering young sources, seed ' + seed, file=sys.stderr, flush=True)
    row = metadata['seeds'][seed]
    packed_roots = checked_buffer(packed, row['paths']['roots']).reshape(-1, metadata['stride'])
    names, flags, points = label(packed_roots, 'roots', metadata)
    selection = names == 'macroYoungCluster'
    assert np.count_nonzero(selection) == 1001 and not points[selection].any()
    roots = packed_roots[selection]
    w = sum(band(packed_roots, flags, lut))[selection]
    centres = roots[:, :3].astype(float) @ camera.T * scale + (side - 1) / 2
    radii = np.maximum(roots[:, 4:7].astype(float), .008)*scale
    basis = camera @ Rotation.from_quat(roots[:, 8:12]).as_matrix()
    geom = (basis * radii[:, None, :]**2) @ np.swapaxes(basis, 1, 2)
    cov = geom + beam
    _, maps, _ = source_maps(seed, metadata, case, packed)
    original = project(centres, cov, w, side)
    np.testing.assert_allclose(original, maps['macroYoungCluster'], rtol=5e-13, atol=1e-10)
    rest = sum(values for name, values in maps.items() if name not in ('macroYoungCluster', 'basePoint'))
    full = rest + original
    trk = dev / 'synthetic_m51_profiles' / f'analysis-{seed}' / 'continuum_tracks.npz'
    no_base_path = native / f'without-base-{seed}.f32'
    native_bytes = no_base_path.read_bytes()
    assert sha256(native_bytes).hexdigest() == manifest['captures'][seed]['without-base']['sha256']
    native_plane = np.frombuffer(native_bytes, '<f4').reshape(3, side, side)[2].astype(float)
    native_ref = get_frame('native-no-base', native_plane, trk, False)
    proxy_ref = get_frame('proxy-no-base', full, trk, True)
    photo = {'native': metrics(native_ref, proxy_ref, native_ref)}
    previous = json.loads((experiments / 'EXP-0103/analysis.json').read_bytes())
    was_native = previous['seeds'][seed]['f814w_metrics']['without-base']
    for current, prior in zip(photo['native'], was_native, strict=True):
        assert current['range_arcsec'] == prior['range_arcsec']
        for cut in CUTS:
            for corridor in ('arm', 'side'):
                assert current['metrics'][f'{corridor}_{cut}']['count'] == prior['metrics'][str(cut)][corridor]['count']
    values, vecs = np.linalg.eigh(geom)
    delta = vecs[:, :, -1] * (.5 * np.sqrt(values[:, -1]))[:, None]
    added = delta[:, :, None] * delta[:, None, :]
    split_cov = cov - added
    np.testing.assert_allclose(split_cov + added, cov)
    np.testing.assert_allclose((centres + delta + centres - delta) / 2, centres)
    split = project(centres - delta, split_cov, w * .5, side)
    split += project(centres + delta, split_cov, w * .5, side)
    photo['same_second_moment_pair'] = split
    cluster_sigma = 3 / (np.sqrt(2*np.log(2))*pc_per_px)
    core_cov = np.broadcast_to(beam + np.eye(2) * cluster_sigma**2, cov.shape)
    compact = project(centres, core_cov, w, side)
    photo['all_compact_3pc_stress'] = compact
    for added_pc in (45, 75):
        wing = project(centres, cov + np.eye(2) * (added_pc/pc_per_px)**2, w, side)
        photo[f'15pcnt_compact_wing_{added_pc}pc'] = .15*compact + .85*wing
        if added_pc == 45:
            photo['wing_only_45pc'] = wing
    photo['control'] = original
    output = {'native': photo.pop('native')}
    if args.contact_sheet:
        panel_row = len(report['seeds'])
        maximum = np.percentile(full, 99)
        for column, (name, label_text) in enumerate(zip(panel_names, panel_labels, strict=True)):
            axis = axes[panel_row, column]
            if name == 'native':
                image = np.where(native_ref.mask, native_ref.base, np.nan)
                maximum_for_panel = np.nanpercentile(image, 99)
            else:
                image = rest + original.sum()/photo[name].sum() * photo[name]
                maximum_for_panel = maximum
            assert np.isfinite(maximum_for_panel) and maximum_for_panel > 0
            axis.imshow(np.arcsinh(image/(.025*maximum_for_panel)), cmap='gray',
                        origin='lower', vmin=0, vmax=np.arcsinh(40))
            axis.set(xticks=[], yticks=[], xlim=(170, 1110), ylim=(170, 1110))
            if panel_row == 0:
                axis.set_title(label_text)
            if column == 0:
                axis.set_ylabel('Seed ' + seed)
    for name, source in photo.items():
        factor = original.sum()/source.sum()
        candidate = rest + factor*source
        np.testing.assert_allclose(candidate.sum(), full.sum(), rtol=2e-15)
        output[name] = {
            'normalization': factor,
            'frame_relative_flux_drift': candidate.sum()/full.sum() - 1,
            'strata': metrics(get_frame(name, candidate, trk, True), proxy_ref, native_ref),
        }
    report['seeds'][seed] = output
if args.contact_sheet:
    figure.suptitle('EXP-0106 · F814W association shapes at common PSF')
    figure.savefig(args.contact_sheet, dpi=120)
print(json.dumps(report, indent=2, allow_nan=False))
