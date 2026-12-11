"""Validate native emission decomposition and measure fixed EXP-0090 peak metrics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import convolve

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('worktree', type=Path)
parser.add_argument('capture', type=Path)
args = parser.parse_args()
root = args.worktree.resolve()
sys.path[:0] = [str(root/'docs/research/experiments'/experiment) for experiment in ('EXP-0090','EXP-0094')]
from compact import APERTURE, CUTS, PSF, SMOOTHS, STRATA, Frame, block_draws, load, mapped_image
from attribute import match_stats


def selected_peaks(frame, used, cut, kind):
    band = frame.bands[6.]
    a, j = band['arm'], band['row']
    dist = band['distance']
    corridor = dist <= 6. if kind == 'arm' else ((dist >= 12.) & (dist <= 20.))
    selected = used[a, j] & corridor & (band['field'][band['yy'], band['xx']] >= cut)
    return np.column_stack((band['xx'][selected], band['yy'][selected]))


def frame_metrics(frame, reference, common, local_aperture):
    rows = []
    for lo, hi in STRATA:
        count, blocks, select = block_draws(frame.rad, common, lo, hi)
        if select is None:
            continue
        used = np.zeros_like(common)
        for a, j in blocks:
            used[a,j] = True
        summary = {}
        for cut in CUTS:
            summary[str(cut)] = {}
            for kind in ('arm', 'side'):
                start_peaks = selected_peaks(reference, used, cut, kind)
                end_peaks = selected_peaks(frame, used, cut, kind)
                values = frame.peak_density(used, blocks, select, 6., cut, kind)
                values.update(match_stats(start_peaks, end_peaks))
                if local_aperture is not None and len(start_peaks):
                    x, y = start_peaks.T
                    base = local_aperture['without-base'][y, x]
                    assert (base > 0.).all()
                    values['direct_fraction_of_fixed_residual_peak_aperture_q10_50_90'] = {
                        family: np.quantile(local_aperture[family][y,x]/base,[.1,.5,.9]).tolist()
                        for family in ('young-only','hii-only')
                    }
                summary[str(cut)][kind] = values
        rows.append({'range_arcsec':[lo,hi],'n_blocks_per_arm':count,'metrics':summary})
    return rows


def budget(images):
    background = images['without-base']
    young = background - images['without-base-young']
    hii = background - images['without-base-hii']
    total = images['control']
    sums = lambda image: image.sum(axis=(1,2))
    ref = sums(background)
    bas = sums(total)
    closure = {
        'mutual': images['without-base-young'] + images['without-base-hii'] -
                  background - images['without-base-young-hii'],
    }
    norm = {mode:(sums(np.abs(residual))/ref).tolist() for mode,residual in closure.items()}
    assert max(row[2] for row in norm.values()) < 2e-6, norm
    return {'F657N_F657N_F814W_raw_sums':{name:sums(raw).tolist() for name,raw in images.items()},
            'relative_L1_inclusion_exclusion_error_by_band':norm,
            'negative_margin_magnitude_relative_to_no_base':{
                'young':(sums(np.maximum(-young,0.))/ref).tolist(),
                'hii':(sums(np.maximum(-hii,0.))/ref).tolist(),
            },
            'young_direct_fraction_of_full_raster':(sums(young)/bas).tolist(),
            'hii_direct_fraction_of_full_raster':(sums(hii)/bas).tolist(),
            'young_direct_fraction_of_no_base_raster':(sums(young)/ref).tolist(),
            'hii_direct_fraction_of_no_base_raster':(sums(hii)/ref).tolist()}


shots = json.loads((args.capture/'output-manifest.json').read_bytes())
references = json.loads((args.capture/'reference-manifest.json').read_bytes())
base_reference = json.loads((args.capture/'base-reference.json').read_bytes())
root_reference = json.loads((args.capture/'root-reference.json').read_bytes())
frames, inputs, _ = load(root)
for frame in frames.values():
    for smooth in SMOOTHS:
        frame.extract(smooth)
common = np.logical_and.reduce([frame.density_support() for frame in frames.values()])
track_dir = root/'datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles'
seeds = {}
for seed in ('628','7','941'):
    print('Measuring seed '+seed, file=sys.stderr, flush=True)
    variant_manifest = shots['captures'][seed]
    images = {}
    for name,item in variant_manifest.items():
        blob = (args.capture/f'{name}-{seed}.f32').read_bytes()
        assert sha256(blob).hexdigest() == item['sha256']
        assert item['slots'] == {'macro':8951,'macroAndLodSlots':41719,'base':26000,'activeTotalSlots':67719}
        assert item['rootSha256'] == root_reference['expected_root_sha256_by_seed'][seed]
        images[name] = np.frombuffer(blob,dtype='<f4').reshape(3,1280,1280).astype(float)
        assert np.isfinite(images[name]).all() and (images[name]>=0.).all()
    assert variant_manifest['without-base']['sha256'] == base_reference['captures'][seed]['without']['sha256']
    assert variant_manifest['control']['sha256'] == references['captures']['control'][seed] == variant_manifest['restore']['sha256']
    b = budget(images)
    track = track_dir/f'analysis-{seed}/continuum_tracks.npz'
    def frame_for(name):
        raw = images[name][2]
        frame = Frame(name,raw,np.isfinite(raw),0,((raw.shape[0]-1)/2,)*2,track,False)
        frame.extract(6.)
        return frame
    reference = frame_for('without-base')
    aperture_maps = {}
    # Family apertures are paired differences under frozen transfer, with no
    # standalone isolated family framebuffer in this instrumentation revision.
    for name in ('without-base','young-only','hii-only'):
        raw = (images['without-base'][2] - images[
            {'young-only':'without-base-young','hii-only':'without-base-hii'}[name]][2]
            if name != 'without-base' else images[name][2])
        matched, good = mapped_image(raw,np.isfinite(raw),0,PSF)
        aperture_maps[name] = convolve(np.where(good,matched,0.),APERTURE,mode='constant')
    metrics = {'without-base':frame_metrics(reference,reference,common,aperture_maps)}
    for variant in ('without-base-young','without-base-hii','without-base-young-hii'):
        metrics[variant] = frame_metrics(frame_for(variant),reference,common,None)
    seeds[seed] = {'budget':b,'f814w_metrics':metrics}

print(json.dumps({'capture_manifest_sha256':sha256((args.capture/'output-manifest.json').read_bytes()).hexdigest(),
                 'source_input_sha256':{str(Path(path).relative_to(root)):value for path,value in inputs.items()},
                 'analysis':{'arm_distance_max_arcsec':6.,'side_distance_arcsec':[12.,20.],
                             'band':'hst.acs.f814w','analysis_gaussian_fwhm_arcsec':PSF,
                             'compact_detector_broad_fwhm_arcsec':6.,'cuts':CUTS,'strata':STRATA},
                 'seeds':seeds},indent=2,allow_nan=False))
