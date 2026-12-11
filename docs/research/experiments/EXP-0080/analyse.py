"""Spatial diagnosis of a single-band raster transport intervention."""
from argparse import ArgumentParser
import importlib.util
import json
from pathlib import Path

import numpy as np

parser = ArgumentParser(description=__doc__)
parser.add_argument('capture', type=Path)
parser.add_argument('phase_scan', type=Path)
parser.add_argument('historical_control', type=Path)
parser.add_argument('--figure', type=Path)
args = parser.parse_args()
spec = importlib.util.spec_from_file_location('phase_scan', args.phase_scan)
phase = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase)
manifest = json.loads((args.capture / 'manifest.json').read_text())
size = manifest['side']
seeds = (7, 628, 941)
mapping = phase.synthetic_xy(phase.DISK_X, phase.DISK_Y, ((size - 1) / 2,) * 2, manifest['scenePixelArcsec'])

def read_planes(path):
    return np.fromfile(path, dtype='<f4').reshape(3, size, size).astype(np.float64)

def relative_l1(a, b):
    return float(np.abs(a - b).sum(dtype=np.float64) / a.sum(dtype=np.float64))

def morphology(plane):
    filtered, mask = phase.analysis_image(plane, np.isfinite(plane), phase.FWHM, manifest['scenePixelArcsec'])
    values, support = phase.polar(filtered, mask, mapping)
    d = phase.measure(values, support, True)
    return {k: d[k] for k in ('local_m2_phase_slope_rad_per_ln_radius_q10_q50_q90',
                              'cross_validated_main_run', 'candidate_sector_aligned_radial_ridges')}

rows = []
for seed in seeds:
    c, p = [read_planes(args.capture / label / f'{seed}.f32') for label in ('control', 'probe')]
    old = read_planes(args.historical_control / f'{seed}.f32')
    assert np.array_equal(c[0], c[1]) and np.array_equal(c[0], c[2])
    assert np.array_equal(p[0], p[2])
    active = c[1]
    rows.append({
        'seed': seed,
        'control_triplicate_bitwise_equal': True,
        'probe_unmodified_pair_bitwise_equal': True,
        'control_vs_archived_mixed_channel_F814W_relative_l1': relative_l1(active, old[2]),
        'probe_companion_relative_l1': relative_l1(active, p[0]),
        'transport_ablation_relative_integrated_flux_delta': float(p[1].sum()/active.sum()-1),
        'transport_ablation_relative_l1': relative_l1(active, p[1]),
        'control_morphology': morphology(active),
        'transport_ablation_morphology': morphology(p[1]),
    })

if args.figure:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(seeds), 3, figsize=(9, 9))
    for i, seed in enumerate(seeds):
        c, p = [read_planes(args.capture / label / f'{seed}.f32') for label in ('control', 'probe')]
        active = c[1]
        white = np.quantile(active[active > 0], 0.995)
        for j, (image, label) in enumerate(((active,'Control'),(p[1],'Raster extinction disabled'),
                                             (p[1]-active,'Transport difference'))):
            ax = axes[i, j]
            if j < 2:
                ax.imshow(np.arcsinh(image / (0.02 * white)), cmap='gray', vmin=0, vmax=np.arcsinh(50), origin='lower')
            else:
                q = .22 * white
                ax.imshow(image, cmap='coolwarm', vmin=-q, vmax=q, origin='lower')
            ax.set_title(f'{seed} · {label}', fontsize=9)
            ax.axis('off')
    fig.tight_layout()
    fig.savefig(args.figure, dpi=140)
print(json.dumps({'validation':rows,'capture_manifest':manifest},indent=2,allow_nan=False))
