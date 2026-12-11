"""Produce the compact EXP-0162 summary from complete raw Python output."""
import json
from pathlib import Path
import sys
import numpy as np

report = json.loads(Path(sys.argv[1]).read_text())
scenes = list(dict.fromkeys(row['scene'] for row in report['rows']))
methods = ('analytic', 'atlas_dense', 'atlas_5', 'centre_sort_point_first_at_tie', 'centre_sort_cloud_first_at_tie')
comparisons = {
    'atlas_representation_abs': (1, 0),
    'five_sample_increment_abs': (2, 1),
    'combined_atlas_and_five_abs': (2, 0),
    'centre_sort_point_first_abs': (3, 0),
    'centre_sort_cloud_first_abs': (4, 0),
}
result = {
    'method_order': methods, 'band_order': report['bands'], 'n_rows': len(report['rows']),
    'max_abs_dense_tau_v_convergence': max(
        np.abs(np.array(row['atlas_dense_tau_v_coarse_fine']) - row['atlas_8192_tau_v_coarse_fine']).max()
        for row in report['rows']),
    'zero_controls_unity': all(v == 1. for row in report['zero_controls'] for v3 in row['transmission'].values() for v in v3),
    'scenes': {},
}
for name in scenes:
    rows = [r for r in report['rows'] if r['scene'] == name and r['section'] == 'fly-axis']
    values = np.array([[r['transmission'][method] for method in methods] for r in rows])
    scene = {'n_fly_rows': len(values), 'mae_per_band': {}, 'max_error_per_band': {}}
    for label, (i,j) in comparisons.items():
        delta = np.abs(values[:, i] - values[:, j])
        scene['mae_per_band'][label] = delta.mean(axis=0).tolist()
        scene['max_error_per_band'][label] = delta.max(axis=0).tolist()
    scene['fuv_depth_matrix'] = [
        {'point_depth_ray_sigma': item['point_depth_ray_sigma'], 'transmission': value[:, 0].tolist()}
        for item, value in zip(rows, values, strict=True)
        if item['eye_translation_depth_cell'] == item['grid_phase_depth_cell'] == 0.
    ]
    scene['max_sensitivity_abs_by_band'] = {}
    for method in ('analytic', 'atlas_dense', 'atlas_5'):
        fixed_eye = [r for r in rows if r['eye_translation_depth_cell'] == 0]
        ph = [[r['transmission'][method] for r in fixed_eye if r['point_depth_ray_sigma'] == depth]
              for depth in (-1.,0.,1.)]
        paired = {(r['grid_phase_depth_cell'], r['point_depth_ray_sigma'], r['eye_translation_depth_cell']):
                  np.asarray(r['transmission'][method]) for r in rows}
        shifts = [np.abs(paired[(phase,depth,.5)] - val)
                  for (phase,depth,eye), val in paired.items() if eye == 0.]
        scene['max_sensitivity_abs_by_band'][method] = {
            'grid_phase_fixed_eye': np.ptp(np.asarray(ph), axis=1).max(axis=0).tolist(),
            'translated_eye_fixed_grid': np.max(shifts, axis=0).tolist(),
        }
    result['scenes'][name] = scene
print(json.dumps(result, indent=2, allow_nan=False))
