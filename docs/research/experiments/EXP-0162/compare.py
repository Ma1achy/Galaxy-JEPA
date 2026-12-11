"""Attribute finite point-source transmission errors with an isolated CPU atlas."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'source'))
from gaussian_transport_reference import gaussian_ray_optical_depth

NX, NY, NZ = (96, 96, 30)
DIMS = np.array([NX, NY, NZ])
COARSE_EXTENT = np.array([4.6, 4.6, 1.65])
DEPTH_SIGMAS = (-1., 0., 1.)
GRID_PHASES = (0., .25, .5, .75)
ANALYTIC_TOL = 2e-11
DENSE_STEPS = (8192, 16384)
ARCHIVE_SHA = 'c303b1b70cbccda1f8fb297ee0bde535213fd73ce31f0180960fcaa5011213d5'
HYBRID_SHA = '917207445299b540228d3e88a7b570e46ffb466bb975eae13db318c5da4e3f74'
CASE_NAMES = ('local-fine-only', 'broad-with-thin')
SIGMA_FLOOR = .008

def load_archive(file_name, expected):
    payload = (HERE / file_name).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == expected
    return json.loads(payload)

def smooth(lo, hi, x):
    t = np.clip((x - lo) / (hi - lo), 0., 1.)
    return t * t * (3. - 2. * t)

def fields(row, translation):
    return {
        'center': np.array(row['centre']) + translation,
        'axis': np.maximum(row['scale'], SIGMA_FLOOR),
        'rotation': Rotation.from_quat(row['quaternion']).as_matrix(),
        'tau': float(np.uint16(row['tauV0Bits']).view(np.float16)),
    }

def make_cascade(clouds, center, extent, fine_center, fine_extent, fine):
    vox = 2. * extent / DIMS
    coarse_vox = 2. * COARSE_EXTENT[0] / NX
    limit = np.array([3, 3, 2] if fine else [5, 5, 3])
    fixed = np.zeros(tuple(DIMS), dtype=np.int64)
    weights = []
    for c in clouds:
        c1_pos = np.max(np.abs((c['center'] - fine_center) / fine_extent))
        fine_weight_pos = float(1. - smooth(.76, .96, c1_pos))
        w_fine = float(1. - smooth(coarse_vox * .58, coarse_vox * 1.12, np.max(c['axis'])))
        apportioned = w_fine if fine else 1. - w_fine * fine_weight_pos
        tau = c['tau'] * apportioned
        weights.append({'routed_tau_v': tau, 'fine_position_taper': fine_weight_pos, 'fine_size_weight': w_fine})
        if tau <= 1e-4 or (fine and fine_weight_pos <= 1e-3):
            continue
        rel = (c['center'] - center) / extent
        if np.any(np.abs(rel) > [1.12, 1.12, 1.18]):
            continue
        axes = c['axis']
        eff = np.sqrt(axes**2 + (.55 * vox)**2)
        peak = .39894228 * tau * np.prod(axes) / (np.min(axes) * np.prod(eff))
        if peak <= 2e-4:
            continue
        radius = 2.25 * np.sqrt(c['rotation']**2 @ eff**2)
        middle = np.floor((.5 * rel + .5) * DIMS).astype(int)
        half = np.minimum(np.maximum(np.ceil(radius / vox).astype(int), 1), limit)
        lo = np.maximum(middle - half, 0)
        hi = np.minimum(middle + half + 1, DIMS)
        idx = [np.arange(a, b) for a, b in zip(lo, hi, strict=True)]
        indices = np.stack(np.meshgrid(*idx, indexing='ij'), axis=-1)
        world = center + (((indices + .5) / DIMS) * 2. - 1.) * extent
        local = ((world - c['center']) @ c['rotation']) / eff
        q2 = np.sum(local**2, axis=-1)
        payload = np.where(q2 < 5.5, peak * np.exp(-.5 * q2), 0.)
        q_fixed = np.clip(np.floor(payload * 4096. + .5), 0, 262144).astype(np.int64)
        fixed[np.ix_(*idx)] += q_fixed
    # Models the .x field resolved by resolve-ext-volume before sampler interpolation.
    volume = np.minimum(fixed / 4096., 48).astype(np.float16).astype(float)
    return volume, weights

def sample_cascade(volume, coords, center, extent, fine):
    mapped = (coords - center) / extent
    m = np.max(np.abs(mapped), axis=1)
    w = 1. - smooth(.76, .96, m) if fine else 1. - smooth(.88, 1., m)
    active = (w > 1e-3) if fine else (m < 1.)
    result = np.zeros(len(w))
    u = mapped[active] * .5 + .5
    uv = np.column_stack((np.clip(u[:, :2], .0053, .9947) * 96. - .5,
                          np.clip(u[:, 2], 0., 1.) * 29.))
    result[active] = map_coordinates(volume, uv.T, order=1, mode='nearest', prefilter=False) * w[active]
    return result

def finite_bounds(eye, ray, source_dist):
    nz = np.abs(ray) >= 1e-6
    signed = np.where(ray[nz] < 0, -1., 1.)
    inv = signed / np.maximum(np.abs(ray[nz]), 1e-6)
    r0 = (-COARSE_EXTENT[nz] - eye[nz]) * inv
    r1 = (COARSE_EXTENT[nz] - eye[nz]) * inv
    assert np.all(np.abs(eye[~nz]) < COARSE_EXTENT[~nz])
    return max(0., np.minimum(r0, r1).max()), min(source_dist, np.maximum(r0, r1).min())

def integrate_cloud(cloud, eye, ray, lo, hi):
    axis, rotation, center, tau = (cloud[k] for k in ('axis', 'rotation', 'center', 'tau'))
    peak = tau / (np.min(axis) * math.sqrt(2 * math.pi))
    result = float(gaussian_ray_optical_depth(eye, ray, center, axis, rotation, peak, lo, hi))
    def density(t):
        local = ((eye + t * ray - center) @ rotation) / axis
        return peak * math.exp(-.5 * (local @ local))
    quad_result = quad(density, lo, hi, epsabs=1e-12, epsrel=1e-12)[0]
    assert abs(result - quad_result) < ANALYTIC_TOL
    return result

def as_list(x):
    return [float(v) for v in x]

def evaluate(clouds, eye, direction, anchor, center, e1, k_ext, phase, fraction, section):
    zero = np.zeros(3)
    coarse, weights0 = make_cascade(clouds, zero, COARSE_EXTENT, center, e1, False)
    fine, weights1 = make_cascade(clouds, center, e1, center, e1, True)
    np.testing.assert_allclose(
        [a['routed_tau_v'] + b['routed_tau_v'] * a['fine_position_taper']
         for a, b in zip(weights0, weights1, strict=True)],
        [c['tau'] for c in clouds], atol=2e-15, rtol=0,
    )
    anchor_distance = float(np.dot(anchor - eye, direction))
    assert np.linalg.norm((anchor - eye) - anchor_distance * direction) < 1e-12
    feature = clouds[-1]
    characteristic = 1 / np.linalg.norm((direction @ feature['rotation']) / feature['axis'])
    result = []
    for step in DEPTH_SIGMAS:
        source_distance = anchor_distance + step * characteristic
        lo, hi = finite_bounds(eye, direction, source_distance)
        assert 0 <= lo < hi == source_distance
        target = [integrate_cloud(c, eye, direction, lo, hi) for c in clouds]
        # Idealised centre sort using the same density/reference column but all or none,
        # not the raster's spatial profile, packed projection, stopping or tie rules.
        full_lo, full_hi = finite_bounds(eye, direction, 100.)
        order = []
        for c in clouds:
            center_distance = float(np.dot(c['center'] - eye, direction))
            full_column = integrate_cloud(c, eye, direction, full_lo, full_hi)
            passed = center_distance < source_distance - 1e-12
            tied = abs(center_distance - source_distance) <= 1e-12
            order.append((full_column if passed else 0., full_column if passed or tied else 0.))
        def sampled(n):
            x = lo + (hi - lo) * (np.arange(n) + .5) / n
            coords = eye + x[:, None] * direction
            c0 = sample_cascade(coarse, coords, zero, COARSE_EXTENT, False)
            c1 = sample_cascade(fine, coords, center, e1, True)
            return np.stack((c0, c1), axis=1) * (hi - lo) / n
        f5 = sampled(5)
        dense_a, dense_b = (sampled(n).sum(axis=0) for n in DENSE_STEPS)
        assert np.abs(dense_b - dense_a).max() < 2e-6
        transmissions = {}
        for name, tau in [('analytic',sum(target)), ('atlas_dense',sum(dense_b)), ('atlas_5',sum(f5.ravel())),
                          ('centre_sort_point_first_at_tie',sum(x[0] for x in order)),
                          ('centre_sort_cloud_first_at_tie',sum(x[1] for x in order))]:
            transmissions[name] = as_list(np.exp(-np.minimum(tau * k_ext, 28.)))
        stop = hi
        result.append({
            'section': section, 'grid_phase_depth_cell': phase, 'eye_translation_depth_cell': fraction,
            'eye': as_list(eye), 'ray': as_list(direction), 'anchor': as_list(anchor), 'fine_center': as_list(center),
            'point_position': as_list(eye + stop * direction), 'point_depth_ray_sigma': step,
            'ray_bounds_hr': [lo, hi], 'feature_ray_sigma_hr': characteristic,
            'analytic_tau_v_by_cloud': target, 'centre_sort_tau_v_bounds_by_cloud': order,
            'atlas_dense_tau_v_coarse_fine': as_list(dense_b), 'atlas_8192_tau_v_coarse_fine': as_list(dense_a),
            'atlas_5_tau_v_coarse_fine_contributions': f5.tolist(),
            'routing_coarse_fine': [weights0, weights1],
            'transmission': transmissions,
        })
    return result

def main():
    original = load_archive('exp0026-atlas-control.json', ARCHIVE_SHA)
    hybrid = load_archive('exp0026-hybrid.json', HYBRID_SHA)
    original_cases = {n: [r for r in original['cases'] if r['scene'] == n] for n in CASE_NAMES}
    hybrid_cases = {n: [r for r in hybrid['cases'] if r['scene'] == n] for n in CASE_NAMES}
    for n in CASE_NAMES:
        assert len(original_cases[n]) == len(hybrid_cases[n]) == 14
        for a,b in zip(original_cases[n], hybrid_cases[n], strict=True):
            assert (a['view'], a['depth'], a['materials'], a['position']) == (b['view'], b['depth'], b['materials'], b['position'])
    k = np.array(original['kExt'])
    ref_obs = json.loads((HERE / 'exp0030-camera-spec.json').read_text())
    camera = next(x['camera'] for x in ref_obs['jobs'] if x['view_id'] == 's5_along_spiral_arm_plane')
    camera_rotation = Rotation.from_quat(camera['flyQuat']).as_matrix().astype(np.float32).astype(float)
    d_fly = -camera_rotation[2]
    d_fly /= np.linalg.norm(d_fly)
    eye_fly = np.array(camera['flyPos'])
    # Matches the perspective geometry of the 960x540 linear archive. Focal and base scale
    # change by the same resolution ratio relative to the native display camera.
    focal_px = .5 * 540. / np.tan(np.deg2rad(camera['fovYDeg'] / 2))
    base_px = camera['baseScale256'] * 540. / 256
    local_r = float(np.clip(3.2 / max(focal_px / max(.85 * base_px, 1.), 1.5), .016, 1.85))
    e1_fly = np.array([local_r, local_r, max(.58 * local_r, .012)])
    c1_fly = eye_fly + .85 * local_r * d_fly
    archive_rows = []
    decomp = []
    for n in CASE_NAMES:
        for archived, variant in zip(original_cases[n], hybrid_cases[n], strict=True):
            point = np.array(archived['position'])
            direction = -np.array(archived['towardObserver'], dtype=float)
            direction /= np.linalg.norm(direction)
            c = [fields(x, np.zeros(3)) for x in archived['materials']]
            d = 7.0
            eye = point - direction * d
            t_analytic = sum(integrate_cloud(x, eye, direction, 0., d) for x in c)
            archive_rows.append({'scene': n, 'view': archived['view'], 'depth': archived['depth'],
                                 'analytical_transmission': as_list(np.exp(-t_analytic * k)),
                                 'atlas_control_measured': as_list(np.array(archived['forward'])/archived['clear']),
                                 'hybrid_measured': as_list(np.array(variant['forward'])/variant['clear']),
                                 'atlas_control_order_delta': as_list((np.array(archived['forward'])-archived['reversed'])/archived['clear']),
                                 'hybrid_order_delta': as_list((np.array(variant['forward'])-variant['reversed'])/variant['clear'])})
    recs = {n: next(r['materials'] for r in original_cases[n] if r['depth'] == 0 and r['view'] == 'inclined') for n in CASE_NAMES}
    anchors = {n: np.array(next(r['position'] for r in original_cases[n] if r['depth'] == 0 and r['view'] == 'inclined')) for n in CASE_NAMES}
    # Keep archive variants literal. The additional broad-plus-fine case replaces the broad+thin
    # fixture's sheet with the actual fine cloud recentered on the unchanged ray target.
    broad_and_fine = [recs['broad-with-thin'][0], {**recs['local-fine-only'][0], 'centre': as_list(anchors['broad-with-thin'])}]
    anchors['broad-plus-fine-manufactured'] = anchors['broad-with-thin']
    recs['broad-plus-fine-manufactured'] = broad_and_fine
    voxel_z = float(2 * e1_fly[2] / NZ)
    for name, items in recs.items():
        c = [fields(x, c1_fly - anchors[name]) for x in items]
        for phase in GRID_PHASES:
            c1 = c1_fly + np.array([0., 0., phase * voxel_z])
            for fraction in (0., .5):
                eye = eye_fly + fraction * voxel_z * d_fly
                for row in evaluate(c, eye, d_fly, c1_fly, c1, e1_fly, k, phase, fraction, 'fly-axis'):
                    decomp.append({'scene': name, **row})
        # Exterior/orbit sample geometry reused as a direction control. Deliberately no claim
        # of replaying the archived GPU atlas: these use the actual current dual cascade math.
        out_ray = -np.array(next(r['towardObserver'] for r in original_cases['local-fine-only'] if r['view'] == 'inclined'))
        out_ray /= np.linalg.norm(out_ray)
        simple_center = np.zeros(3)
        c_orbit = [fields(x, -anchors[name]) for x in items]
        for row in evaluate(c_orbit, -out_ray, out_ray, simple_center, simple_center, np.array([1.85,1.85,1.073]),
                            k, 0., 0., 'archived-orbit-direction'):
            decomp.append({'scene': name, **row})
    # Crisp zero-opacity fixture follows the same atlas code and finite point geometry.
    test_cloud = {**fields(recs['local-fine-only'][0], c1_fly - anchors['local-fine-only']), 'tau': 0.}
    flat = evaluate([test_cloud], eye_fly, d_fly, c1_fly, c1_fly, e1_fly, k, 0., 0., 'zero-opacity')
    assert all(np.all(np.asarray(t) == 1.) for row in flat for t in row['transmission'].values())
    print(json.dumps({
        'head': (HERE / 'source-head.txt').read_text().strip(), 'archives': {
            'control_sha256': ARCHIVE_SHA, 'hybrid_sha256': HYBRID_SHA,
            'camera_spec_sha256': hashlib.sha256((HERE/'exp0030-camera-spec.json').read_bytes()).hexdigest()},
        'bands': original['bands'], 'k_ext': as_list(k), 'grid_interior_shape_each_cascade_xyz': DIMS.tolist(),
        'coarse_center': [0.,0.,0.], 'coarse_half_extents_hr': as_list(COARSE_EXTENT),
        'archived_along_arm_view': camera, 'fly_linear_resolution': [960, 540], 'fine_voxel_z_hr': voxel_z,
        'nominal_fly_fine_center_hr': as_list(c1_fly), 'fly_fine_half_extents_hr': as_list(e1_fly),
        'nominal_fly_central_forward': as_list(d_fly), 'literal_archive_cloud_inputs': recs,
        'dense_midpoint_step_counts': list(DENSE_STEPS), 'independent_analytic_and_quad_absolute_tolerance': ANALYTIC_TOL,
        'archive_recomputed_and_measured': archive_rows, 'rows': decomp, 'zero_controls': flat,
    }, indent=2, allow_nan=False))

if __name__ == '__main__':
    main()
