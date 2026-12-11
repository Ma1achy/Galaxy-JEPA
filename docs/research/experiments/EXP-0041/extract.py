"""Synthetic Field D peak-selection sensitivity. Requires numpy, scipy, astropy."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from astropy.coordinates import SkyCoord
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import find_objects, label, maximum_filter, maximum_position


DISTANCE_PC = 1_880_000.0
PC_PER_ARCSEC = DISTANCE_PC / 206264.806247
HR_PC = 1390.0 * (DISTANCE_PC / 1_900_000.0)
ARCSEC_PER_HR = HR_PC / PC_PER_ARCSEC
INC = np.deg2rad(39.8)
PA = np.deg2rad(114.3)
R_AP = 25.0
PIXEL = 0.20
POST_SMOOTHING = 1.25 * PIXEL
POST_SIGMA = np.hypot(POST_SMOOTHING, PIXEL/np.sqrt(12))
FWHMS = (0.60, 0.80, 1.20)
THRESHOLD_RATIOS = (0.03, 0.10, 0.30)
PHASES = (-0.38, -0.18, 0.00, 0.18, 0.38)
N = 341
GRID = (np.arange(N) - N // 2) * PIXEL
Y_GRID, X_GRID = np.meshgrid(GRID, GRID, indexing='ij')
INSIDE = np.hypot(X_GRID, Y_GRID) <= R_AP
COVERAGE = np.hypot(X_GRID, Y_GRID) <= 30.0
ROTATE_SKY = np.array([[np.sin(PA), np.cos(PA)], [np.cos(PA), -np.sin(PA)]])
DISK_TO_MAJOR_MINOR = np.array([[1, 0, 0], [0, np.cos(INC), np.sin(INC)]])
DISK_TO_SKY = ARCSEC_PER_HR * (ROTATE_SKY @ DISK_TO_MAJOR_MINOR)
galaxy = SkyCoord(13.7228, -37.6844, unit='deg', frame='fk5', equinox='J2000')
field = SkyCoord(13.654650, -37.681180, unit='deg', frame='fk5', equinox='J2000')
actual_offset = np.array([a.arcsec for a in galaxy.spherical_offsets_to(field)])
field_disk = (ROTATE_SKY.T @ actual_offset) / (ARCSEC_PER_HR * np.array([1, np.cos(INC)]))
FIELD_R = np.linalg.norm(field_disk)
FIELD_PHI = np.arctan2(field_disk[1], field_disk[0])
FIELD_SAMPLING_REACH = np.sqrt(2) * 30.0 / (ARCSEC_PER_HR * np.cos(INC))


def wrap(phi):
    return (phi + np.pi) % (2*np.pi) - np.pi


def statistics(points, beam_floor):
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    result = {'n': len(p), 'median_nn_arcsec': None, 'median_nn_deprojected_pc': None, 'n_uncensored_above_beam_floor': 0,
              'uncensored_above_beam_floor_median_nn_arcsec': None}
    if len(p) < 2:
        return result
    distance = cKDTree(p).query(p, k=2)[0][:, 1]
    result['median_nn_arcsec'] = float(np.median(distance))
    disk_pc = (p @ ROTATE_SKY) * PC_PER_ARCSEC / np.array([1., np.cos(INC)])
    result['median_nn_deprojected_pc'] = float(np.median(cKDTree(disk_pc).query(disk_pc, k=2)[0][:,1]))
    use = (distance < R_AP - np.linalg.norm(p, axis=1)) & (distance >= beam_floor)
    result['n_uncensored_above_beam_floor'] = int(np.count_nonzero(use))
    if use.any():
        result['uncensored_above_beam_floor_median_nn_arcsec'] = float(np.median(distance[use]))
    return result


def covariance_in_sky(covariances, rotation):
    projection = DISK_TO_SKY @ rotation
    return projection @ covariances @ projection.T


def broaden(cov, fwhm):
    variance = (fwhm / np.sqrt(8*np.log(2)))**2 + POST_SIGMA**2
    return cov + np.eye(2) * variance


def image_patch(pos, cov, flux):
    image = np.zeros((N, N))
    for (x,y), c, f in zip(pos, cov, flux, strict=True):
        if f <= 0:
            continue
        # Conservative rectangular support extending five marginal sigmas.
        rx, ry = 5 * np.sqrt(np.diag(c))
        left, right = np.searchsorted(GRID, [x-rx,x+rx])
        top, bottom = np.searchsorted(GRID, [y-ry,y+ry])
        if left >= right or top >= bottom:
            continue
        dx, dy = (GRID[left:right]-x)[None, :], (GRID[top:bottom]-y)[:, None]
        precision = np.linalg.inv(c)
        md2 = precision[0,0]*dx**2 + 2*precision[0,1]*dx*dy + precision[1,1]*dy**2
        image[top:bottom, left:right] += (f / (2*np.pi*np.sqrt(np.linalg.det(c)))) * np.exp(-0.5*md2)
    return image


def detect(image, threshold, fwhm):
    mask = (image >= threshold) & COVERAGE
    connected, _ = label(mask)
    area = np.bincount(connected.ravel())
    groups = np.flatnonzero(area[1:] >= 10) + 1
    if len(groups) == 0:
        return {'connected_islands': np.empty((0,2)), 'local_peaks': np.empty((0,2))}
    largest = np.array(maximum_position(image, connected, groups))

    # Split-permitting bracket. Use positive local maxima separated by the
    # effective beam and assign each island pixel to its nearest kept peak.
    local = mask & (maximum_filter(image, size=3, mode='constant') == image)
    separate = []
    min_sep_px2 = (fwhm / PIXEL)**2
    bounding = find_objects(connected)
    for group in groups:
        sy, sx = bounding[group-1]
        region = connected[sy, sx] == group
        peaks = np.argwhere(local[sy, sx] & region)
        if len(peaks) == 0:
            continue
        score = image[sy, sx][tuple(peaks.T)]
        kept = []
        for peak in peaks[np.argsort(-score, kind='stable')]:
            if all(np.sum((peak-other)**2) >= min_sep_px2 for other in kept):
                kept.append(peak)
        kept = np.array(kept)
        pixels = np.argwhere(region)
        _, inds = cKDTree(kept).query(pixels)
        good = np.bincount(inds, minlength=len(kept)) >= 10
        separate.extend((kept[good] + [sy.start, sx.start]).tolist())

    def to_sky(peaks):
        peaks = np.array(peaks, dtype=np.int32).reshape(-1,2)
        chosen = peaks[INSIDE[tuple(peaks.T)]]
        return np.column_stack((GRID[chosen[:,1]], GRID[chosen[:,0]]))

    return {'connected_islands': to_sky(largest), 'local_peaks': to_sky(separate)}


def conditioning_null(positions, covariances, curve, rng):
    r = np.hypot(positions[:,0], positions[:,1])
    theta = np.arctan2(positions[:,1], positions[:,0])
    centre = np.array([np.interp(r, t[:,0], t[:,1]) for t in curve]).T
    residual = wrap(theta[:, None] - centre)
    arm = np.argmin(np.abs(residual), axis=1)
    residual = residual[np.arange(len(r)), arm]
    limits = np.linspace(FIELD_R-FIELD_SAMPLING_REACH, FIELD_R+FIELD_SAMPLING_REACH, 5)
    band = np.searchsorted(limits, r, side='right') - 1
    new_r, new_theta = r.copy(), theta.copy()
    for j in range(len(limits)-1):
        for k in range(curve.shape[0]):
            indices = np.flatnonzero((band == j) & (arm == k))
            new_r[indices] = np.sqrt(rng.uniform(limits[j]**2, limits[j+1]**2, len(indices)))
            t = curve[k]
            new_theta[indices] = np.interp(new_r[indices], t[:,0], t[:,1]) + rng.choice(residual[indices], len(indices))
    source_rotation = Rotation.from_euler('z', wrap(new_theta-theta)[:, None]).as_matrix()
    moved = np.column_stack((new_r*np.cos(new_theta), new_r*np.sin(new_theta), positions[:,2]))
    return moved, source_rotation @ covariances @ np.swapaxes(source_rotation, 1, 2)


def ratio_summary(fields):
    groups = {}
    for f in fields:
        for result in f['extractions']:
            for targeting, included in [('all_phases', True), ('synthetic_bright_avoidance', f['bright_avoidance_pass'])]:
                if included:
                    key = '|'.join((f['population'], targeting, str(result['psf_fwhm_arcsec']), str(result['peak_threshold_ratio']), result['extractor']))
                    groups.setdefault(key, []).append((f, result))
    def r(a):
        a = [v for v in a if v is not None]
        return [float(np.min(a)),float(np.median(a)),float(np.max(a))] if a else None
    return {k: {'n_fields': len(v),
        'truth_count_min_median_max': r([f['intrinsic_centres']['n'] for f,_ in v]),
        'peak_count_min_median_max': r([s['n'] for _,s in v]),
        'count_nonempty_or_ge_2': [sum(s['n'] > 0 for _,s in v),sum(s['n'] >= 2 for _,s in v)],
        'nonmissing_peak_nn_min_median_max_arcsec': r([s['median_nn_arcsec'] for _,s in v]),
        'nonmissing_peak_nn_min_median_max_deprojected_pc': r([s['median_nn_deprojected_pc'] for _,s in v]),
        'uncensored_above_beam_floor_count_min_median_max': r([s['n_uncensored_above_beam_floor'] for _,s in v]),
        } for k,v in groups.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('centroids', type=Path)
    parser.add_argument('--no-null', action='store_true')
    args = parser.parse_args()
    opener = gzip.open if args.centroids.suffix == '.gz' else open
    with opener(args.centroids, 'rt') as f:
        scenes = [json.loads(l) for l in f]
    batches = []
    reference_peaks = []
    for scene in scenes:
        hii = [row for row in scene['rows'] if row['kind'] == 'hii']
        flux = np.array([row['nebularF657N'] for row in hii])
        position = np.array([[row['x'],row['y'],row['z']] for row in hii])
        sigmas = np.array([row['sigmas'] for row in hii])
        basis = Rotation.from_quat(np.array([row['q'] for row in hii])).as_matrix()
        cov = (basis * sigmas[:,None,:]**2) @ np.swapaxes(basis, 1, 2)
        use = abs(np.linalg.norm(position[:,:2], axis=1)-FIELD_R) <= FIELD_SAMPLING_REACH
        nonzero = use & (flux>0)
        reference_peaks.extend((flux[nonzero] / (2*np.pi*np.sqrt(np.linalg.det(broaden(covariance_in_sky(cov[nonzero], np.eye(3)), .8))))).tolist())
        batches.append((scene['seed'], np.array(scene['armSamples']), position, cov, flux, float(np.quantile(flux[nonzero], .90))))
    threshold_ref = np.median(reference_peaks)
    fields = []
    for seed, curves, original_pos, original_cov, flux, bright_limit in batches:
        rng = np.random.default_rng(seed)
        populations = [('baseline_centroids', original_pos, original_cov)]
        if not args.no_null:
            populations.append(('one_spine_conditioned_realization', *conditioning_null(original_pos, original_cov, curves, rng)))
        for name, positions, cov in populations:
            for arm, curve in enumerate(curves):
                for delta in PHASES:
                    phi = np.interp(FIELD_R, curve[:,0], curve[:,1]) + delta
                    rot = Rotation.from_euler('z', FIELD_PHI-phi).as_matrix()
                    projected = positions @ (DISK_TO_SKY @ rot).T - actual_offset
                    projected_cov = covariance_in_sky(cov, rot)
                    in_circle = np.linalg.norm(projected, axis=1) <= R_AP
                    in_square = np.max(abs(projected), axis=1) <= 30.0
                    bright_count = np.count_nonzero((flux >= bright_limit) & in_square)
                    row = {'seed': seed, 'population': name, 'arm': arm, 'phase_offset_rad': delta,
                           'synthetic_bright_count_in_nominal_field': int(bright_count), 'bright_avoidance_pass': bool(bright_count == 0),
                           'intrinsic_centres': statistics(projected[in_circle], 0), 'extractions': []}
                    for fwhm in FWHMS:
                        image = image_patch(projected, broaden(projected_cov, fwhm), flux)
                        effective = np.sqrt(fwhm**2 + (POST_SIGMA*np.sqrt(8*np.log(2)))**2)
                        for rr in THRESHOLD_RATIOS:
                            for method, peaks in detect(image, threshold_ref * rr, effective).items():
                                row['extractions'].append({'psf_fwhm_arcsec': fwhm, 'peak_threshold_ratio': rr,
                                                           'extractor': method, **statistics(peaks, 2.0*effective)})
                    fields.append(row)
    one = image_patch(np.array([[0,0]]), np.array([np.eye(2)]), [1.0]).sum() * PIXEL**2
    assert abs(one - 1.0) < 2e-6
    assert all(len(v)==0 for v in detect(np.zeros((N,N)),1.0,1.0).values())
    single = image_patch(np.array([[0.,0.]]), np.array([np.eye(2)]), [1.0])
    assert all(len(v)==1 and abs(v[0]).max()<1e-12 for v in detect(single, .001, 1.0).values())
    # Two overlapping positive Gaussians remain distinct under the split bracket.
    pair = image_patch(np.array([[-1.75,0.],[1.75,0.]]), np.array([np.eye(2)]*2), [1.0,1.0])
    assert {k: len(v) for k,v in detect(pair, .01, 1.0).items()} == {'connected_islands': 1, 'local_peaks': 2}
    print(json.dumps({'input_sha256': sha256(args.centroids.read_bytes()).hexdigest(),
        'distance_pc': DISTANCE_PC, 'hR_pc': HR_PC, 'arcsec_per_hR': ARCSEC_PER_HR,
        'field_radius_hR': FIELD_R, 'aperture_radius_arcsec': R_AP,
        'field_xy_hR': field_disk.tolist(), 'effective_psf_bracket_arcsec': [
            float(np.hypot(f,POST_SIGMA*np.sqrt(8*np.log(2)))) for f in FWHMS],
        'median_isolated_peak_reference': threshold_ref, 'phase_offsets_rad': PHASES,
        'single_gaussian_integral': float(one), 'summary': ratio_summary(fields),'fields': fields}, indent=2))


if __name__ == '__main__':
    main()
