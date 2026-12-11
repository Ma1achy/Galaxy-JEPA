"""Independent manufactured geometry and radiometric identification controls."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import minimize

from search_grid import SHIFTS, LEVELS, BASES, LABELS, NPOINTS, PIXEL, PIXEL_BOUNDS, digest

OUT = Path(__file__).resolve().parent
PREREG = '78cbdc1e4e3208b075a2df52c96cd33ba60b33562bc46c81075d826074201aba'


def generate(case, seed, offset, base, noise):
    yy, xx = np.indices(PIXEL_BOUNDS, dtype=float)
    rng = np.random.default_rng(seed)
    field = np.zeros(PIXEL_BOUNDS)
    phi = np.linspace(0, 2 * np.pi, num=1025)
    ring = np.column_stack((np.cos(phi), np.sin(phi)))
    labels, contours, truth = [], [], []
    for label, column in zip(LABELS, (199.7, 79.4, 343.2)):
        rungs = [2, 2, 4, 4, 8, 8] if case == 'shared_rungs' else [1, 2, 2, 4, 4, 8]
        for i, rung in enumerate(rng.permutation(rungs)):
            center = np.array([column + rng.uniform(-3.5, 3.5), 20. + 34.2 * i + rng.uniform(-2.1, 2.1)])
            angle = rng.uniform(0, 2 * np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            wing = i % 2 == 1
            beta = rng.uniform(4.4, 5.5) if wing else rng.uniform(.88, 1.12)
            axes = rng.uniform(1.7, 2.9) * np.array([1., rng.uniform(.72, .95)])
            level = base * rung
            if rung == 1 and ((case == 'wrong_rung' and label in ('fit', 'held_west')) or
                              (case == 'held_only_wrong' and label == 'held_east')):
                level *= 1.36
            peak = level * rng.uniform(2.1, 3.6)
            radius = np.sqrt((peak / level) ** (1 / beta) - 1) if wing else np.log(peak / level) ** (.5 / beta)
            if wing:
                axes *= 2.25
            offsets = ((-4.1, .075), (4.1, .075)) if case == 'duplicate' else (offset,)
            for displacement in offsets:
                x = xx - center[0] - displacement[0] / PIXEL
                y = yy - center[1] - displacement[1] / PIXEL
                r2 = np.square((x * rotation[0, 0] + y * rotation[1, 0]) / axes[0])
                r2 += np.square((x * rotation[0, 1] + y * rotation[1, 1]) / axes[1])
                profile = (1 + r2) ** -beta if wing else np.exp(-(r2 ** beta))
                field += peak * profile
            outline = radius * (ring * axes) @ rotation.T
            arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(outline, axis=0), axis=1))]
            sample_at = arclength[-1] * np.arange(NPOINTS) / NPOINTS
            contours.append(center + np.column_stack([np.interp(sample_at, arclength, outline[:, k]) for k in range(2)]))
            labels.append(label)
            truth.append(level)
    field += rng.normal(0., noise, field.shape)
    return field, np.array(contours), np.array(labels), np.array(truth)


class FieldSampler:
    def __init__(self, image, contours):
        self.image = image
        self.spline = spline_filter(image, order=3)
        self.gradient = np.hypot(*np.gradient(image, PIXEL, PIXEL))
        self.xy = contours

    def coordinates(self, shifts, selected):
        return np.moveaxis(self.xy[selected][None, ..., ::-1] + shifts[:, None, None, ::-1] / PIXEL, -1, 0)

    def intensity(self, nodes, order):
        image = self.spline if order == 3 else self.image
        return map_coordinates(image, nodes, order=order, cval=np.nan, mode='constant', prefilter=False)

    def geometry(self, shifts, fit, order):
        nodes = self.coordinates(np.atleast_2d(shifts), fit)
        values = self.intensity(nodes, order)
        grad = map_coordinates(self.gradient, nodes, order=1, cval=np.nan, mode='constant', prefilter=False)
        centered = values - np.median(values, axis=-1, keepdims=True)
        return np.quantile(abs(centered) / np.maximum(grad, 1.5), .75, axis=-1).mean(axis=-1)


def estimate(sampler, fit):
    lower, upper = SHIFTS.min(axis=0), SHIFTS.max(axis=0)
    coarse = {}
    modes = {}
    for order in (3, 1):
        coarse[order] = sampler.geometry(SHIFTS, fit, order)
        seeds = []
        for i in np.argsort(coarse[order], kind='stable'):
            if all(np.linalg.norm(SHIFTS[i] - seed) >= .3 for seed in seeds):
                seeds.append(SHIFTS[i])
            if len(seeds) == 5:
                break
        modes[order] = []
        for seed in seeds:
            bounds = list(zip(np.maximum(seed - .13, lower), np.minimum(seed + .13, upper)))
            result = minimize(lambda shift: sampler.geometry(shift, fit, order).item(), seed,
                              bounds=bounds, method='Powell', options={'xtol': 1e-5, 'ftol': 1e-8})
            assert result.success and np.isfinite(result.fun)
            modes[order].append((float(result.fun), result.x.tolist()))
        modes[order].sort(key=lambda row: row[0])
    winner = np.array(modes[3][0][1])
    local_steps = np.arange(-12, 13) * .01
    local = winner + np.stack(np.meshgrid(local_steps, local_steps), axis=-1).reshape(-1, 2)
    local = local[np.all((local >= lower) & (local <= upper), axis=1)]
    local = np.concatenate((local, [modes[3][0][1], modes[1][0][1]]))
    acceptable = np.zeros(len(local), bool)
    remote = np.linalg.norm(SHIFTS - winner, axis=1) >= .45
    gaps = {}
    for order in (3, 1):
        best_order_score = modes[order][0][0]
        scores = sampler.geometry(local, fit, order)
        acceptable |= scores - best_order_score <= .01
        others = [score for score, position in modes[order] if np.linalg.norm(position - winner) >= .45]
        gaps[order] = float(min(coarse[order][remote].min(), *others) - best_order_score) if others else float(coarse[order][remote].min() - best_order_score)
    points = local[acceptable]
    bbox = np.stack((np.maximum(points.min(axis=0) - .005, lower), np.minimum(points.max(axis=0) + .005, upper)))
    remote_clear = all(gap > .035 for gap in gaps.values())
    width_ok = bool((np.ptp(bbox, axis=0) <= .24).all())
    report = {'coarse_cubic': SHIFTS[np.argmin(coarse[3])].tolist(), 'winner_cubic': winner.tolist(),
              'winner_bilinear': modes[1][0][1], 'bbox': bbox.tolist(), 'local_support_points': len(points),
              'spatial_gaps': gaps, 'refined_modes': modes,
              'status': 'compatible_geometry' if remote_clear and width_ok else 'geometry_abstain'}
    return report, points


def identify(sampler, nominal, support, labels):
    points = sampler.coordinates(support, slice(None))
    medians = np.concatenate([np.median(sampler.intensity(points, order), axis=-1) for order in (3, 1)])
    best = np.median(sampler.intensity(sampler.coordinates(np.atleast_2d(nominal), slice(None)), 3), axis=-1)[0]
    margin = .3 + .01 * abs(best)
    low, high = medians.min(axis=0) - margin, medians.max(axis=0) + margin
    matches = (LEVELS[:, None, :] >= low[None, :, None]) & (LEVELS[:, None, :] <= high[None, :, None])
    feasible = [(float(BASES[i]), LEVELS[i, np.argmax(row, axis=1)].tolist(), bool((row.sum(axis=1) > 1).any()))
                for i, row in enumerate(matches) if row.any(axis=1).all()]
    fit = labels == 'fit'
    fit_only = BASES[matches[:, fit].any(axis=2).all(axis=1)]
    if not feasible:
        status = 'no_feasible_ladder'
    elif any(multiple for _, _, multiple in feasible) or any(
            (abs(np.asarray(assign) - feasible[0][1]) > .01 * np.asarray(feasible[0][1])).any()
            for _, assign, _ in feasible):
        status = 'ambiguous_assignments'
    else:
        status = 'unique_compatible_assignment'
    return {'status': status, 'feasible_bases_fit': fit_only.tolist(), 'feasible_assignments_all': feasible,
            'intensity_envelopes': np.stack((low, high), axis=1).tolist(), 'levels_at_winner': best.tolist(),
            'ambiguity_width_K_km_s_max': float(max(high - low)), 'single_order_displacement_K_km_s':
                float(max(abs(np.median(sampler.intensity(sampler.coordinates(np.atleast_2d(nominal), slice(None)), 1), axis=-1)[0] - best)))}


DEV = (
    ('clean', 24001, (1.27, -.036), 12.5, 0.),
    ('noise', 24002, (-1.83, .091), 12.5, .28),
    ('edge', 24003, (-4.99, -.143), 15.625, 0.),
    ('shared_rungs', 24004, (2.12, -.077), 12.5, 0.),
    ('duplicate', 24005, (0., 0.), 12.5, 0.),
    ('near_ladder', 24006, (1.65, -.088), 15.8125, 0.),
    ('wrong_rung', 24007, (-.38, .034), 12.5, .12),
    ('held_only_wrong', 24008, (.94, -.089), 12.5, 0.),
)
HELD = (
    ('clean', 24021, (.16, .032), 12.5, 0.),
    ('noise', 24022, (-1.67, -.134), 12.5, .24),
    ('noise', 24023, (-.35, .121), 15.625, .42),
    ('edge', 24024, (-5.061, -.142), 12.5, .08),
    ('shared_rungs', 24025, (2.39, .03), 12.5, .12),
    ('duplicate', 24026, (0., 0.), 12.5, 0.),
    ('duplicate', 24027, (0., 0.), 15.625, .12),
    ('near_ladder', 24028, (1.24, -.02), 15.8125, 0.),
    ('wrong_rung', 24029, (-.27, .129), 15.625, .17),
    ('held_only_wrong', 24030, (.57, .101), 12.5, .1),
)


def evaluate(scenarios):
    output = []
    for case, seed, true_offset, base, noise in scenarios:
        image, points, labels, truth = generate(case, seed, true_offset, base, noise)
        sampler = FieldSampler(image, points)
        extent = sampler.coordinates(SHIFTS, slice(None))
        assert (extent.min(axis=(1, 2, 3)) >= 0).all() and (extent.max(axis=(1, 2, 3)) <= np.array(image.shape) - 1).all()
        geom, support = estimate(sampler, labels == 'fit')
        winner = np.array(geom['winner_cubic'])
        best = geom['status'] == 'compatible_geometry'
        e = float(np.linalg.norm(winner - true_offset)) if case != 'duplicate' else None
        coarse_error = float(np.linalg.norm(np.asarray(geom['coarse_cubic']) - true_offset)) if e is not None else None
        inside = bool(((np.asarray(true_offset) >= geom['bbox'][0]) & (np.asarray(true_offset) <= geom['bbox'][1])).all()) if e is not None else None
        geo_pass = best and e <= .04 and inside if e is not None else not best
        levels = identify(sampler, winner, support, labels) if best else {'status': 'not_evaluated_geometry'}
        unique = levels['status'] == 'unique_compatible_assignment'
        positive = case not in ('duplicate', 'near_ladder', 'wrong_rung', 'held_only_wrong')
        true_inside = any((abs(np.asarray(ladder) - truth) <= .01 * truth).all() for _, ladder, _ in levels.get('feasible_assignments_all', []))
        level_pass = unique and true_inside if positive else not unique
        if case == 'shared_rungs':
            level_pass &= len(levels.get('feasible_assignments_all', [])) >= 2
        row = {'case': case, 'seed': seed, 'truth_offset': true_offset, 'truth_levels': truth.tolist(),
               'groups': labels.tolist(), 'positive_levels': positive, 'geometry_error_arcsec': e,
               'coarse_error_arcsec': coarse_error, 'truth_inside_geometry_bounds': inside,
               'result_geometry': geom, 'result_levels': levels, 'geometry_pass': geo_pass,
               'level_pass': bool(level_pass), 'true_level_assignment_feasible': bool(true_inside)}
        output.append(row)
        print(case, seed, geo_pass, e, inside, levels['status'], level_pass, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('development', 'reserved'))
    args = parser.parse_args()
    assert digest(OUT / 'protocol.md') == PREREG
    hashes = {'protocol': PREREG, 'solver': digest(Path(__file__)), 'search_grid': digest(OUT / 'search_grid.py')}
    if args.stage == 'reserved':
        before = json.loads((OUT / 'development.json').read_text())
        assert before['hashes'] == hashes
    results = evaluate(DEV if args.stage == 'development' else HELD)
    qualifies = all(row['geometry_pass'] and row['level_pass'] for row in results)
    saved = {'hashes': hashes, 'stage': args.stage, 'stage_passes': qualifies, 'results': results}
    (OUT / f'{args.stage}.json').write_text(json.dumps(saved, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
