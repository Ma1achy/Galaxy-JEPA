"""Fixed-grid registration with worst-contour safeguards and fresh controls."""
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.ndimage import map_coordinates

from exp0232_solver import BASES, LEVELS, SHIFTS, PIXEL, NPOINTS, PIXEL_BOUNDS, LABELS, digest

OUT = Path(__file__).resolve().parent
QUANTILES = (0.9, 0.75, 0.5)
PREREG_SHA = '7137736d21c9d6ce50cb8431bc4257bcd8e557c3077aecad1ed4cc9c80d64e4b'


def sample(image, grad, xy):
    points = np.stack((xy[..., 1], xy[..., 0]))
    values = map_coordinates(image, points, order=1, mode='constant', cval=np.nan)
    gradients = map_coordinates(grad, points, order=1, mode='constant', cval=np.nan)
    medians = np.median(values, axis=1)
    slots = np.argmin(abs(medians[None, :, None] - LEVELS[:, None, :]), axis=2)
    selected = np.take_along_axis(LEVELS[:, None, :], slots[..., None], axis=2)[..., 0]
    residual = abs(values[None, :, :] - selected[..., None])
    return selected, slots, residual, np.maximum(gradients, 1.5)


def closest_alternative(scores, allowed, winner):
    indexes = np.argwhere(allowed & np.isfinite(scores))
    ranked = sorted((float(scores[i, j]), int(i), int(j)) for i, j in indexes)
    return [{'east_north_arcsec': SHIFTS[i].tolist(), 'base': float(BASES[j]),
             'score': score, 'gap': score - winner} for score, i, j in ranked[:8]]


def assignment_evidence(slots, errors):
    medians = np.empty((errors.shape[0], LEVELS.shape[1]))
    for k in range(LEVELS.shape[1]):
        present = slots == k
        indices = np.flatnonzero(present.any(axis=1))
        medians[:, k] = np.nan
        if len(indices):
            medians[indices, k] = np.nanmedian(np.where(present[indices], errors[indices], np.nan), axis=1)
    return 0.75 * np.max(errors, axis=1) + 0.25 * np.nanmedian(medians, axis=1)


def solve(image, shape_ids, labels, coordinate, q, pixel=PIXEL):
    groups = np.array(labels)
    fit = groups == 'fit'
    gradient = np.hypot(*np.gradient(image, pixel, pixel))
    scores = np.full((len(SHIFTS), len(BASES)), np.inf)
    for i, shift in enumerate(SHIFTS):
        _, slots, residual, denom = sample(image, gradient, coordinate(shift)[fit])
        if np.isfinite(residual).all() and np.isfinite(denom).all():
            errors = np.quantile(residual / denom, q, axis=2)
            scores[i] = assignment_evidence(slots, errors)
    if not np.isfinite(scores).any():
        return {'status': 'insufficient_training_support'}
    i, j = np.unravel_index(np.argmin(scores), scores.shape)
    score = float(scores[i, j])
    selected, _, residual, denom = sample(image, gradient, coordinate(SHIFTS[i]))
    levels = selected[j]
    valid = np.isfinite(residual[j]).all(axis=1) & np.isfinite(denom).all(axis=1)
    equivalence = ~(abs(selected[:, fit] - levels[fit]) > .01 * levels[fit]).any(axis=1)
    remote = np.linalg.norm(SHIFTS - SHIFTS[i], axis=1) >= .45
    alternatives = np.zeros_like(scores, dtype=bool)
    alternatives[i] = ~equivalence
    spatial = closest_alternative(scores, np.broadcast_to(remote[:, None], scores.shape), score)
    levels_rivals = closest_alternative(scores, alternatives, score)
    equivalent = np.flatnonzero(equivalence)
    radial_error = np.quantile(residual[j] / denom, q, axis=1)
    relative_error = np.quantile(residual[j] / levels[:, None], .75, axis=1)
    group_records = {}
    for group in LABELS:
        group_records[group] = []
        for level in np.unique(levels[groups == group]):
            in_level = (groups == group) & valid & (levels == level)
            if not in_level.any():
                continue
            group_records[group].append({'level': float(level), 'count': int(sum(in_level)),
                  'worst_radial_error': float(max(radial_error[in_level])),
                  'worst_relative_error': float(max(relative_error[in_level]))})
    criteria = {
        'finite_all_shapes': bool(valid.all()),
        'held_support': all(sum(groups == k) >= 5 for k in LABELS if k != 'fit'),
        'distinct_fit_levels': len(set(levels[fit])) >= 3,
        'grade_every_shape': bool(np.all(relative_error <= .08)),
        'held_radial_accuracy': bool(np.all(radial_error[~fit] <= .22)),
        'spatial_margin': bool(spatial and spatial[0]['gap'] + 1e-12 >= .08),
        'radiometric_margin': bool(levels_rivals and levels_rivals[0]['gap'] + 1e-12 >= .035),
    }
    return {
        'status': 'unique_compatible_assignments' if all(criteria.values()) else 'abstain',
        'east_north_arcsec': SHIFTS[i].tolist(),
        'base': float(BASES[j]), 'score': score, 'criteria': criteria,
        'equivalent_fit_bases': [float(BASES[k]) for k in equivalent],
        'held_distinguishes_fit_equivalence': [float(BASES[k]) for k in equivalent
             if (abs(selected[k, ~fit] - levels[~fit]) > .01 * levels[~fit]).any()],
        'spatial_alternatives': spatial, 'level_alternatives': levels_rivals,
        'partitions': group_records,
        'contours': [{'id': str(n), 'group': str(g), 'level': float(l), 'valid': bool(v),
              'radial_error': float(e) if v else None, 'relative_error': float(r) if v else None}
              for n, g, l, v, e, r in zip(shape_ids, groups, levels, valid, radial_error, relative_error)],
    }


def analytic_case(case, seed, position, base, noise):
    yy, xx = np.indices(PIXEL_BOUNDS, dtype=float)
    grid = np.stack((xx, yy), axis=-1)
    rng = np.random.default_rng(seed)
    image = np.zeros(PIXEL_BOUNDS)
    phase = 2 * np.pi * np.arange(1025) / 1024
    directions = np.column_stack((np.cos(phase), np.sin(phase)))
    points, ids, groups, truths = [], [], [], []
    for group, column in zip(LABELS, (210, 65, 356)):
        rungs = rng.permutation([1, 2, 2, 4, 4, 8, 8] if case != 'shared_levels' else [2, 2, 4, 4, 8, 8, 8])
        for i, rung in enumerate(rungs):
            center = np.array([column + rng.uniform(-4, 4), 19.4 + i * 29.8 + rng.uniform(-2.1, 2.1)])
            angle = rng.uniform(-np.pi, np.pi)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            axes = np.array([1., rng.uniform(.73, .95)]) * rng.uniform(1.35, 2.35)
            level = base * rung
            if case == 'wrong_family' and rung == 1 and group in ('fit', 'held_east'):
                level *= 1.36
            power = rng.uniform(4.6, 5.0) if i % 2 else None
            peak = level * rng.uniform(2.8, 4.3)
            radius = np.sqrt(np.power(peak / level, 1 / power) - 1) if power else np.sqrt(2 * np.log(peak / level))
            if power:
                axes *= 2.75
            offsets = ((-3.8, 0.), (3.8, 0.)) if case == 'duplicate' else (position,)
            for offset in offsets:
                distance = np.square((grid - center - np.asarray(offset) / PIXEL) @ rotation / axes).sum(axis=-1)
                profile = np.power(1 + distance, -power) if power else np.exp(-.5 * distance)
                image += peak * profile
            curve = radius * directions * axes
            if case == 'geometry_null' or (case == 'minority_geometry_null' and rung == 1 and group == 'held_east'):
                curve *= [1.45, .68]
            curve = curve @ rotation.T
            arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
            sample_at = arclength[-1] * np.arange(NPOINTS) / NPOINTS
            points.append(center + np.column_stack([np.interp(sample_at, arclength, curve[:, k]) for k in (0, 1)]))
            ids.append(f'{group}-{i}')
            groups.append(group)
            truths.append(level)
    image += rng.normal(0, noise, image.shape)
    points = np.array(points)
    return image, ids, groups, lambda shift: points + np.asarray(shift) / PIXEL, np.array(truths)


DEVELOPMENT = (
    ('clean', 2601, (1.63, -.061), 12.5, 0.),
    ('winged_noise', 2602, (-.92, .083), 15.625, .35),
    ('grid_edge', 2603, (4.77, -.149), 12.5, 0.),
    ('shared_levels', 2604, (-1.31, 0.), 12.5, 0.),
    ('duplicate', 2605, (0., 0.), 12.5, 0.),
    ('wrong_family', 2606, (.65, .075), 12.5, 0.),
    ('geometry_null', 2607, (.6, -.075), 15.625, 0.),
    ('minority_geometry_null', 2608, (.84, .02), 15.625, .35),
)
RESERVED = (
    ('clean', 6111, (-1.44, .038), 15.625, 0.),
    ('winged_noise', 6112, (.92, -.083), 12.5, .35),
    ('winged_noise', 6113, (-.35, -.115), 15.625, .35),
    ('grid_edge', 6114, (-5.07, -.147), 12.5, 0.),
    ('shared_levels', 6115, (2.71, .015), 12.5, 0.),
    ('duplicate', 6116, (0., 0.), 12.5, 0.),
    ('duplicate', 6117, (0., 0.), 15.625, 0.),
    ('wrong_family', 6118, (-.92, -.075), 15.625, 0.),
    ('geometry_null', 6119, (-.52, .12), 12.5, 0.),
    ('minority_geometry_null', 6120, (.84, .02), 12.5, .35),
)


def evaluate(cases, q):
    records = []
    for spec in cases:
        name, seed, position, base, noise = spec
        image, ids, groups, coords, truth_levels = analytic_case(*spec)
        out = solve(image, ids, groups, coords, q)
        positive = name not in ('duplicate', 'wrong_family', 'geometry_null', 'minority_geometry_null')
        found = np.array([r['level'] for r in out['contours']])
        assigned = (abs(found - truth_levels) <= .01 * truth_levels).all()
        error = float(np.linalg.norm(np.array(out['east_north_arcsec']) - position)) if positive else None
        unique = out['status'] == 'unique_compatible_assignments'
        if positive:
            passed = unique and error <= .15 and assigned
            if name == 'shared_levels':
                passed = passed and len(out['equivalent_fit_bases']) >= 2
        else:
            passed = not unique
            if name == 'duplicate':
                passed = passed and not out['criteria']['spatial_margin']
            elif name in ('wrong_family', 'minority_geometry_null'):
                passed = passed and not (out['criteria']['grade_every_shape'] and out['criteria']['radiometric_margin'])
        records.append({'case': name, 'seed': seed, 'true_position': position, 'true_base': base,
                        'true_levels': truth_levels.tolist(), 'positive': positive,
                        'position_error': error, 'all_assignments_correct': bool(assigned),
                        'pass': bool(passed), 'result': out})
        print(q, name, seed, passed, error, out['base'], out['criteria'], flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('development', 'reserved'))
    args = parser.parse_args()
    assert digest(OUT / 'preregistration.md') == PREREG_SHA
    frozen = {'preregistration': PREREG_SHA, 'solver': digest(Path(__file__))}
    if args.stage == 'development':
        trials = {str(q): evaluate(DEVELOPMENT, q) for q in QUANTILES}
        selected = next((q for q in QUANTILES if all(row['pass'] for row in trials[str(q)])), None)
        result = {'hashes': frozen, 'selected_quantile': selected, 'trials': trials}
    else:
        development = json.loads((OUT / 'development.json').read_text())
        assert development['hashes'] == frozen
        selected = development['selected_quantile']
        if selected is None:
            raise SystemExit('No score qualified on development controls. Reserved cases remain unopened.')
        trials = evaluate(RESERVED, selected)
        result = {'hashes': frozen, 'selected_quantile': selected, 'qualifies_for_admitted_observation':
                  all(row['pass'] for row in trials), 'trials': trials}
    target = OUT / f'{args.stage}.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
