"""Post-hoc sampling attribution restricted to four EXP-0236 DEV positives."""
import json

import numpy as np
from scipy.ndimage import map_coordinates

from stratified import OUT, DEVELOPMENT, analytic_case


def main():
    preexisting = json.loads((OUT / 'development.json').read_text())
    records = []
    for spec, score in zip(DEVELOPMENT[:4], preexisting['trials']['0.9'][:4]):
        case, seed, position, base, noise = spec
        image, ids, groups, coords, exact_levels = analytic_case(*spec)
        runs = []
        for shift_name, shift in (('exact_manufactured', position), ('nearest_grid_winner', score['result']['east_north_arcsec'])):
            xy = coords(np.asarray(shift))
            nodes = np.stack((xy[..., 1], xy[..., 0]))
            for order in (1, 3):
                samples = map_coordinates(image, nodes, order=order, mode='constant', cval=np.nan)
                residual = np.quantile(abs(samples - exact_levels[:, None]) / exact_levels[:, None], .75, axis=1)
                leader = int(np.argmax(residual))
                runs.append({'position_source': shift_name, 'interpolation_order': order,
                             'worst_relative_q75': float(residual[leader]),
                             'worst_curve': ids[leader], 'n_above_0_08': int(sum(residual > .08)),
                             'median_relative_q75': float(np.median(residual))})
        records.append({'case': case, 'seed': seed, 'sensitivity_only': runs})
    (OUT / 'sampling-diagnostic.json').write_text(json.dumps(records, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
