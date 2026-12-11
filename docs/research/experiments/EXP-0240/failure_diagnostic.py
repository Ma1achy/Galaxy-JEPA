"""Post-hoc audit of signal contrast for the completed EXP-0240 controls."""
import json

import numpy as np
from scipy.ndimage import map_coordinates

from subpixel import DEV, HELD, OUT, FieldSampler, generate


def main():
    comparisons = []
    for name, specs in (('development', DEV), ('reserved', HELD)):
        before = json.loads((OUT / f'{name}.json').read_text())
        for spec, record in zip(specs, before['results'], strict=True):
            case, seed, true, _, _ = spec
            if case == 'duplicate':
                continue
            image, geometry, labels, _ = generate(*spec)
            field = FieldSampler(image, geometry)
            fit = labels == 'fit'
            settings = []
            for loc, position in (('known_transform', true), ('winner', record['result_geometry']['winner_cubic'])):
                nodes = field.coordinates(np.atleast_2d(position), fit)
                gradients = map_coordinates(field.gradient, nodes, order=1, mode='constant', cval=np.nan)
                values = field.intensity(nodes, 3)
                settings.append({'position_source': loc, 'median_gradient': float(np.median(gradients)),
                                 'median_intensity': float(np.median(values)),
                                 'geometry_loss': float(field.geometry(position, fit, 3)[0])})
            comparisons.append({'stage': name, 'seed': seed, 'case': case, 'comparisons': settings,
                                'false_flat_minimum': bool(record['geometry_error_arcsec'] > .45 and
                                    settings[1]['median_gradient'] < .01 * settings[0]['median_gradient'])})
    (OUT / 'failure-diagnostic.json').write_text(json.dumps(comparisons, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
