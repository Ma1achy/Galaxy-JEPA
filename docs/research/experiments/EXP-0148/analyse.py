"""Verify signed H II decomposition in matched two-band Rosse rasters."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

root = Path(__file__).resolve().parent
parent = Path(sys.argv[1])
cases = [
    ('F814W', parent, 'hst.acs.f814w'),
    ('F657N', root, 'hst.wfc3.f657n'),
]
manifests = {band: json.loads((directory/'manifest.json').read_text()) for band, directory, _ in cases}
for key in ('side', 'camera', 'sceneArcsecPerHr', 'scenePixelArcsec'):
    assert manifests['F814W'][key] == manifests['F657N'][key]


def read(band, directory, variant, seed):
    m = manifests[band]
    raw = (directory/variant/f'{seed}.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == m['captures'][variant][seed]
    a = np.frombuffer(raw, dtype='<f4').reshape(3, m['side'], m['side'])
    assert np.isfinite(a).all()
    return a


results = {}
for seed in ('7', '628', '941'):
    report = {}
    negative = {}
    for band, directory, identifier in cases:
        assert manifests[band]['filters'] == [identifier] * 3
        stock = read(band, directory, 'control', seed)
        probe = read(band, directory, 'hii', seed)
        assert stock[0].tobytes() == stock[1].tobytes() == stock[2].tobytes()
        assert stock[0].tobytes() == probe[0].tobytes()
        total, direct, other = probe.astype(float)
        total_abs = np.abs(total).sum()
        negative[band] = direct < 0
        closure = np.abs(direct + other - total).sum() / total_abs
        assert closure <= 2e-6, closure
        report[band] = {
            'equal_stock_bands_and_exact_full_x': True,
            'signed_partition_l1': float(closure),
            'direct_net_flux_fraction': float(direct.sum()/total_abs),
            'direct_negative_pixels': int(negative[band].sum()),
            'direct_negative_flux_fraction_of_total_absolute': float(-direct[negative[band]].sum()/total_abs),
            'direct_negative_flux_fraction_of_direct_positive': float(-direct[negative[band]].sum()/direct[direct > 0].sum()),
            'stock_negative_pixels': int(np.count_nonzero(total < 0)),
        }
    a, b = negative['F814W'], negative['F657N']
    report['negative_support_intersection_over_union'] = float(np.count_nonzero(a & b)/np.count_nonzero(a | b))
    results[seed] = report
print(json.dumps(results, indent=2))
