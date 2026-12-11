"""Prove signed stock and component capture parity and measure partition closure."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).parent
history = Path(sys.argv[1])
signed = json.loads((root/'manifest.json').read_text())
clamped = json.loads((history/'manifest.json').read_text())
for key in ('side', 'camera', 'sceneArcsecPerHr', 'scenePixelArcsec', 'filters'):
    assert signed[key] == clamped[key], key
side = signed['side']


def load(directory, manifest, variant, seed):
    raw = (directory/variant/f'{seed}.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest['captures'][variant][seed]
    result = np.frombuffer(raw, dtype='<f4').reshape(3, side, side)
    assert np.isfinite(result).all()
    return result


result = {}
for seed in signed['captures']['control']:
    stock = load(root, signed, 'control', seed)
    components = load(root, signed, 'probe', seed)
    stock_clamp = load(history, clamped, 'control', seed)
    probe_clamp = load(history, clamped, 'probe', seed)
    assert stock[0].tobytes() == stock[1].tobytes() == stock[2].tobytes()
    assert stock[0].tobytes() == components[0].tobytes()
    assert np.array_equal(np.maximum(stock, 0), stock_clamp)
    assert np.array_equal(np.maximum(components, 0), probe_clamp)
    full, diffuse, other = components.astype(np.float64)
    assert (diffuse >= 0).all()
    delta = diffuse + other - full
    flux = np.abs(full).sum()
    result[seed] = {
        'raw_full_channel_bitwise_exact': True,
        'clamped_exact_all_channels': True,
        'negative_other_count': int(np.count_nonzero(other < 0)),
        'negative_other_l1_relative_to_full': float(np.maximum(-other, 0).sum()/flux),
        'partition_l1_relative_to_full': float(np.abs(delta).sum()/flux),
        'partition_max_absolute_delta': float(np.abs(delta).max()),
        'pass_partition_2e_6': bool(np.abs(delta).sum()/flux <= 2e-6),
    }
print(json.dumps(result, indent=2))
assert all(row['pass_partition_2e_6'] for row in result.values())
