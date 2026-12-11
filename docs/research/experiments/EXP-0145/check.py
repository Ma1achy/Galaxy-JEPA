"""Validate the native equal-band contribution selector before morphology analysis."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
manifest = json.loads((ROOT/'manifest.json').read_text())
history = json.loads((ROOT/'exp0080-manifest.json').read_text())
for key in ('side', 'camera', 'sceneArcsecPerHr', 'scenePixelArcsec', 'filters'):
    assert manifest[key] == history[key], key


def load(variant, seed):
    path = ROOT / variant / f'{seed}.f32'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['captures'][variant][seed]
    result = np.fromfile(path, dtype='<f4').reshape(3, manifest['side'], manifest['side'])
    assert np.isfinite(result).all() and np.min(result) >= 0
    return result.astype(np.float64)


output = {}
for seed, digest in manifest['captures']['control'].items():
    assert digest == history['captures']['control'][seed], seed
    control = load('control', seed)
    assert np.array_equal(control[0], control[1]) and np.array_equal(control[0], control[2])
    all_light, diffuse, remainder = load('probe', seed)
    flux = control[0].sum()
    error = all_light - control[0]
    closure = diffuse + remainder - all_light
    output[seed] = {
        'control_history_byte_exact': True,
        'full_channel_exact': bool(np.array_equal(all_light, control[0])),
        'full_channel_l1': float(np.abs(error).sum() / flux),
        'full_channel_max_delta': float(np.abs(error).max()),
        'partition_l1': float(np.abs(closure).sum() / flux),
        'partition_max_delta': float(np.abs(closure).max()),
        'diffuse_flux_fraction': float(diffuse.sum() / all_light.sum()),
    }
print(json.dumps(output, indent=2))
