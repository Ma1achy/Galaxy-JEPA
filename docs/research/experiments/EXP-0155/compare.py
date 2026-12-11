"""Verify identity and localize visual differences in the occupancy experiment."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
cases = ('orbit', 'orbit-stellar-shell-off', 'orbit-deep-field-off',
         'orbit-all-sky-off', 'offline-mask-seed-fallback')


def capture(branch, case):
    stem = root / f'{branch}--{case}'
    header = json.loads(stem.with_suffix('.json').read_text())
    linear = stem.with_suffix('.f32').read_bytes()
    display = stem.with_suffix('.rgba8').read_bytes()
    assert sha256(linear).hexdigest() == header['scene']['sha256']
    assert sha256(display).hexdigest() == header['display']['rgbaSha256']
    return header, np.frombuffer(linear, '<f4').reshape(header['scene']['shape']), np.frombuffer(display, 'u1').reshape(900, 1440, 4)


out = {}
for case in cases:
    h0, stock, display0 = capture('stock-a', case)
    h1, _, _ = capture('stock-b', case)
    h2, linear, display = capture('branch', case)
    assert h0 == h1
    assert np.isfinite(linear).all() and np.isfinite(stock).all()
    assert h0['raster'] == h2['raster']
    signed = display.astype(np.int16) - display0.astype(np.int16)
    mask = (signed != 0).any(axis=2)
    out[case] = {
        'exact_native': True,
        'scene_exact': h0['scene'] == h2['scene'],
        'display_exact': h0['display'] == h2['display'],
        'changed_linear_words': int(np.count_nonzero(linear.view('u4') != stock.view('u4'))),
        'max_linear_absolute_difference': float(np.abs(linear.astype(float)-stock).max()),
        'changed_display_pixels': int(mask.sum()),
        'changed_display_components': int(np.count_nonzero(signed)),
        'max_display_component_absolute_difference': int(np.abs(signed).max()),
        'example_changed_display_yx': np.argwhere(mask)[:8].tolist(),
    }
print(json.dumps(out, indent=2))
