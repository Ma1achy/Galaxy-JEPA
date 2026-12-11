"""Compare raw planar linear scenes from the held orbit diagnostic."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
CASES = ('orbit', 'orbit-stellar-shell-off', 'orbit-deep-field-off', 'orbit-all-sky-off')


def load(branch, case):
    stem = ROOT / f'{branch}--{case}'
    metadata = json.loads(stem.with_suffix('.json').read_text())
    raw = stem.with_suffix('.f32').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == metadata['scene']['sha256']
    rgb = np.frombuffer(raw, dtype='<f4').reshape(metadata['scene']['shape'])
    assert np.isfinite(rgb).all()
    return metadata, rgb


def diff(stock, candidate, sky_signal):
    signed = candidate.astype(np.float64) - stock
    absolute = np.abs(signed)
    changed = stock.view('uint32') != candidate.view('uint32')
    pixel = changed.any(axis=0)
    y, x = np.where(pixel)
    scale = np.sum(np.abs(stock), dtype=np.float64)
    sky_scale = np.sum(np.abs(sky_signal), dtype=np.float64)
    return {
        'changed_words': int(changed.sum()),
        'changed_pixels': int(pixel.sum()),
        'changed_without_stellar_shell_signal': int(np.count_nonzero(pixel & ~sky_signal.any(axis=0))),
        'changed_bbox_xyxy': [int(x.min()), int(y.min()), int(x.max()), int(y.max())] if x.size else None,
        'signed_sum_by_band': signed.sum(axis=(1, 2)).tolist(),
        'max_abs': float(absolute.max()),
        'l1_relative_to_scene': float(absolute.sum() / scale),
        'l1_relative_to_removed_stellar_shell': float(absolute.sum() / sky_scale),
        'max_ulp_separation_positive': int(np.abs(
            stock.view('uint32').astype(np.int64) - candidate.view('uint32').astype(np.int64)
        )[(stock >= 0) & (candidate >= 0)].max()),
    }


stock = {case: load('stock-a', case) for case in CASES}
for case, (reference, _) in stock.items():
    duplicate, _ = load('stock-b', case)
    assert duplicate == reference
sky_signal = stock['orbit'][1].astype(np.float64) - stock['orbit-stellar-shell-off'][1]
report = {}
for branch in ('branch',):
    report[branch] = {}
    for case, (reference, base) in stock.items():
        comparison, rgb = load(branch, case)
        report[branch][case] = {
            **diff(base, rgb, sky_signal),
            'raster_exact': reference['raster'] == comparison['raster'],
            'display_exact': reference['display'] == comparison['display'],
            'stock_scene': reference['scene']['sha256'],
            'candidate_scene': comparison['scene']['sha256'],
        }
print(json.dumps(report, indent=2))
