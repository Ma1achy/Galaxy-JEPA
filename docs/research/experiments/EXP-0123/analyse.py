"""Compare SHA-verified native stock and candidate frames."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

base = Path(__file__).resolve().parent
manifest = json.loads((base / 'capture-manifest.json').read_text())
assert manifest['exactControl']
cases = {}
for label, case in manifest['frames'].items():
    assert case['stock-a'] == case['stock-b']
    bands = {}
    frames = []
    for variant in ['stock-a', 'candidate']:
        data = (base / 'rasters' / f'{label}-{variant}.f32').read_bytes()
        assert sha256(data).hexdigest() == case[variant]
        pixels = np.frombuffer(data, '<f4').reshape(case['shape']).astype(float)
        assert np.isfinite(pixels).all()
        assert (pixels >= 0).all()
        frames.append(pixels)
    stock, candidate = frames
    assert np.array_equal(stock[0], stock[1])
    assert np.array_equal(candidate[0], candidate[1])
    for index, name in [(1, 'F657N'), (2, 'F814W')]:
        a = stock[index]
        b = candidate[index]
        d = b - a
        center = slice(a.shape[0]//2-128, a.shape[0]//2+128)
        stock_sum = a.sum()
        center_sum = a[center,center].sum()
        bands[name] = {
            'stock_integrated_flux':float(stock_sum),
            'candidate_integrated_flux':float(b.sum()),
            'relative_increase':float(d.sum()/stock_sum),
            'relative_increase_center_256':float(d[center,center].sum()/center_sum),
            'changed_pixels':int(np.count_nonzero(d)),
            'pixels_decreased':int(np.count_nonzero(d < 0)),
            'pixels_opened':int(np.count_nonzero((a==0)&(b>0))),
            'pixels_closed':int(np.count_nonzero((a>0)&(b==0))),
            'largest_increase':float(d.max()),
            'largest_decrease':float(d.min()),
            'relative_L1':float(np.abs(d).sum()/stock_sum),
        }
    cases[label] = bands
print(json.dumps({'capture_manifest_sha256':sha256((base/'capture-manifest.json').read_bytes()).hexdigest(),
                  'cases':cases},indent=2,allow_nan=False))
