"""Measure pre-transfer spectral drift of the proposed r-band debit."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('worktree', type=Path)
parser.add_argument('packets', type=Path)
args = parser.parse_args()
root = args.worktree.resolve()
experiments = root / 'docs/research/experiments'
sys.path[:0] = [str(experiments / experiment) for experiment in ('EXP-0094','EXP-0090','EXP-0076')]
from attribute import band, checked_buffer

packed = root / 'datasets/splat_realism_bench/iteration16_takeover/compact_peak_source_attribution'
source = json.loads((packed/'inputs.json').read_bytes())
original_lut = checked_buffer(packed, source['compiledLut'])
f657_lut = original_lut.copy()
f657_lut[46::4] = original_lut[44::4]
encode = lambda encoded: np.frombuffer(base64.b64decode(encoded), dtype='<f4')
packet_bytes = args.packets.read_bytes()
results = []
for row in json.loads(packet_bytes):
    parent = encode(row['encodedParent'])
    child = [encode(x['encoded']) for x in row['children']]
    data = np.stack([parent, *child])
    weights = np.asarray([row['retainedParentFraction'],
                          *[c['weight']*row['childScale'] for c in row['children']]])
    flags = data.view('<u4')[:,3] >> 14
    channels = {}
    for name, lut in (('F657N',f657_lut),('F814W',original_lut)):
        stellar, nebular = band(data,flags,lut)
        flux = stellar + nebular
        channels[name] = {
            'parent_nmgy':float(flux[0]),
            'parent_nebular_fraction':float(nebular[0]/flux[0]),
            'relative_drift_after_rband_debit':float(weights @ flux / flux[0]-1),
        }
    results.append({'slot':row['slot'],'zoom':row['zoom'],'channels':channels})
print(json.dumps({'scope':'pre-transfer model band amplitudes at fixed sources and scheduler weights',
                  'input_sha256':sha256(packet_bytes).hexdigest(),
                  'lut_sha256':source['compiledLut']['sha256'],'results':results},indent=2))
