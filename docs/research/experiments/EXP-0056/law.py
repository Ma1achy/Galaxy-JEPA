"""Check the actual TS-radius helper against independently evaluated Gamma(2) quantiles."""
from pathlib import Path
import json
import subprocess

import numpy as np
from scipy.stats import gamma

root = Path(__file__).parent
candidate = root.joinpath('candidate.ts').read_text()
start = candidate.index('function truncatedDiscRadius(')
end = candidate.index('\nfunction wrapAnglePi(', start)
helper = candidate[start:end].replace(': number', '')
records = []
for scale, limit in [(0.52, 3.39), (0.52, 2.97), (0.56, 4.4)]:
    cap = limit / scale
    q = (np.arange(20000) + 0.5) / 20000
    # Direct survival inversion for conditional draws from the upper tail.
    tails = gamma.isf((1-q) * gamma.sf(cap, 2), 2)
    known = q * cap
    report = subprocess.run(
        ['node','-e',helper+'''
        const {tail,keep,scale,limit}=JSON.parse(require('node:fs').readFileSync(0,'utf8'));
        console.log(JSON.stringify({
          tail: tail.map(r=>truncatedDiscRadius(r,scale,limit)),
          keep: keep.map(r=>truncatedDiscRadius(r,scale,limit))
        }));
        '''],
        input=json.dumps(dict(tail=tails.tolist(),keep=known.tolist(),scale=scale,limit=limit)),
        text=True,capture_output=True,check=True,
    )
    actual = json.loads(report.stdout)
    target = scale * gamma.ppf(q * gamma.cdf(cap, 2), 2)
    np.testing.assert_array_equal(actual['keep'], known * scale)
    assert all(0 < r < limit for r in actual['tail'])
    assert np.all(np.diff(actual['tail']) > 0)
    relative_cdf = gamma.cdf(np.asarray(actual['tail']) / scale, 2) / gamma.cdf(cap, 2)
    radial_peak = float(np.max(np.abs(target - actual['tail'])))
    cdf_peak = float(np.max(np.abs(q - relative_cdf)))
    assert radial_peak < limit * 2 ** -24
    assert cdf_peak < 1e-7
    records.append(dict(scale=scale,limit=limit,tail_mass=gamma.sf(cap,2),
                        tail_trials=len(q),unchanged_in_range=len(known),
                        max_radius_discrepancy=radial_peak,max_cdf_discrepancy=cdf_peak))
print(json.dumps(records,indent=2))
