import collections
import json
from pathlib import Path
import sys

import numpy as np

reports=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert len(reports)==2
groups={}
for report in reports:
    assert report['fixtureBefore']==report['fixtureBeforeTiming']==report['fixtureAfter']
    assert report['device']==reports[0]['device']
    for stage in report['stages']:
        assert stage['before']==stage['afterAlternate']==stage['after']
        timing=collections.defaultdict(dict)
        for row in stage['rawTimings']:
            ns=row['nsPerDispatch']
            assert (int(row['end'])-int(row['start']))/stage['dispatchesPerPass']==ns
            timing[row['mode']][row['round']]=ns
        stock=timing['bvh4']
        summary={}
        for mode, per_round in timing.items():
            assert sorted(stock)==sorted(per_round)==list(range(10))
            values=np.array(list(per_round.values()))
            paired=np.array([stock[k]/v for k,v in per_round.items()])
            summary[mode]=dict(median_us=float(np.median(values)/1e3),
                               min_us=float(values.min()/1e3),
                               p95_us=float(np.quantile(values,.95)/1e3),
                               max_us=float(values.max()/1e3),
                               paired_median_relative_to_bvh=float(np.median(paired)),
                               faster_rounds=int((paired>1).sum()),
                               tied_rounds=int((paired==1).sum()))
        groups.setdefault(stage['group'],[]).append(dict(
            attempt=report['attempt'],rays=stage['rays'],summary=summary,
            gates=[dict(mode=a['mode'],max_tau_error=a['maxTau'],vs_f64_boundaries=a['tangentVsF64'],
                        same_device_brute_boundary_diffs=a['tangentVsDeviceBrute'],route_counts=a['routes'])
                   for a in stage['validation']]))
print(json.dumps(dict(experiment='EXP-0207',device=reports[0]['device'],groups=groups),indent=2))
