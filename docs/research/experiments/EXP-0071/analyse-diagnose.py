"""Separate stock repeat variability, tile membership and actual support mistakes."""
import json
from pathlib import Path
import sys

source=json.loads(Path(sys.argv[1]).read_text())
assert source['errors']==[]
records=source['pixelParity']
names=['A1','A2','B','audit']
assert list(records)==names
assert [len(records[k]['motion']) for k in names]==[7]*4
cases=[]
for rows in zip(*(records[k]['motion'] for k in names)):
    a1,a2,b,audit=rows
    assert len({v['index'] for v in rows})==1
    q={n:v for n,v in zip(names,rows)}
    cases.append({
        'frame':a1['index'],
        'foreground_AA':all(a1[k]==a2[k] for k in ('emission','transmission')),
        'foreground_AB':all(a1[k]==b[k] for k in ('emission','transmission')),
        'probe_foreground_exact_A1':all(a1[k]==audit[k] for k in ('emission','transmission')),
        'native_AA':a1['native']==a2['native'],
        'native_AB':a1['native']==b['native'],
        'membership_AA':a1['retained']['sortedEntryIdentity']==a2['retained']['sortedEntryIdentity'],
        'membership_AB':a1['retained']['sortedEntryIdentity']==b['retained']['sortedEntryIdentity'],
        'membership_probe_A1':a1['retained']['sortedEntryIdentity']==audit['retained']['sortedEntryIdentity'],
        'demand_cap_pressure':{n:{
            'peak_demand':v['retained']['peakDemand'],
            'retained':v['retained']['totalRetained'],
            'lossy_tiles':v['retained']['overflowTiles'],
        } for n,v in q.items()},
        'actual_geometry_q_hit_false_rejections':audit['audit']['wouldRejectStockHits'],
        'actual_avoided_q_tests':audit['audit']['wouldSkipQ'],
    })
print(json.dumps({'cases':cases},indent=2))
