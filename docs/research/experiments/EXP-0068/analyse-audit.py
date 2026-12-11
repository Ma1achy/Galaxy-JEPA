"""Validate native would-reject counters before enabling any production skip."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

path=Path(sys.argv[1])
doc=json.loads(path.read_text())
assert doc['validated'] and not doc['errors']
fields=[
    'diffuse_stage_tests','certified_stage_rejects','would_skip_stock_q_evaluations',
    'would_reject_stock_q_hits','tagged_stock_loop_visits_in_valid_lanes',
    'stock_pair_visits','stock_diffuse_aabb_pass','stock_all_nonpoint_aabb_pass',
]
views=[]
for v in doc['views']:
    assert v['prefixExact'] and v['stageRepeat'] and v['sceneExact']
    data=v['builds']['probe']['samples'][0]['stageCounters']
    packed=(path.parent/data['file']).read_bytes()
    assert len(packed)==data['bytes'] and hashlib.sha256(packed).hexdigest()==data['sha256']
    values=np.frombuffer(packed,dtype='<f4').reshape(-1,len(fields))
    assert np.isfinite(values).all() and (values>=0).all() and np.equal(values,np.floor(values)).all()
    k=dict(zip(fields,values.astype(np.int64).T))
    assert (k['diffuse_stage_tests']>=k['certified_stage_rejects']).all()
    assert (k['stock_pair_visits']>=k['stock_all_nonpoint_aabb_pass']).all()
    assert (k['stock_all_nonpoint_aabb_pass']>=k['stock_diffuse_aabb_pass']).all()
    assert (k['stock_diffuse_aabb_pass']>=k['would_skip_stock_q_evaluations']).all()
    assert (k['tagged_stock_loop_visits_in_valid_lanes']>=k['would_skip_stock_q_evaluations']).all()
    assert (k['would_skip_stock_q_evaluations']>=k['would_reject_stock_q_hits']).all()
    totals={name:int(column.sum()) for name,column in k.items()}
    views.append({'id':v['id'],'totals':totals,'stage_test_reject_fraction':totals[fields[1]]/totals[fields[0]],
                  'native_nonpoint_q_elision_fraction':totals[fields[2]]/totals[fields[7]],
                  'native_diffuse_q_elision_fraction':totals[fields[2]]/totals[fields[6]],
                  'tiles_with_tagged_q_visits':int(np.count_nonzero(k[fields[2]])),
                  'prefix_exact':v['prefixExact'],'stage_repeat':v['stageRepeat']})
print(json.dumps({'host':doc['host'],'resolution':doc['resolution'],'seed':doc['seed'],'views':views},indent=2))
assert all(v['totals']['would_reject_stock_q_hits']==0 for v in views)
assert any(v['totals']['would_skip_stock_q_evaluations']>0 for v in views if v['id'].endswith('_pillars'))
