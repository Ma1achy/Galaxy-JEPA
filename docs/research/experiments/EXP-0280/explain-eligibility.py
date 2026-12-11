from collections import Counter
import json
from pathlib import Path
import numpy as np

import quadratic as q

states={(s['seed'],s['phase']):s for s in json.loads(Path('states.json').read_text())}
report=json.loads(Path('report.json').read_text())
rows=[r for r in report['rows'] if r['theta']==.30 and r['variant']=='quadratic']
rt=np.array([[.36,-.8,.48],[.48,.60,.64],[-.8,0,.6]])
output=[]
total=Counter()
for r in rows:
    s=states[r['seed'],r['phase']]
    x=np.array(s['positions']).reshape(-1,3)
    if r['pose']=='rotated':x=x@rt
    m=np.array(s['masses'])[np.array(s['ids'])]
    ii,jj=np.triu_indices(len(x),1)
    s2=np.sum((x[ii]-x[jj])**2,axis=1)<q.R_LIMIT**2
    ii=ii[s2];jj=jj[s2]
    _,owner=np.unique(np.floor((x+r['origin'])/q.CELL).astype(np.int64),axis=0,return_inverse=True)
    cells=[np.flatnonzero(owner==id) for id in range(owner.max()+1)]
    assert len(cells)==r['occupied_cells']
    cap=np.array([len(a) for a in cells])
    com=np.array([np.average(x[a],axis=0,weights=m[a]) for a in cells])
    rad=np.array([np.linalg.norm(x[a]-b,axis=1).max() for a,b in zip(cells,com)])
    gi,gj=owner[ii],owner[jj]
    sep=np.linalg.norm(com[gi]-com[gj],axis=1)
    size=rad[gi]+rad[gj]
    code=np.full(len(ii),'accept',dtype='<U15')
    code[cap[gi]*cap[gj]<=1]='singleton'
    code[size>.30*sep]='opening_bound'
    code[sep+size>q.R_FLAT]='flat_support'
    code[gi==gj]='same_cell'
    assert np.count_nonzero(code=='accept')==r['replaced']
    counts=Counter(code.tolist());total.update(counts)
    output.append(dict(seed=r['seed'],phase=r['phase'],pose=r['pose'],origin=r['origin'],pair_counts=counts))
print(json.dumps(dict(total_case_count=len(output),sum_over_repeated_held_cases=total,rows=output),indent=2))
