from itertools import permutations, product
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from stock import COARSE_EXTENT, make_cascade, sample_cascade
from world import make_cascade as world_cascade

axes=np.array([.04,.015,.009]); basis=Rotation.from_euler('xyz',[17,-41,31],degrees=True).as_matrix()
offset=np.array([.14,.08,-.02]); fine_extent=np.array([1.028022,1.028022,.596253]); cloud={'axis':axes,'rotation':basis,'center':offset,'tau':.4}
perms=[]
for perm in permutations(range(3)):
    for signs in product((-1,1),repeat=3):
        R=basis[:,perm]*np.array(signs)
        if np.linalg.det(R)>0:
            perms.append({**cloud,'axis':axes[list(perm)],'rotation':R})
assert len(perms)==24
max_stock_diff=0; max_candidate_diff=0; max_tau=0.0; ray_cnt=0; nvox_disagree=0
for phase in [0,.25,.5,.75]:
    center=np.array([0.,0.,phase*2*fine_extent[-1]/30]); zero=np.zeros(3)
    def bake(m,v):return (m([v],zero,COARSE_EXTENT,center,fine_extent,False)[0],m([v],center,fine_extent,center,fine_extent,True)[0])
    baseline=bake(world_cascade,cloud); stock_baseline=bake(make_cascade,cloud)
    directions=[np.array([.2,.91,.363180397488146]),np.array([0.,0.,1.])]
    spans=[]
    for v in directions:
        v=v/np.linalg.norm(v); eye=offset-.8*v
        steps=16384
        spans.append(eye+((np.arange(steps)+.5)*.8/steps)[:,None]*v)
    def depths(bake):
        return np.array([(sample_cascade(bake[0],q,zero,COARSE_EXTENT,False)+sample_cascade(bake[1],q,center,fine_extent,True)).sum()*.8/len(q) for q in spans])
    d=depths(baseline)
    for encoded in perms:
        c=bake(world_cascade,encoded); b=bake(make_cascade,encoded)
        candidate_diff=sum(int(np.count_nonzero(x!=y)) for x,y in zip(baseline,c,strict=True))
        stock_diff=sum(int(np.count_nonzero(x!=y)) for x,y in zip(stock_baseline,b,strict=True))
        max_candidate_diff=max(max_candidate_diff,candidate_diff)
        max_stock_diff=max(max_stock_diff,stock_diff)
        nvox_disagree+=stock_diff>0
        max_tau=max(max_tau,float(np.max(np.abs(depths(c)-d))))
        ray_cnt+=2
assert max_candidate_diff==0 and max_stock_diff>0 and max_tau==0
cubic=np.array([1.028022,1.028022,1.028022*30/96]); zero=np.zeros(3)
stock_cubic=make_cascade([cloud],zero,cubic,zero,cubic,True)[0]
world_cubic=world_cascade([cloud],zero,cubic,zero,cubic,True)[0]
axial={**cloud,'rotation':np.eye(3)}
stock_aligned=make_cascade([axial],zero,fine_extent,zero,fine_extent,True)[0]
world_aligned=world_cascade([axial],zero,fine_extent,zero,fine_extent,True)[0]
assert np.array_equal(stock_cubic,world_cubic)
assert np.array_equal(stock_aligned,world_aligned)
print(json.dumps({'proper_encodings':len(perms),'rays_compared_including_identity':ray_cnt,
  'max_resolved_texels_differing_candidate':max_candidate_diff,'max_resolved_texels_differing_stock':max_stock_diff,
  'max_candidate_relabel_tau_abs_delta':max_tau,'stock_relabel_disagree_phase_encodings':nvox_disagree,
  'cubic_texels_exact':int(stock_cubic.size),'axis_aligned_texels_exact':int(stock_aligned.size),
  'cubic_nonzero_texels':int(np.count_nonzero(stock_cubic)),'axis_aligned_nonzero_texels':int(np.count_nonzero(stock_aligned))},indent=2))
