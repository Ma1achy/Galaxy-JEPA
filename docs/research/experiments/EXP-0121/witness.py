"""Reproduce the non-textured H II shell with pinned production CPU parity code."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('archive',type=Path)
args=parser.parse_args()
base=args.archive
torch.set_num_threads(1)
source=(base/'renderer.py').read_text()
source_wgsl=(base/'splat-types.wgsl').read_text()
cull=(base/'cull.wgsl').read_text()
raster=(base/'raster.wgsl').read_text()
assert 'let phase_u = sp.seed_id ^ (idx * 747796405u + obs.counts_pad.y);' in cull
assert 'return mix(1.0, shell * froth, clamp(detail, 0.0, 1.35));' in source_wgsl
assert 'let is_full_scene = present_mode >= 1u;' in raster
assert 'env_emit = g * eval_hii_shell_3d(u_loc, q_3d, phase, detail);' in raster
need={'_smoothstep_torch','_phase_from_seed_u32_vec','_hash3_u01_np','_vnoise3_f32_torch','_eval_hii_shell_3d_torch'}
func=[node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name in need]
assert {node.name for node in func}==need
ns={'torch':torch,'np':np}
exec(compile(ast.Module(body=func,type_ignores=[]),'pinned/renderer.py','exec'),ns)
original=ns['_eval_hii_shell_3d_torch']
node=next(x for x in func if x.name=='_eval_hii_shell_3d_torch')
snippet=ast.get_source_segment(source,node)
fixed_line='return torch.clamp((1.0 - d_cl) + d_cl * (shell * froth), min=0.0)'
assert snippet.count('return (1.0 - d_cl) + d_cl * (shell * froth)')==1
candidate_source=snippet.replace('_eval_hii_shell_3d_torch','candidate').replace(
    'return (1.0 - d_cl) + d_cl * (shell * froth)',fixed_line)
exec(compile(candidate_source,'pinned/proposed-hii-shell.py','exec'),ns)
candidate=ns['candidate']

catalog=json.loads((base/'packed-seeds.json').read_bytes())
hii=catalog['hii']
m=len(hii)
packed=np.array([entry['detailHalf'] for entry in hii],dtype='<u2')
detail=np.unique(packed.view('<f2').astype(np.float32))
np.testing.assert_array_equal(detail,[1.3203125])
indices=np.array([entry['slot'] for entry in hii])
parents=torch.zeros(catalog['roots'],dtype=torch.int64)
parents[indices]=torch.tensor([entry['seedId'] for entry in hii],dtype=torch.int64)
phase=ns['_phase_from_seed_u32_vec'](parents,catalog['seed'],torch.device('cpu'),torch.float32)[indices]
grid=torch.linspace(-.8,.8,17,dtype=torch.float32)
y,x=torch.meshgrid(grid,grid,indexing='ij')
xy=torch.stack([x.reshape(-1),y.reshape(-1),torch.zeros(x.numel())],dim=1)
q=torch.sum(xy**2,dim=1).reshape(1,-1).expand(m,-1)
positions=xy[None,:,:]
phase_b=phase[:,None,:]
plateau=original(positions,q,phase_b,1.)
stock_packed=original(positions,q,phase_b,float(detail[0]))
assert float(stock_packed.min())<-.1
centre_index=xy.shape[0]//2
negative_centres=torch.where(stock_packed[:,centre_index]<0)[0]
assert negative_centres.numel()>0
checks={}
for d in (0.,1e-4,.25,.75,1.,float(detail[0]),1.35,3.):
    before=original(positions,q,phase_b,d)
    after=candidate(positions,q,phase_b,d)
    assert torch.isfinite(before).all() and torch.isfinite(after).all()
    valid=before>=0
    assert torch.equal(before[valid],after[valid])
    assert torch.equal(torch.zeros_like(after[~valid]),after[~valid])
    assert bool((after>=0).all())
    checks[str(d)]={'tested_samples':before.numel(),
        'original_min':float(before.min()),'original_negative_count':int((~valid).sum()),
        'proposed_min':float(after.min()),'positive_samples_invariant_exact':True}
    if d<=1:assert valid.all()
# The detail=1 control evaluates the product a=shell*froth without extrapolation.
t=float(detail[0]); limit=1.-1./t
np.testing.assert_allclose(stock_packed.numpy(),(1.-t)+t*plateau.numpy(),rtol=0,atol=1e-7)
# Extract stable, physically reachable center rays for a future native micro-kernel.
ids=torch.argsort(stock_packed[:,centre_index])[:4]
stock_valid_at_centres=torch.where(stock_packed[:,centre_index]>.1)[0]
ids=torch.cat((ids,stock_valid_at_centres[:4]))
probe_cases=[]
for r in ids.tolist():
    for d in (0.,.75,1.,float(detail[0]),float(np.float16(1.35))):
        inp=positions[:,centre_index:centre_index+1]
        z=torch.zeros((1,1))
        probe_cases.append({
            **hii[r], 'u_loc':[0.,0.,0.], 'detail':d,
            'phase':phase[r].tolist(),
            'stock_cpu':float(original(inp,z,phase_b[r:r+1],d)[0,0]),
            'candidate_cpu':float(candidate(inp,z,phase_b[r:r+1],d)[0,0]),
        })

worst=torch.argmin(stock_packed).item()
wr,wc=divmod(worst,xy.shape[0])
actual={'packed_root':hii[wr],'u_loc':xy[wc].tolist(),'q':float(q[wr,wc]),
        'phase':phase[wr].tolist(),'taperless_shell_froth_product':float(plateau[wr,wc]),
        'stock_gain':float(stock_packed[wr,wc]),
        'candidate_gain':float(candidate(positions,q,phase_b,t)[wr,wc])}
def sha(name):
    return sha256((base/name).read_bytes()).hexdigest()
out={'source_sha256':{n:sha(n) for n in ('renderer.py','splat-types.wgsl','raster.wgsl','cull.wgsl','packed-seeds.json')},
     'source_head':(base/'source-head.txt').read_text().strip(),
     'math':{'packed_detail':t,'negative_if_product_below':limit,
             'allowed_min_product':.48*.22,'analytic_lowest_gain_for_packed_detail':1-t+t*.48*.22},
     'test_grid':{'root_count':m,'points_per_root':xy.shape[0],
                  'negative_centre_count':int(negative_centres.numel())},
     'worst_reachable_packed_case':actual,'checks':checks,
     'minimal_gpu_fixtures':probe_cases}
print(json.dumps(out,indent=2,allow_nan=False))
