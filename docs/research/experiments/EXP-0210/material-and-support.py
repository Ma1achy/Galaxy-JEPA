from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

prior=Path(sys.argv[1])
replay=Path(sys.argv[2])
scratch=Path(sys.argv[3])
archive=json.loads((prior/'analysis.json').read_text())
s=np.fromfile(prior/'splats-1.bin','<f4').reshape(-1,16)
r=np.fromfile(prior/'residuals-1.bin','<f4').reshape(-1,16)
w=np.fromfile(prior/'weights-1.bin','<f4')
t=np.fromfile(prior/'tileBounds-1.bin','<u4').reshape(-1,4)
flags=s.view('<u4')[:,3]>>14
details=np.maximum(s.view('<f2')[:,29].astype(float)+r.view('<f2')[:,27].astype(float),0)
geom=np.array([x['slot'] for x in archive['owners']])
sets={}
output=[]
for archetype,name in ((1,'FRACTAL_DUST'),(2,'HII_NEBULA'),(5,'AGN_OUTFLOW')):
    kept=geom[((flags[geom]>>6)&7)==archetype]
    sets[name]=dict(owners=len(kept), detail_range=[float(details[kept].min()),float(details[kept].max())],
                    stock_neutral_detail_count=int((details[kept]<=1e-4).sum()),
                    slots_with_dust_emission_bit=int(((flags[kept]&1)>0).sum()),
                    slots_with_cull_bounds=int(((t[kept,2]&0x80000000)>0).sum()),
                    packed_log_amp_range=[float(s[kept,12].min()),float(s[kept,12].max())],
                    actual_lod_weight_minmax=[float(w[kept].min()),float(w[kept].max())],
                    bank=dict(Counter(x['owner']['bank'] for x in archive['owners'] if x['archetype']==archetype)))
    for slot in kept:
        output.append(dict(slot=int(slot),arch=name,micro_detail=float(details[slot]),
                           dust_lut_bit=bool(flags[slot]&1),weight=float(w[slot]),
                           cull_admitted=bool(t[slot,2]&0x80000000),packed_log_amp=float(s[slot,12])))
q6=np.load(replay/'timing-inputs.npz')
builds=json.loads((scratch/'cpu-cost.json').read_text())
support={}
for n in (16,32):
    prefix=f'covariance_tile{n}'
    ar=(scratch/f'sparse-csr-{n}.bin').read_bytes()
    offsets=q6[prefix+'_offsets'];ids=q6[prefix+'_owner_ids']
    exact=offsets.tobytes()+ids.tobytes()
    h=sha256(exact).hexdigest()
    stock=next(x for x in builds['grids'] if x['label']=='actual41' and x['resolutionScale']==1 and x['tile']==n)
    assert h==stock['csrHash']
    inputs=np.frombuffer(ar,dtype='<u4')
    sparse_offsets=inputs[:len(offsets)]
    sparse_ids=inputs[len(offsets):]
    combined=[]
    for lo,hi in zip(sparse_offsets[:-1],sparse_offsets[1:],strict=True):
        combined.append(np.bitwise_or.reduce(np.uint64(1)<<sparse_ids[lo:hi].astype(np.uint64),initial=np.uint64(0)))
    cv=np.array(combined,dtype=np.uint64)
    support[n]=dict(stock_byte_exact=(ar==exact),stock_sha256=h,sparse_sha256=sha256(ar).hexdigest(),
                    stock_count=int(len(ids)), sparse_count=int(len(sparse_ids)), all_retained={})
    for group in ('points','diffuse_full'):
        tile=q6[f'{group}_tile{n}_ids']
        ok=tile!=0xffffffff
        required=q6[group+'_q6_expected_owner_mask']
        lost=required[ok]&~cv[tile[ok]]
        assert not lost.any()
        support[n]['all_retained'][group]=dict(mask_verified_rays=int(ok.sum()),
                                             out_of_view_requires_bvh=int((~ok).sum()))
report=dict(baseline_materials=sets,records=output, projected_csr_support=support,
            note='Culling is a witness of an offered tile, not final pair retention. The archived baseline matched the historical pose, label, and atlas; the source audit is at current content hashes.')
print(json.dumps(report,indent=2))
