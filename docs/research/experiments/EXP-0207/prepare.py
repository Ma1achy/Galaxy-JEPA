from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

prior=Path(sys.argv[1])
source=Path(sys.argv[2])
scratch=Path(sys.argv[3])
layout=json.loads((source/'timing-layout.json').read_text())
expected='a1f4b9641eaf1ac771bcabc3c6eb6b285e2d8b6f6b560452636dde6054780d11'
archive=source/'timing-inputs.bin'
assert sha256(archive.read_bytes()).hexdigest()==layout['sha256']==expected
shutil.copyfile(archive,scratch/'timing-inputs.bin')
shutil.copyfile(source/'timing-layout.json',scratch/'timing-layout.json')
ref={}
ori=sys.argv
sys.argv=[str(prior/'analyse.py'),str(prior)]
try:
    active=(prior/'analyse.py').read_text().split('outputs={}')[0]
    exec(compile(active,str(prior/'analyse.py'),'exec'),ref)
finally:
    sys.argv=ori
threshold=2.5e-4
result={}
groups={
    'points':(ref['point_dir'],np.zeros(len(ref['point_dir'])),ref['point_dist']),
    'diffuse_full':(ref['ray_pixel'],ref['pixel_near'],ref['abox'](
        np.divide(1,ref['ray_pixel'],out=np.full_like(ref['ray_pixel'],np.inf),where=ref['ray_pixel']!=0),
        ref['ray_pixel'],ref['v'][12:15]-1/ref['v'][[15,15,20]],
        ref['v'][12:15]+1/ref['v'][[15,15,20]])[1]),
}
for group,(directions,lo,hi) in groups.items():
    records=[]
    for i,(identity,axis,rot,centre) in enumerate(zip(ref['owners'],ref['axes'],ref['orientation'],ref['centres'],strict=True)):
        # Re-form the world inverse covariance and finite closest point without
        # reusing the timing fixture’s packed local transforms or the WGSL dot order.
        inverse=(rot/(axis**2))@rot.T
        origin=ref['eye']-centre
        quadratic=np.einsum('ij,jk,ik->i',directions,inverse,directions)
        linear=directions@(inverse@origin)
        t=np.clip(-linear/quadratic,lo,hi)
        nearest=origin+t[:,None]*directions
        q2=np.einsum('ij,jk,ik->i',nearest,inverse,nearest)
        reference=q2<=36
        near=np.flatnonzero(np.abs(q2-36)<=threshold)
        for idx in near:
            # Upper bound from this ray’s surface slack and unbounded Gaussian line.
            local_length=2*np.sqrt(2*threshold)
            sigma=1/np.sqrt(quadratic[idx])
            peak=identity['tau_v_weighted']/(axis.min()*np.sqrt(2*np.pi))
            tau_boundary_bound=peak*sigma*local_length*np.exp(-.5*(36-threshold))
            records.append(dict(ray=int(idx),ordinal=i,native_slot=identity['slot'],q2=float(q2[idx]),
                                expected_hit=bool(reference[idx]),max_ambiguous_tau_v=float(tau_boundary_bound)))
    result[group]=sorted(records,key=lambda a:(a['ray'],a['ordinal']))
source_hash=sha256((prior/'analysis.json').read_bytes()).hexdigest()
report=dict(q2_delta=threshold,groups=result,exp0195_analysis_sha=source_hash,eye=ref['eye'].tolist(),
            fixture_sha=expected,
            rule='Exact masks outside independently computed finite q² band. In band only listed bit transitions are allowed. Compare every variant to same-device brute mask as well.')
(scratch/'boundary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:{'pairs':len(v),'max_tau':max((a['max_ambiguous_tau_v'] for a in v),default=0)} for k,v in result.items()}))
