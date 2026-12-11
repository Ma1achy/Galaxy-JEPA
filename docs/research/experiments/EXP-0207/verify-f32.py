import json
from pathlib import Path
import sys

import numpy as np

root=Path(sys.argv[1])
layout=json.loads((root/'timing-layout.json').read_text())
with (root/'timing-inputs.bin').open('rb') as fixture:
    buf=fixture.read()
def binary(name):
    p=layout['parts'][name]
    return np.frombuffer(buf,dtype=p['dtype'],count=p['bytes']//np.dtype(p['dtype']).itemsize,
                         offset=p['offset']).reshape(p['shape'])
bounds=json.loads((root/'boundary.json').read_text())
np.seterr(invalid='raise')
tiny=np.float32
matrix=np.stack([binary(f'owner_world_to_local_row{j}')[:,:3] for j in range(3)],axis=1)
o=binary('owner_eye_local_peak')
def erfc(x):
    t=tiny(1)/(tiny(1)+tiny(.3275911)*x)
    poly=tiny(1.061405429)*t-tiny(1.453152027)
    poly=poly*t+tiny(1.421413741)
    poly=poly*t-tiny(.284496736)
    poly=(poly*t+tiny(.254829592))*t
    return poly*np.exp(-np.minimum(x*x,tiny(80)))
report={}
for group in ('points','diffuse_full'):
    low=binary(group+'_ray_dir_lo')
    ray=low[:,:3]
    lo=low[:,3]
    hi=binary(group+'_ray_end_xy0')[:,0]
    cols=np.zeros(len(ray),dtype=np.float32)
    masks=np.zeros(len(ray),dtype=np.uint64)
    for j,mat in enumerate(matrix):
        d = ray @ mat
        aa=(d*d).sum(axis=1,dtype=np.float32)
        t=-np.sum(d*o[j,:3],axis=1,dtype=np.float32)/aa
        p=o[j,:3]+d*np.clip(t,lo,hi)[:,None]
        keep=np.sum(p*p,axis=1,dtype=np.float32)<=36
        masks[keep]|=(np.uint64(1)<<np.uint64(j))
        v=(o[j,:3]+d[keep]*t[keep,None])
        perp=np.sum(v*v,axis=1,dtype=np.float32)
        r=np.sqrt(np.maximum(tiny(36)-perp,tiny(0)))
        scale=np.sqrt(aa[keep])
        a=np.maximum((lo[keep]-t[keep])*scale,-r)
        b=np.minimum((hi[keep]-t[keep])*scale,r)
        inv_root2=tiny(.7071067811865475)
        z=a*inv_root2
        zz=b*inv_root2
        w=np.where(z>=0,tiny(.5)*(erfc(np.abs(z))-erfc(np.abs(zz))),
           np.where(zz<=0,tiny(.5)*(erfc(np.abs(zz))-erfc(np.abs(z))),
             tiny(1)-tiny(.5)*(erfc(np.abs(z))+erfc(np.abs(zz)))))
        amp=o[j,3]*(tiny(2.5066282746310002)/scale)*np.exp(tiny(-.5)*perp)
        cols[keep]+=amp*np.where(b>a,np.maximum(w,tiny(0)),tiny(0))
    expected=binary(group+'_q6_expected_owner_mask')
    ref=binary(group+'_q6_expected_tau_v')
    allowed=np.zeros(len(ray),dtype=np.uint64)
    for k in bounds['groups'][group]:
        allowed[k['ray']]|=(np.uint64(1)<<np.uint64(k['ordinal']))
    assert np.all(((masks^expected)&~allowed)==0)
    error=np.abs(cols-ref)
    assert np.isfinite(cols).all() and np.all(cols>=0)
    np.testing.assert_array_less(error,3e-6+2e-5*np.abs(ref))
    report[group]=dict(ray_count=len(ray),max_tau_error=float(error.max()),mean_tau_error=float(error.mean()),
                      mask_difference_rays=int((masks!=expected).sum()),analytic_null_count=int((masks==0).sum()))
print(json.dumps(report,indent=2))
