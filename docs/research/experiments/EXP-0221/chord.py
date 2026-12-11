from base64 import b64encode
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

source=Path(sys.argv[1])
archive=Path(sys.argv[2])
expect=json.loads((archive/'analysis.json').read_text())
native=json.loads((source/'native-report.json').read_text())
slot=66001
owner=next(r for r in native['plan']['owners'] if r['slot']==slot)
src=source/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('explicit_archive',src)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
rawtex=(source/'native-texture.rgba8').read_bytes()
assert sha256(rawtex).hexdigest()==native['nativeTextureSha']
tex=np.frombuffer(rawtex,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
data={}
for name, stride in [('splats',64),('residuals',64),('weights',4),('projected',80),('tileBounds',16),('obs',0),('volume',0)]:
    raw=(archive/f'{name}-1.bin').read_bytes()
    assert sha256(raw).hexdigest()==expect['witnesses']['parts'][name]['sha']
    data[name]=raw[slot*stride:(slot+1)*stride] if stride else raw

pr=np.frombuffer(data['projected'],'<f4').reshape(5,4).astype(float)
obs=np.frombuffer(data['obs'],'<f4').astype(float)
mu=pr[0,:3]
whiten=pr[1:4,:3]
kappa,detail=np.frombuffer(data['projected'],'<f2')[14:16].astype(float)
assert detail==owner['dust_detail']
qmax=pr[0,3]
near=max(obs[50],.001)
focal=obs[49]
centre=obs[[3,7]]-focal*mu[:2]/mu[2]
pixel=np.clip(np.floor(centre),0,obs[24:26]-1)
d=np.r_[(pixel+.5-obs[[3,7]])/focal,-1.]
dv=whiten@d
ov=-whiten@mu
norm=np.linalg.norm(dv)
tstar=-np.dot(dv,ov)/norm**2
closest=ov+tstar*dv
qperp=closest@closest
direction=dv/norm
taper=ref.smoothstep(qmax,qmax*.74,qperp)
relative=np.exp(-qperp/2)*taper
full_prefactor=kappa*np.linalg.norm(d)/norm*relative
normalized_prefactor=full_prefactor/np.sqrt(2*np.pi)
size=owner['log2_diameter'] if relative>=.008 else min(owner['log2_diameter'],5.4)
assert qperp<qmax and relative>.008
phase=[]
u=owner['phase_seed']
for c in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
    u=((u^c)*1664525+1013904223)&0xffffffff
    u^=u>>16
    phase.append((u>>8)*(6.28318530718/16777216.)-3.14159265)
scale=np.array([.34,.38,.40])*[1,*owner['aspect_yz']]
shift=np.asarray(phase)*.318309886
u0=closest*scale+shift
midpoint=float(ref.multiplier(tex,u0.reshape(1,3),detail,size)[0][0])
results=[]
lower=max(-6,(near-tstar)*norm)
for upper in (-2.,0.,2.,6.):
    assert upper>lower
    gaussian=np.sqrt(2*np.pi)*(ndtr(upper)-ndtr(lower))
    for order in (512,2048,8192,32768):
        p=lower+(np.arange(order)+.5)*(upper-lower)/order
        coordinates=(closest+p[:,None]*direction)*scale+shift
        coefficients=ref.multiplier(tex,coordinates,detail,size)[0]
        weighted=np.exp(-p*p/2)*coefficients
        estimate=float(weighted.mean()*(upper-lower))
        results.append(dict(order=order,normalized_endpoint=upper,
                            ray_endpoint_depth_hr=float(tstar+upper/norm),
                            gaussian_material_weight_ratio=estimate/gaussian,
                            integrated_tau_v=normalized_prefactor*estimate,
                            constant_midpoint_tau_v=normalized_prefactor*gaussian*midpoint))
full_mid=full_prefactor*ndtr((tstar-near)*norm)*midpoint
record=dict(experiment='EXP-0221 chord prereg/reference',slot=slot,owner=owner,
    capture_head='3f2a2d7e0af91bf6e1849d4056e26efb28f2aeac',
    texture_sha=native['nativeTextureSha'],lut_k_ext=obs[36:39].tolist(),
    projected_centre=centre.tolist(),pixel_ixy=pixel.astype(int).tolist(),
    view_ray=d.tolist(),projected_qmax=float(qmax),projected_qperp=float(qperp),
    closest_depth_hr=float(tstar),near_depth_hr=float(near),peak_tau_before_threshold=float(full_prefactor*ndtr((tstar-near)*norm)),
    nominal_branch_preserved=True,exact_midpoint_material_coefficient=midpoint,
    isolated_stock_midpoint_complete_tau_v_analytic_before_caps=float(full_mid),checks=results,
    exact_buffer_b64={k:b64encode(v).decode() for k,v in data.items()},
    limits='CPU predictions only. Use a normalized one-dimensional Gaussian so a neutral coefficient recovers the stock chord, which has no explicit sqrt(2*pi) factor. Near-side clipping uses mathematical normal CDF. No ambient occlusion, other emitters, instrumentation or scene visibility measured.')
print(json.dumps(record,indent=2,allow_nan=False))
