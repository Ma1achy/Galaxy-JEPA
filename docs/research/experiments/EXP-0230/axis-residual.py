# Separate, predeclared diagnostic: held owners only, exact cache direction at
# each already fixed query impact. This removes storage/quantization error.
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

base=Path(sys.argv[1])
archive=Path(sys.argv[2])
run=Path(sys.argv[3])
data=json.loads((run/'report.json').read_text())
native=json.loads((base/'native-report.json').read_text())
source=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('material_reference',source)
material=importlib.util.module_from_spec(spec)
spec.loader.exec_module(material)
b=(base/'native-texture.rgba8').read_bytes()
assert sha256(b).hexdigest()==data['native_texture_sha']
tex=np.frombuffer(b,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
raw=(archive/'projected-1.bin').read_bytes()
assert sha256(raw).hexdigest()==json.loads((archive/'analysis.json').read_text())['witnesses']['parts']['projected']['sha']
projected=np.frombuffer(raw,'<f4').reshape(-1,20)
xs=np.linspace(-6,6,16385)
gauss=np.exp(-.5*xs*xs)/np.sqrt(2*np.pi)
bearings=np.arange(7)*2*np.pi/7+.123
def phase(seed):
    p=[]
    for salt in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^salt)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        p.append((seed>>8)*(6.28318530718/16777216)-3.14159265)
    return np.array(p)
cache={}
rows=[]
for q in data['rows']:
    slot=q['slot']
    if slot not in data['held_owners']:
        continue
    key=(slot,q['cast_motion_deg'],q['whitened_impact'],q['bearing'])
    if key not in cache:
        o=next(x for x in native['plan']['owners'] if x['slot']==slot)
        p=projected[slot].reshape(5,4).astype(float)
        mu=p[0,:3]; W=p[1:4,:3]
        o_norm=-W@mu
        D=np.linalg.norm(o_norm)
        axis=-o_norm/D
        e=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
        e/=np.linalg.norm(e)
        f=np.cross(axis,e)
        th=np.radians(key[1]); a=bearings[key[3]] if key[2]>0 else 0.
        u=axis*np.cos(th)+e*np.sin(th)
        se=e*np.cos(th)-axis*np.sin(th)
        direction=u*np.sqrt(1-(key[2]/D)**2)+(se*np.cos(a)+f*np.sin(a))*key[2]/D
        eye=-D*u
        closest=eye-(eye@direction)*direction
        cached_impact=closest-(closest@axis)*axis
        q2=closest@closest
        g=np.exp(-.5*q2)*material.smoothstep(p[0,3],p[0,3]*.74,q2)
        opacity=projected[slot].view('<f2')[14].astype(float)
        prefactor=opacity*np.linalg.norm(np.linalg.solve(W,direction))*g
        s=np.array([.34,.38,.40])*[1,*o['aspect_yz']]
        xx=(cached_impact+xs[:,None]*axis)*s+phase(o['phase_seed'])*.318309886
        y=material.multiplier(tex,xx,o['dust_detail'],o['log2_diameter'])[0]*gauss
        cdf=np.r_[0,np.cumsum((y[1:]+y[:-1])*.5*np.diff(xs))]
        cache[key]=(prefactor,cdf)
    scale,z=cache[key]
    alt=scale*(np.interp(q['finite_high_sigma'],xs,z)-np.interp(q['finite_low_sigma'],xs,z))
    rows.append(dict(slot=slot,motion_deg=key[1],impact=key[2],bearing=key[3],end=q['finite_high_sigma'],
        actual_dir_angle=q['actual_query_vs_cached_deg'],
        directional_only_tau=alt,exact_tau=q['tau_reference'],
        directional_error=abs(alt-q['tau_reference']),
        interpolation_error={k:abs(v['tau']-alt) for k,v in q['tiers'].items()}))
print(json.dumps(dict(rows=rows),indent=2,allow_nan=False))
