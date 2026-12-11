"""Covariance-precision recomputation of the ACTUAL held packed witness."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
from scipy.special import erf
from scipy.spatial.transform import Rotation

root=Path(sys.argv[1])
archive=root/'input'
setup=json.loads((archive/'fixtures.json').read_bytes())
variants=('stock','overlay')
native=json.loads((archive/'native.json').read_bytes())
observe=json.loads((root/'report.json').read_bytes())
bands=np.asarray(observe['band_coefficients'])
parent_data=(archive/'splats.bin').read_bytes()
task_data=(archive/'tasks.bin').read_bytes()
stock, overlay=((archive/'output'/(k+'-a.bin')).read_bytes() for k in variants)
assert native['controls']=='exact' and not native['errors']
seed_count, task_count, n_base, capacity, eta, offset, *_=struct.unpack('<4I4f',(archive/'uniform.bin').read_bytes())
assert np.isclose(eta,setup['eta'])
assert (seed_count,task_count,n_base,capacity,int(offset))==(
    setup['seed'],len(setup['rows']),setup['nBase'],setup['capacity'],setup['offset'])


def unpack(data,n):
    row=struct.unpack_from('<3fI4f4ff4eI',data,64*n)
    pop=row[3]
    return (np.array(row[:3]),np.array(row[4:7]),Rotation.from_quat(row[8:12]).as_matrix(),
            row[15],bool((pop >> 14)&4),row[17])


def precision_form(row, start_pts, d, end):
    centre,s,basis,tau,has_ext,_=row
    assert has_ext
    sig=basis@np.diag(s*s)@basis.T
    prec=np.linalg.inv(sig)
    r=start_pts-centre
    a=float(d @ prec @ d)
    b=r @ prec @ d
    closest = r - (b/a)[:, None] * d
    transverse = np.einsum('ni,ij,nj->n', closest, prec, closest)
    q=a**.5
    signed_offsets=b/q
    lo=signed_offsets/2**.5
    hi=(signed_offsets+q*end)/2**.5
    amp=tau/(math.sqrt(2*math.pi)*s.min())
    scale=amp*math.sqrt(math.pi/(2*a))*np.exp(-0.5*transverse)
    return scale*(erf(hi)-erf(lo))


def metrics(diff, expect, label):
    y=np.array(expect)
    z=np.asarray(diff)
    d=float(np.max(np.abs(z-y)))
    assert d<4e-12,(label,d)
    return d


rows_total=0
max_report_delta=0.
max_complement_error=0.
max_full_vs_inf_error=0.
products={}
used=set()
for parent_desc in setup['rows']:
    parent_i=parent_desc['index']
    i,slot,key,level=struct.unpack_from('<4I',task_data,16*(parent_i+int(offset)))
    assert (i,slot,key,level)==(parent_i,parent_desc['slotBase'],parent_desc['key'],parent_desc['childLevel'])
    ids=[n_base+(slot+j)%capacity for j in range(4)]
    assert len(set(ids))==4 and not used.intersection(ids)
    used.update(ids)
    p=unpack(parent_data,i)
    assert p[3]==parent_desc['tau']
    if p[3]==0:
        continue
    name=parent_desc['name']
    products[name]={}
    cov=p[2]@np.diag(p[1]**2)@p[2].T
    for product,data in zip(variants,(stock,overlay)):
        rr=observe['products'][name][product]
        children=[unpack(data,i) for i in ids]
        for j,child in enumerate(children):
            assert child[4] and child[5]==(key^((j*2654435761)&0xffffffff))
        ratio=sum(c[3]*np.prod(c[1])/min(c[1]) for c in children)/(p[3]*np.prod(p[1])/min(p[1]))
        result={'opacity_volume_proxy_relative_change':float(ratio-1), 'per_weight':{}}
        for row in rr:
            family,sign,t,w=(row['direction'],row['sign'],row['depth_parent_ray_sigma'],row['refinement_weight'])
            local=np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,1],[1,-2,.5]])[family]
            d=sign*p[2]@local/np.linalg.norm(local)
            vec=np.eye(3)[np.argmin(np.abs(d))]
            u=np.cross(d,vec);u/=np.linalg.norm(u)
            v=np.cross(d,u)
            a=np.sqrt(u@cov@u)
            b=np.sqrt(v@cov@v)
            long=1/np.sqrt(d@np.linalg.solve(cov,d))
            uv=np.array([(k/2,l/2) for k in range(-4,5) for l in range(-4,5)])
            plane=p[0]+uv[:,0,None]*(u*a)+uv[:,1,None]*(v*b)
            span=8*max(p[1]); start=plane-span*d
            length=2*span if t is None else span+t*long
            psum=precision_form(p,start,d,length)
            csum=sum(precision_form(c,start,d,length) for c in children)
            combined=(1-w)*psum+w*csum
            trans_parent=np.exp(-psum[:,None]*bands)
            trans_blended=np.exp(-combined[:,None]*bands)
            delta=np.abs(trans_blended-trans_parent)
            r_delta=metrics(delta.max(axis=0),row['max_abs_transmission_by_band'],row)
            r_delta=max(r_delta,metrics(delta.mean(axis=0),row['mean_abs_transmission_by_band'],row))
            r_delta=max(r_delta,metrics(abs(combined-psum).max(),row['worst_abs_tau_error'],row))
            r_delta=max(r_delta,metrics([psum[40],combined[40]],row['centre_tau_parent_refined'],row))
            max_report_delta=max(max_report_delta,r_delta)
            rows_total+=1
            for item in [p,*children]:
                full=precision_form(item,start,d,2*span)
                if t is None:
                    infinite=precision_form(item,plane-32*span*d,d,64*span)
                    max_full_vs_inf_error=max(max_full_vs_inf_error,float(np.max(abs(full-infinite))))
                else:
                    exact_other=precision_form(item,plane+span*d,-d,2*span-length)
                    first=precision_form(item,start,d,length)
                    max_complement_error=max(max_complement_error,float(np.max(abs(full-(first+exact_other)))))
            which=str(w)
            pixel=int(delta[:,0].argmax())
            old=result['per_weight'].get(which,{})
            section="full" if t is None else "finite"
            if delta[pixel,0]>old.get(section,{}).get('abs_fuv_delta',-1):
                old[section]={"ray_family":family,"sign":sign,"depth":t,
                    "uv_transverse_sigmas":uv[pixel].tolist(),
                    "abs_fuv_delta":float(delta[pixel,0]),
                    "tau_parent":float(psum[pixel]),"tau_blended":float(combined[pixel]),
                    "transmittance_parent":float(trans_parent[pixel,0]),
                    "transmittance_blended":float(trans_blended[pixel,0]),
                    "centre_tau_parent":float(psum[40]),"centre_tau_blended":float(combined[40])}
                result['per_weight'][which]=old
        products[name][product]=result

print(json.dumps({
    "rows_recomputed":rows_total,
    "ray_count_per_row":81,
    "maximum_report_absolute_residual":max_report_delta,
    "max_ray_segment_complement_residual":max_complement_error,
    "max_full_v_long_ray_column_residual":max_full_vs_inf_error,
    "opacity_roots":products
},indent=2))
