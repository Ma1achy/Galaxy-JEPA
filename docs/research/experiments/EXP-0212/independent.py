"""Pin the WGSL remaps and test with independently implemented N-D sampling."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

import audit as tested
from scalar_bake import density_texel

BASE=Path(__file__).resolve().parent
M1=np.array([[0,2.63,-.87],[.91,0,2.57],[2.71,-.83,0]])
M2=np.array([[.79,0,2.51],[2.47,-.81,0],[0,2.59,.77]])
M3=np.array([[-1.07,3.13,0],[0,1.11,3.07],[3.19,0,-1.03]])

def smooth(lo,hi,x):
    u=min(1.,max(0.,(x-lo)/(hi-lo)))
    return u*u*(3-2*u)


def scalar_budget(field,uvw,detail,size):
    if detail<=1e-4:
        return 1.,1.,0.
    def tap(v):
        q=np.asarray(v,dtype=float)*128-.5
        return np.asarray([map_coordinates(field[...,c],q[:,None],output=np.float64,
                           order=1,prefilter=False,mode='grid-wrap')[0]/255 for c in range(4)])
    m=smooth(2.4,5,size)
    h=smooth(4.2,6.8,size)
    u=smooth(5,7.4,size)
    p=smooth(5.8,8.2,size)
    d=min(detail,1.35)
    a=tap(uvw)
    contributions=[(a[0]-.5,1.)]
    ridge_factor=1.
    if m>1e-3:
        contributions.append((a[1]-.5,.62*m))
        cell=.24+1.52*smooth(.18,.82,a[2])
        ridge_factor=1.+.52*m*d*(cell-1.)
    if h>1e-3:
        x1=M1@uvw+np.array([.37,.61,.19])+.14*a[3]
        b=tap(x1)
        contributions.append((.58*(b[0]-.5)+.42*(b[1]-.5),.46*h))
        if u>1e-3:
            x2=M2@x1+np.array([.71,.23,.53])+.12*b[3]
            c=tap(x2)
            contributions.append((.64*(c[2]-.5)+.36*(c[0]-.5),.38*u))
            crease=np.clip(max(1-abs(2*c[1]-1),.02)**1.65*1.96,.08,3.1)
            ridge_factor=1.+.66*u*d*(crease-1.)
            if p>1e-3:
                x3=M3@x2+np.array([.29,.83,.41])+.16*c[3]
                e=tap(x3)
                comp=.62*(1-abs(2*e[0]-1))+.38*(1-abs(2*e[2]-1))
                crease2=np.clip(max(comp,.02)**1.8*2.04,.08,3.35)
                ridge_factor*=1.+.82*p*d*(crease2-1.)
    z=6.25*sum(v*w for v,w in contributions)/math.sqrt(sum(w*w for _,w in contributions))
    s=.82*(1+.58*smooth(5.3,7.6,size))*min(detail,1.38)
    result=np.exp(s*z-.5*s*s)*ridge_factor
    return np.clip(result,.02,6.),result,z


def packed_stats(source):
    audit=json.loads((source/'analysis.json').read_text())
    packed_bytes=(source/'splats-1.bin').read_bytes()
    projected_bytes=(source/'projected-1.bin').read_bytes()
    residual_bytes=(source/'residuals-1.bin').read_bytes()
    bounds_bytes=(source/'tileBounds-1.bin').read_bytes()
    for key,data in [('splats',packed_bytes),('projected',projected_bytes),
                     ('residuals',residual_bytes),('tileBounds',bounds_bytes)]:
        assert sha256(data).hexdigest()==audit['witnesses']['parts'][key]['sha']
    packed=np.frombuffer(packed_bytes,'<u4').reshape(-1,16)
    projected=np.frombuffer(projected_bytes,'<u4').reshape(-1,20)
    residual=np.frombuffer(residual_bytes,'<u4').reshape(-1,16)
    bounds=np.frombuffer(bounds_bytes,'<u4').reshape(-1,4)
    out=[]
    for dust in (x for x in audit['owners'] if x['archetype']==1):
        i=dust['slot']
        source_detail=float(np.uint16(packed[i,14]>>16).view(np.float16))
        source_tau=float(np.uint16(packed[i,14]&65535).view(np.float16))
        assert packed[i,15]==dust['owner']['seed_id']
        assert (packed[i,3]>>20)&7==1
        assert (packed[i,3]>>14)&4
        assert source_tau==dust['tau_v0']
        assert residual[i,13]==0
        admitted_bounds=bool(bounds[i,2]>>31)
        dest_detail=float(np.uint16(projected[i,7]>>16).view(np.float16)) if admitted_bounds else None
        if admitted_bounds:
            assert source_detail==dest_detail
        out.append({'slot':i,'seed_id':int(packed[i,15]),'source_detail':source_detail,
                    'source_tau':source_tau,'native_cull_bounds_flag':admitted_bounds,
                    'projected_detail':dest_detail,'projected_q8':int(projected[i,19]>>24) if admitted_bounds else None})
    return out


def main():
    archive=Path(sys.argv[1])
    point_values=np.array([[.31,.35,.41],[.0125,.45,.99],[0,.99,.33],[.625,.275,.875]])
    shifts=np.array([[0,0,0],[2,-1,3],[-1,2,0],[1,0,0]])
    sizes=(2,3.8125,4.8,6.1875,6.5,8.2)
    field=tested.texture()
    addresses=list(np.ndindex(2,2,2))
    addresses=[tuple(127*x for x in a) for a in addresses]
    addresses.extend([(7*i%128,27*i%128,33*i%128) for i in range(1,17)])
    scalar_rows=[]
    for a in addresses:
        exact=density_texel(a)
        np.testing.assert_array_equal(exact,field[a])
        scalar_rows.append({"address":a,"rgba8":exact})
    command_before=sys.argv[:]
    tested.texture=lambda:field
    sys.argv=[sys.argv[0],str(archive)]
    capture=io.StringIO()
    with redirect_stdout(capture):
        tested.main()
    sys.argv=command_before
    assert capture.getvalue() == (BASE/'report.json').read_text()
    # The overlap integrals of adjacent linear B-spline hats are 2/3 at
    # displacement zero and 1/6 at either unit displacement. Tensor products
    # give exact integrated first/second moments over the periodic volume.
    normalized=(field[...,0].astype(float)/255-.5)*6.25
    mu=float(normalized.mean())
    m2=0.
    for shift in product((-1,0,1),repeat=3):
        factors=math.prod(2/3 if t==0 else 1/6 for t in shift)
        m2+=factors*float(np.mean(normalized*np.roll(normalized,shift,axis=(0,1,2))))
    exact_driver={"mean":mu,"standard_deviation":math.sqrt(m2-mu*mu)}

    points=np.concatenate([point_values+s for s in shifts],axis=0)
    rows=[]
    errors=[]
    x=(np.indices((48,)*3).reshape(3,-1).T+.5)/48
    for size in sizes:
        d=1.5
        expected=np.asarray([scalar_budget(field,p,d,size) for p in points])
        numerical=np.asarray(tested.multiplier(field,points,d,size)).T
        errors.append(float(np.max(np.abs(expected-numerical))))
        np.testing.assert_allclose(expected,numerical,rtol=0,atol=1e-12)
        base,_,_=tested.multiplier(field,x,d,size)
        sig=.82*(1+.58*smooth(5.3,7.6,size))*min(d,1.38)
        for change in shifts:
            m,raw,z=tested.multiplier(field,x+change,d,size)
            l=np.exp(sig*z-.5*sig*sig)
            r=raw/l
            rows.append({'size':size,'shift':list(map(int,change)),
                         'transfer_mean':float(m.mean()),'raw_mean':float(raw.mean()),
                         'driver_mean':float(z.mean()),'driver_sigma':float(z.std()),
                         'lognormal_mean':float(l.mean()),'ridge_mean':float(r.mean()),
                         'ridge_lognormal_covariance':float(np.mean((r-r.mean())*(l-l.mean()))),
                         'translation_paired_L1':float(np.abs(m-base).mean())})
    print(json.dumps({'max_scalar_abs_residual':max(errors),'scalar_points':len(points),
                      'scalar_bake_texels':scalar_rows,'exact_uniform_low_driver':exact_driver,'packed_dust_owners':packed_stats(archive),'box_statistics':rows},
                     indent=2, allow_nan=False))


if __name__=='__main__':
    main()
