from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtr,ndtri
from scipy.stats import qmc

base=Path(sys.argv[1]); arch=Path(sys.argv[2]); scratch=Path(sys.argv[3])
native=json.loads((base/'native-report.json').read_text())
pr=json.loads((arch/'analysis.json').read_text())
raw=(base/'native-texture.rgba8').read_bytes()
assert sha256(raw).hexdigest()==native['nativeTextureSha']
tex=np.frombuffer(raw,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
src=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('native_material',src)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
filter_sigma=.025
F=filter_sigma**2*np.eye(3)
obs=(arch/'obs-1.bin').read_bytes()
assert sha256(obs).hexdigest()==pr['witnesses']['parts']['obs']['sha']
obs=np.frombuffer(obs,'<f4')
eye=obs[[15,19,23]].astype(float)
k_ext=obs[36:39].astype(float)
bins=np.linspace(-6.,6.,8193); bins_c=bins[::4]
gauss=np.exp(-.5*bins*bins)
roots=dict(fit=(120501,16),oracle_left=(211081,15),oracle_right=(812101,15))
def cloudpoints(seed,m):
    return ndtri(qmc.Sobol(d=3,scramble=True,seed=seed).random_base2(m))
draws={k:cloudpoints(*s) for k,s in roots.items()}
orders=sorted((r for r in native['plan']['owners'] if r['slot']!=66001),
            key=lambda r:sha256(f"EXP-0239/filtered/{r['slot']}".encode()).hexdigest())
held={r['slot'] for r in orders[:5]}
def phase(seed):
    a=[]
    for salt in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^salt)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        a.append((seed>>8)*(6.28318530718/16777216)-3.14159265)
    return np.array(a)
def moments(x,w):
    total=w.sum()
    mean=(x*w[:,None]).sum(axis=0)/total
    dx=x-mean
    cov=(dx*w[:,None]).T@dx/total
    return total,mean,cov

def combine(cs):
    m=sum(r[0] for r in cs)
    centre=sum(r[0]*r[1] for r in cs)/m
    cov=sum(r[0]*(r[2]+np.outer(r[1]-centre,r[1]-centre)) for r in cs)/m
    return m,centre,cov

def signed_probability(a,b):
    return np.where(a>0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))

def cumulative(nodes,z):
    return np.r_[0,np.cumsum(.5*(z[1:]+z[:-1])*np.diff(nodes))]

def describe(ray_u,impact_u,B):
    du=B@ray_u
    unit=du/np.linalg.norm(du)
    step=np.linalg.norm(du)
    return B@impact_u,unit,step

def bw_field(p,v,lo,stops,x,masses):
    # Exact finite segment of a positive mixture of isotropic Gaussian kernels.
    delta=x-p
    center=delta@v
    transverse=delta-center[:,None]*v
    d2=np.sum(transverse*transverse,axis=1)
    norm=masses*(np.exp(-d2/(2*filter_sigma**2))/(2*np.pi*filter_sigma**2))
    start=(lo-center)/filter_sigma
    out=[]
    for h in stops:
        upper=(h-center)/filter_sigma
        out.append(float(norm@signed_probability(start,upper)))
    return out

def finite_gauss(p,v,lo,stops,components):
    result=np.zeros(len(stops))
    for m,c,C in components:
        Q=np.linalg.inv(C)
        r=p-c
        a=v@Q@v
        closest=-(v@Q@r)/a
        dr=r+closest*v
        q2=dr@Q@dr
        k=m/(2*np.pi*np.sqrt(a*np.linalg.det(C)))*np.exp(-.5*q2)
        result+=k*signed_probability((lo-closest)*np.sqrt(a),(stops-closest)*np.sqrt(a))
    return result.tolist()

def stats(rows,name):
    d=np.array([r['errors'][name]['tau'] for r in rows])
    v=np.array([r['errors'][name]['transmission'] for r in rows])
    return dict(n=len(rows),p95=float(np.quantile(d,.95)),max=float(d.max()),mean=float(d.mean()),
                tau_fraction_below_0p005=float(np.mean(d<=.005)),
                transmission_p95=np.quantile(v,.95,axis=0).tolist())

def process(o):
    slot=o['slot']
    archives=next(v for v in pr['owners'] if v['slot']==slot)
    axes=np.array(archives['axes'])
    R=Rotation.from_quat(archives['quaternion']).as_matrix()
    B=R*axes
    centre=np.array(archives['position'])
    peak=archives['tau_v_weighted']/(np.sqrt(2*np.pi)*axes.min())
    mass0=2*np.pi*archives['tau_v_weighted']*axes.prod()/axes.min()
    s=np.array([.34,.38,.40])*[1,*o['aspect_yz']]
    shift=phase(o['phase_seed'])*.318309886
    def model(u):
        return ref.multiplier(tex,u*s+shift,o['dust_detail'],o['log2_diameter'])[0]
    field={}
    for kind,z in draws.items():
        f=model(z)
        weight=mass0*f/len(f)
        pts=z@B.T
        field[kind]=(pts,weight)
    x,w=field['fit']
    m,c,C=moments(x,w)
    principal=np.linalg.eigh(C)[1][:,-1]
    side=(x-c)@principal>=0
    if np.count_nonzero(side)<2 or np.count_nonzero(~side)<2:
        raise ValueError('invalid positive side')
    m0,c0,C0=moments(x[~side],w[~side]);m1,c1,C1=moments(x[side],w[side])
    one=[(m,c,C+F)]
    two=[(m0,c0,C0+F),(m1,c1,C1+F)]
    total,center,cov=combine(two)
    np.testing.assert_allclose(total,m,rtol=3e-13,atol=0)
    np.testing.assert_allclose(center,c,rtol=0,atol=2e-12)
    np.testing.assert_allclose(cov,C+F,rtol=0,atol=2e-12)
    valid_cov=[np.linalg.eigvalsh(v[2]).min() for v in one+two]
    assert min(valid_cov)>=filter_sigma**2
    m_left,c_left,C_left=moments(*field['oracle_left'])
    m_right,c_right,C_right=moments(*field['oracle_right'])
    moments_reference=dict(
        independent_relative_mass_disagreement=abs(m_left-m_right)/(.5*(m_left+m_right)),
        model_mass_relative_to_independent_mean=(m-.5*(m_left+m_right))/(.5*(m_left+m_right)),
        independent_centre_disagreement_hr=float(np.linalg.norm(c_left-c_right)),
        independent_covariance_disagreement_hr2=float(np.max(np.abs(C_left-C_right))))
    native_axis=np.linalg.solve(B,centre-eye);native_axis/=np.linalg.norm(native_axis)
    first_perp=np.cross(native_axis,np.eye(3)[np.argmin(abs(native_axis))]);first_perp/=np.linalg.norm(first_perp)
    oblique=np.cos(np.radians(35))*native_axis+np.sin(np.radians(35))*first_perp
    directions={'native_aligned':native_axis,'orthogonal':first_perp,'oblique':oblique}
    stops=np.array([-1.7,.3,6.])
    rows=[]
    for name,axis in directions.items():
        a=np.cross(axis,np.eye(3)[np.argmin(abs(axis))]);a/=np.linalg.norm(a); b=np.cross(axis,a)
        impacts=[(0,0.)]+[(r,az*np.pi/2+.152) for r in (.55,1.35,2.20) for az in range(4)]
        for sign in (1,-1):
            ray=sign*axis
            for j,(d,phi) in enumerate(impacts):
                off=d*(np.cos(phi)*a+np.sin(phi)*b)
                origin,direction,unit=describe(ray,off,B)
                hi=stops*unit;lo=-6*unit
                a1=np.array(bw_field(origin,direction,lo,hi,*field['oracle_left']))
                a2=np.array(bw_field(origin,direction,lo,hi,*field['oracle_right']))
                oracle=(a1+a2)/2
                rawrho=model(off+bins[:,None]*ray)*gauss
                f0=peak*unit*np.exp(-d*d/2)
                rawcol=f0*np.interp(stops,bins,cumulative(bins,rawrho))
                rawcoarse=f0*np.interp(stops,bins_c,cumulative(bins_c,rawrho[::4]))
                t1=finite_gauss(origin,direction,lo,hi,one)
                t2=finite_gauss(origin,direction,lo,hi,two)
                # Pure input Gaussian exact convolution independently checks the
                # isotropic KDE projection and line-integral normalisation.
                unity=None
                if d==0 and name=='native_aligned':
                    exact=np.array(finite_gauss(origin,direction,lo,hi,[(mass0,np.zeros(3),B@B.T+F)]))
                    geo=field['oracle_right'][0]
                    approx=np.array(bw_field(origin,direction,lo,hi,geo,np.full(len(geo),mass0/len(geo))))
                    unity=np.abs(exact-approx)
                for k,e in enumerate(stops):
                    err={}
                    def measure(n,a,b):
                        err[n]={'tau':float(abs(a-b)),
                                'transmission':abs(np.exp(-a*k_ext)-np.exp(-b*k_ext)).tolist()}
                    measure('one_component_fit',t1[k],oracle[k])
                    measure('two_component_fit',t2[k],oracle[k])
                    measure('smoothing_loss',oracle[k],rawcol[k])
                    measure('filter_oracle_disagreement',a1[k],a2[k])
                    measure('unfiltered_refinement',rawcol[k],rawcoarse[k])
                    rows.append(dict(slot=slot,direction=name,sign=sign,impact_index=j,impact=d,endpoint=e,
                        raw=float(rawcol[k]),filtered_oracle=float(oracle[k]),two_oracle_values=[float(a1[k]),float(a2[k])],
                        one=t1[k],two=t2[k],normalized_pure_gaussian_check_error=float(unity[k]) if unity is not None else None,
                        errors=err))
    ser=lambda vv:[dict(mass=float(a),centre=b.tolist(),covariance=c.tolist()) for a,b,c in vv]
    return dict(slot=slot,validation=slot in held,physical_axes=axes.tolist(),
                phase_seed=o['phase_seed'],target_fixed_size=o['log2_diameter'],
                moments_reference=moments_reference,model_one=ser(one),model_two=ser(two),rows=rows)

res=[process(o) for o in orders]
for record in res:
    rows=record['rows']
    for name in set(r['direction'] for r in rows):
        plus=[r for r in rows if r['direction']==name and r['endpoint']==6 and r['sign']==1]
        minus=[r for r in rows if r['direction']==name and r['endpoint']==6 and r['sign']==-1]
        for p,q in zip(plus,minus,strict=True):
            for key in ('raw','filtered_oracle','one','two'):
                assert abs(p[key]-q[key])<2e-11, (p,q,key)
groups={}
for group in ('development','validation'):
    rr=[r for own in res if own['validation']==(group=='validation') for r in own['rows']]
    subsets={'all':rr,'full':[r for r in rr if r['endpoint']==6],
             'embedded_foreground':[r for r in rr if r['endpoint']!=6]}
    groups[group]={n:{k:stats(r,k) for k in r[0]['errors']} for n,r in subsets.items()}
rank=min(('one_component_fit','two_component_fit'),key=lambda n:groups['development']['all'][n]['p95'])
all_rows=[a for r in res for a in r['rows']]
oracle_gate=max(groups[k]['all']['filter_oracle_disagreement']['p95'] for k in groups)<=.002
raw_gate=max(r['errors']['unfiltered_refinement']['tau'] for r in all_rows)<=5e-5
gate=oracle_gate and raw_gate and groups['validation']['all'][rank]['p95']<=.005
print(json.dumps(dict(experiment='EXP-0239',filter_sigma_hr=filter_sigma,texture_sha=sha256(raw).hexdigest(),
                      prereg_sha=sha256((scratch/'PREREGISTRATION.md').read_bytes()).hexdigest(),
                      held=sorted(held),selected=rank,passed=bool(gate),oracle_gate=bool(oracle_gate),raw_gate=bool(raw_gate),
                      max_gaussian_control_error=max(r['normalized_pure_gaussian_check_error'] for r in all_rows if r['normalized_pure_gaussian_check_error'] is not None),
                      grouped=groups,owners=res),indent=2,allow_nan=False))
