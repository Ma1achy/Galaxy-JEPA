from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates

base=Path(sys.argv[1])
archive=Path(sys.argv[2])
scratch=Path(sys.argv[3])
prior=json.loads((archive/'analysis.json').read_text())
native=json.loads((base/'native-report.json').read_text())
native_tex=(base/'native-texture.rgba8').read_bytes()
assert sha256(native_tex).hexdigest()==native['nativeTextureSha']
tex=np.frombuffer(native_tex,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
src=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('material_ref',src)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
def part(name):
    b=(archive/(name+'-1.bin')).read_bytes()
    assert sha256(b).hexdigest()==prior['witnesses']['parts'][name]['sha']
    return b
projected=np.frombuffer(part('projected'),'<f4').reshape(-1,20)
obs=np.frombuffer(part('obs'),'<f4')
near=max(.001,float(obs[50]))
k_ext=obs[36:39].astype(float)
owners=sorted([o for o in native['plan']['owners'] if o['slot']!=66001],
              key=lambda o:sha256(f"EXP-0230/cache/{o['slot']}".encode()).hexdigest())
held={o['slot'] for o in owners[:5]}
coords=np.linspace(-3.,3.,33)
depths=np.linspace(-6.,6.,2049)
reference_nodes=np.linspace(-6.,6.,16385)
cases=[(9,17),(17,33),(33,65)]
phi_cache=np.exp(-.5*depths**2)/np.sqrt(2*np.pi)
phi_ref=np.exp(-.5*reference_nodes**2)/np.sqrt(2*np.pi)
sqrt2pi=np.sqrt(2*np.pi)
angles=(0.,.5,2.,5.)
bearings=np.arange(7)*2*np.pi/7+.123
def hash_phase(seed):
    p=[]
    for v in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^v)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        p.append((seed>>8)*(6.28318530718/16777216.)-3.14159265)
    return np.array(p)
def cumulative(p,dense):
    c=np.zeros_like(dense)
    c[...,1:]=np.cumsum((dense[...,1:]+dense[...,:-1])*.5*np.diff(p),axis=-1)
    return c
def direction_frame(axis):
    e=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
    e/=np.linalg.norm(e)
    return e,np.cross(axis,e)
def output_table(table,x,y,z,n,nz):
    return float(map_coordinates(table,np.array([[(x+3)/6*(n-1)],[(y+3)/6*(n-1)],[(z+6)/12*(nz-1)]]),
                                 order=1,mode='nearest',prefilter=False)[0])
def report(entries):
    if not entries:
        return {}
    result={}
    for i in entries[0]['tiers']:
        vals=np.array([r['tiers'][i]['error_tau'] for r in entries])
        ratio=np.array([r['tiers'][i]['abs_tau_quantization_component'] for r in entries])
        trans=np.array([r['tiers'][i]['error_transmission'] for r in entries])
        result[i]=dict(n=len(entries),mean_abs=float(vals.mean()),p95_abs=float(np.quantile(vals,.95)),max_abs=float(vals.max()),
                 p95_abs_quantization=float(np.quantile(ratio,.95)),p95_transmission=np.quantile(trans,.95,axis=0).tolist(),
                 within_0p005_tau=float((vals<=.005).mean()))
    return result

rows=[]
builds=[]
fallback=[]
for owner in owners:
    slot=owner['slot']
    data=projected[slot].reshape(5,4).astype(float)
    mu=data[0,:3]; W=data[1:4,:3]; inv=np.linalg.inv(W)
    qmax=data[0,3]
    kappa,detail=projected[slot].view('<f2')[14:16].astype(float)
    assert detail==owner['dust_detail']
    c=-W@mu
    D=np.linalg.norm(c)
    axis=-c/D
    e,f=direction_frame(axis)
    chart=np.array([.34,.38,.40])*[1,*owner['aspect_yz']]
    offset=hash_phase(owner['phase_seed'])*.318309886
    size=owner['log2_diameter']
    start=perf_counter()
    full_table=np.empty((len(coords),len(coords),65),dtype=np.float32)
    for j,y in enumerate(coords):
        basis=coords[:,None]*e+y*f
        pts=basis[:,None,:]+depths[None,:,None]*axis
        dest=pts.reshape(-1,3)*chart+offset
        v=ref.multiplier(tex,dest,detail,size)[0].reshape(len(coords),len(depths))
        cdf=cumulative(depths,v*phi_cache)[:,::32]
        full_table[:,j,:]=cdf
    stock={}
    for n,nz in cases:
        step=(33-1)//(n-1)
        st=(65-1)//(nz-1)
        m=full_table[::step,::step,::st].copy()
        assert m.shape==(n,n,nz)
        q=m.astype(np.float16)
        assert np.all(np.diff(q.astype(float),axis=-1)>=0)
        stock[f'{n}x{n}x{nz}']=(m,q.astype(np.float32),n,nz,q.nbytes)
    builds.append(dict(slot=slot,split='validation' if slot in held else 'development',
                phase_seed=owner['phase_seed'],size=size,material_evals_per_high_grid=33*33*2049,
                cpu_high_nested_build_s=perf_counter()-start,
                bytes={k:v[4] for k,v in stock.items()}))
    for change in angles:
        th=np.radians(change)
        new_axis=axis*np.cos(th)+e*np.sin(th)
        new_e=e*np.cos(th)-axis*np.sin(th)
        eye_delta=-D*(new_axis-axis)
        physical_eye_shift=float(np.linalg.norm(inv@eye_delta))
        for r in (0.,.35,1.05,1.65,2.38):
            for number,a in enumerate(bearings if r>0 else [0.]):
                if r>=D:
                    fallback.append([slot,change,r,number,'outside geometry cone']);continue
                away=new_e*np.cos(a)+f*np.sin(a)
                direction=new_axis*np.sqrt(1-(r/D)**2)+away*(r/D)
                ow=-D*new_axis
                ell=-ow@direction
                closest=ow+ell*direction
                q2=closest@closest
                assert abs(q2-r*r)<2e-11
                vd=inv@direction
                if vd[2]>=0 or q2>qmax:
                    fallback.append([slot,change,r,number,'clip or backward']);continue
                ve=mu+inv@ow
                # Native near plane retained relative to the moved eye along the old camera z axis.
                relative_near=ve[2]-near
                near_sigma=(relative_near-(mu+inv@closest)[2])/vd[2]
                low=max(-6.,near_sigma)
                hx,hy=float(closest@e),float(closest@f)
                if abs(hx)>3 or abs(hy)>3:
                    fallback.append([slot,change,r,number,'outside cached transverse bounds']);continue
                g=np.exp(-.5*q2)*ref.smoothstep(qmax,.74*qmax,q2)
                eff=size if g>=.008 else min(size,5.4)
                if eff!=size:
                    fallback.append([slot,change,r,number,'different material size branch']);continue
                scale=kappa*np.linalg.norm(vd)*g
                exact_dir_angle=float(np.degrees(np.arccos(np.clip(direction@axis,-1,1))))
                coords_ref=(closest+reference_nodes[:,None]*direction)*chart+offset
                v=ref.multiplier(tex,coords_ref,detail,eff)[0]*phi_ref
                a_hi=cumulative(reference_nodes,v)
                lo_nodes=reference_nodes[::4]
                a_lo=cumulative(lo_nodes,v[::4])
                for high in (-1.6,.15,6):
                    if high<=low:
                        fallback.append([slot,change,r,number,'empty clipped segment',high]);continue
                    actual=scale*(np.interp(high,reference_nodes,a_hi)-np.interp(low,reference_nodes,a_hi))
                    delta=abs(actual-scale*(np.interp(high,lo_nodes,a_lo)-np.interp(low,lo_nodes,a_lo)))
                    result={}
                    for key,(f32,f16,n,nz,b) in stock.items():
                        n0=output_table(f32,hx,hy,low,n,nz)
                        n1=output_table(f32,hx,hy,high,n,nz)
                        q0=output_table(f16,hx,hy,low,n,nz)
                        q1=output_table(f16,hx,hy,high,n,nz)
                        assert n1+1e-7>=n0 and q1+1e-7>=q0
                        gold=scale*max(n1-n0,0)
                        candidate=scale*max(q1-q0,0)
                        result[key]=dict(tau=candidate,error_tau=abs(candidate-actual),
                            abs_tau_quantization_component=abs(candidate-gold),
                            error_transmission=np.abs(np.exp(-candidate*k_ext)-np.exp(-actual*k_ext)).tolist(),
                            bytes_per_owner=b)
                    rows.append(dict(slot=slot,cast_motion_deg=change,orbit_displacement_view_hr=physical_eye_shift,
                        actual_query_vs_cached_deg=exact_dir_angle,finite_high_sigma=high,finite_low_sigma=low,
                        whitened_impact=r,bearing=number,tau_reference=actual,reference_error=delta,tiers=result))
# The final rule must pass all held poses no larger than 2 degrees, not just an average across them.
outputs={}
reference_max=max(r['reference_error'] for r in rows)
for group in ('development','validation'):
    arr=[r for r in rows if (r['slot'] in held)==(group=='validation')]
    modes={}
    for angle in angles:
        sub=[r for r in arr if r['cast_motion_deg']==angle]
        modes[str(angle)]=dict(all=report(sub),full=report([r for r in sub if r['finite_high_sigma']==6]),
               embedded=report([r for r in sub if r['finite_high_sigma']<6]),
               exact_q_angle_p95=float(np.quantile([r['actual_query_vs_cached_deg'] for r in sub],.95)),
               physical_shift_range=[min(r['orbit_displacement_view_hr'] for r in sub),max(r['orbit_displacement_view_hr'] for r in sub)])
    outputs[group]=modes
d=outputs['development']
allowed=[k for k,v in builds[0]['bytes'].items() if v<=65536]
chosen=min(allowed,key=lambda k:max(d[str(a)]['all'][k]['p95_abs'] for a in (0.,.5,2.)))
passes=reference_max<=5e-5 and all(outputs['validation'][str(a)]['all'][chosen]['p95_abs']<=.005 for a in (0.,.5,2.))
result=dict(reference_converged=bool(reference_max<=5e-5), maximum_reference_difference=reference_max,
            native_texture_sha=native['nativeTextureSha'],preregistration_sha=sha256((scratch/'PREREGISTRATION.md').read_bytes()).hexdigest(),
            held_owners=sorted(held),total_rows=len(rows),tier_chosen_on_development=chosen,locked_budget_pass=bool(passes),
            aggregates=outputs,builds=builds,fallback=fallback,rows=rows)
print(json.dumps(result,indent=2,allow_nan=False))
