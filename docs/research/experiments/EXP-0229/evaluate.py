from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri

base=Path(sys.argv[1])
archive=Path(sys.argv[2])
scratch=Path(sys.argv[3])
capture=json.loads((archive/'analysis.json').read_text())
native=json.loads((base/'native-report.json').read_text())
src=base/'exp0212-cpu-replay-observed.py'
spec=importlib.util.spec_from_file_location('corrected_uv_model',src)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
def raw_part(name):
    p=(archive/(name+'-1.bin')).read_bytes()
    assert sha256(p).hexdigest()==capture['witnesses']['parts'][name]['sha']
    return p
raw=raw_part('projected')
proj=np.frombuffer(raw,'<f4').reshape(-1,20)
obs=np.frombuffer(raw_part('obs'),'<f4')
native_texture=(base/'native-texture.rgba8').read_bytes()
assert sha256(native_texture).hexdigest()==native['nativeTextureSha']
tex=np.frombuffer(native_texture,'u1').reshape(128,128,128,4).transpose(2,1,0,3)
prior_owners=[o for o in native['plan']['owners'] if o['slot']!=66001]
def tag(slot):
    return sha256(f'EXP-0229/owner/{slot}'.encode()).hexdigest()
owners=sorted(prior_owners,key=lambda o:tag(o['slot']))
held=set(o['slot'] for o in owners[:6])
near=max(float(obs[50]),.001)
focal=float(obs[49])
camera_centre=obs[[3,7]].astype(float)
width,height=obs[24:26]
k_ext=obs[36:39].astype(float)
x=np.linspace(-6,6,16385)
shape=np.exp(-.5*x*x)/np.sqrt(2*np.pi)
x_coarse=x[::4]
root_gauss={k:np.polynomial.legendre.leggauss(k) for k in (1,2,4,8)}
def phase(seed):
    p=[]
    for c in (0x9e3779b9,0x85ebca6b,0xc2b2ae35):
        seed=((seed^c)*1664525+1013904223)&0xffffffff
        seed^=seed>>16
        p.append((seed>>8)*(6.28318530718/16777216.)-3.14159265)
    return np.array(p)

def functional_calls(size):
    return 1+int(ref.smoothstep(4.2,6.8,size)>1e-3)+int(ref.smoothstep(4.2,6.8,size)>1e-3
        and ref.smoothstep(5.,7.4,size)>1e-3)*(1+int(ref.smoothstep(5.8,8.2,size)>1e-3))

def cumulative(p, dense):
    v=np.zeros(len(p))
    v[1:]=np.cumsum((dense[1:]+dense[:-1])*.5*np.diff(p),dtype=np.float64)
    return v

def report(rows):
    results={}
    for method in rows[0]['methods']:
        vals=np.array([r['methods'][method]['abs_tau_error'] for r in rows])
        trans=np.array([r['methods'][method]['abs_rgb_transmission_error'] for r in rows])
        worst=int(np.argmax(vals))
        results[method]=dict(n=len(rows),mean_abs_tau_error=float(vals.mean()),
            p95_abs_tau_error=float(np.quantile(vals,.95)),max_abs_tau_error=float(vals.max()),
            worst=[rows[worst]['slot'],rows[worst]['ray_id'],rows[worst]['endpoint_sigma']],
            mean_abs_transmission=trans.mean(axis=0).tolist(),
            p95_abs_transmission=np.quantile(trans,.95,axis=0).tolist(),
            max_abs_transmission=trans.max(axis=0).tolist(),
            fraction_within_0p005_tau=float((vals<=.005).mean()),
            material_evaluations=sum(r['methods'][method]['material_evals'] for r in rows),
            texture_sample_upper_count=sum(r['methods'][method]['texture_fetches'] for r in rows),
            inverse_cdf_evaluations=sum(r['methods'][method]['ndtri_calls'] for r in rows))
    return results

rows=[]
rejected=[]
for owner in owners:
    i=owner['slot']
    record=proj[i].reshape(5,4).astype(float)
    mu=record[0,:3]; W=record[1:4,:3]
    qmax=record[0,3]
    opacity,detail=proj[i].view('<f2')[14:16].astype(float)
    assert detail==owner['dust_detail']
    angle=-W@mu
    l=np.linalg.norm(angle)
    axis=-angle/l
    basis=np.eye(3)[np.argmin(abs(axis))]
    tangent=np.cross(axis,basis)
    tangent/=np.linalg.norm(tangent)
    other=np.cross(axis,tangent)
    chart_scale=np.array([.34,.38,.4])*[1,*owner['aspect_yz']]
    chart_offset=phase(owner['phase_seed'])*.318309886
    pts=[(0,0.)]+[(r,a*np.pi/4) for r in (.55,1.20,1.90,2.60) for a in range(8)]
    for k,(r,a) in enumerate(pts):
        if r>=l:
            rejected.append([i,k,'outside_finite_closest_approach_cone']);continue
        sine=r/l
        d=axis*np.sqrt(1-sine*sine)+sine*(tangent*np.cos(a)+other*np.sin(a))
        vd=np.linalg.solve(W,d)
        if vd[2]>=-1e-10:
            rejected.append([i,k,'nonforward_projection']);continue
        vd/= -vd[2]
        clip_pixel=camera_centre+focal*vd[:2]
        native_fov=bool(np.all((clip_pixel>=0)&(clip_pixel<[width,height])))
        wd=W@vd
        wl=np.linalg.norm(wd)
        path=wd/wl
        pstar=-np.dot(angle,wd)/wl**2
        closest=angle+pstar*wd
        q=closest@closest
        assert abs(q-r*r)<2e-10
        if q>qmax:
            rejected.append([i,k,'projected_support_cutoff']);continue
        g=np.exp(-q/2)*ref.smoothstep(qmax,.74*qmax,q)
        size=owner['log2_diameter'] if g>=.008 else min(owner['log2_diameter'],5.4)
        scale=opacity*np.linalg.norm(vd)/wl*g
        low=max(-6,(near-pstar)*wl)
        if low>=6:
            rejected.append([i,k,'wholly_before_near_clip']);continue
        cart=(closest+x[:,None]*path)*chart_scale+chart_offset
        dense=ref.multiplier(tex,cart,detail,size)[0]
        coarse_ref=cumulative(x_coarse,(dense*shape)[::4])
        dense_ref=cumulative(x,dense*shape)
        midpoint=float(ref.multiplier(tex,(closest*chart_scale+chart_offset).reshape(1,3),detail,size)[0][0])
        for high in (-3,-1.5,0,1.5,6):
            if high<=low:
                rejected.append([i,k,'endpoint_behind_near_clip',high]);continue
            p0,p1=ndtr(low),ndtr(high)
            norm=p1-p0
            truth=scale*(np.interp(high,x,dense_ref)-np.interp(low,x,dense_ref))
            check=scale*(np.interp(high,x_coarse,coarse_ref)-np.interp(low,x_coarse,coarse_ref))
            tr=np.exp(-truth*k_ext)
            evaluations=dict(stock_midpoint=(midpoint,1,0))
            for order,(abscissa,gw) in root_gauss.items():
                node_sig=ndtri(p0+norm*(abscissa+1)*.5)
                v=ref.multiplier(tex,(closest+node_sig[:,None]*path)*chart_scale+chart_offset,detail,size)[0]
                evaluations[f'mass_gl{order}']=(float(v@gw*.5),order,order)
            measured={}
            for m,(val,cost,quant) in evaluations.items():
                estimate=val*scale*norm
                measured[m]=dict(tau_v=estimate,coefficient=val,abs_tau_error=abs(estimate-truth),
                    abs_rgb_transmission_error=np.abs(np.exp(-estimate*k_ext)-tr).tolist(),
                    material_evals=cost,texture_fetches=cost*functional_calls(size),ndtri_calls=quant)
            rows.append(dict(slot=i,split='validation' if i in held else 'development',ray_id=k,
                screen_xy=clip_pixel.tolist(),on_screen=native_fov,impact_sigma=r,endpoint_sigma=high,
                actual_lo_sigma=low,earliest_peak_depth=pstar,nominal_size=owner['log2_diameter'],used_size=size,
                approximate_stock_full_clipped_peak=float(scale*ndtr(-low)),
                historical_material_visibility_excluded=True,finite_reference_tau=truth,
                absolute_reference_disagreement=abs(truth-check),methods=measured))
maximum=max(r['absolute_reference_disagreement'] for r in rows)
subsets={}
for group in ('development','validation'):
    which=[r for r in rows if r['split']==group]
    subs={'all':which,'in_screen':[r for r in which if r['on_screen']],
          'full':[r for r in which if r['endpoint_sigma']==6],'embedded_or_foreground':[r for r in which if r['endpoint_sigma']<6],
          'off_centre':[r for r in which if r['impact_sigma']>0],
          'owner':None}
    subsets[group]={k:report(v) for k,v in subs.items() if v}
    subsets[group]['owner']={str(i):report([r for r in which if r['slot']==i]) for i in sorted(set(r['slot'] for r in which))}
eligible_methods=('stock_midpoint','mass_gl1','mass_gl2')
best=min(eligible_methods,key=lambda m:subsets['development']['all'][m]['p95_abs_tau_error'])
chosen=subsets['validation']['all'][best]['p95_abs_tau_error']
baseline=subsets['validation']['all']['stock_midpoint']['p95_abs_tau_error']
full=dict(experiment='EXP-0229',native_tex_sha=sha256(native_texture).hexdigest(),
          locked_preregistration_sha=sha256((scratch/'PREREGISTRATION.md').read_bytes()).hexdigest(),
          owners=dict(development=[o['slot'] for o in owners if o['slot'] not in held],
                      validation=[o['slot'] for o in owners if o['slot'] in held]),
          total_rows=len(rows),reference_gate=bool(maximum<=5e-5),max_reference_disagreement=maximum,
          selected_using_development=best,
          two_call_gate=bool(maximum<=5e-5 and chosen<=.005 and chosen<=baseline/2),
          subsets=subsets,rejected_geometry=rejected,rows=rows)
print(json.dumps(full,indent=2,allow_nan=False))
