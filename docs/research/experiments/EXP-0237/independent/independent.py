"""Reconstruct the actual explicit tile order and split the finite residual."""
from hashlib import sha256
import json, math
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter
from scipy.special import erf

base=Path(sys.argv[1])
numeric=Path(sys.argv[2])
plan=json.loads((base/'plan.json').read_text())
native=json.loads((base/'native-report.json').read_text())
frozen=json.loads((numeric/'report.json').read_text())
assert sha256((numeric/'report.json').read_bytes()).hexdigest()==plan['frozen_source_report_sha256']
rr=native['nativeRepeats']
assert len(rr)==2 and rr[0]==rr[1]
caps={x['label']:x for x in rr[0]['captures']}
n=401
fine=.025
outpix=.1
cent=(n-1)//2
x=(np.arange(n)-cent)*fine
xx,yy=np.meshgrid(x,x)
det=(np.arange(n)-cent)*outpix
dx,dy=np.meshgrid(det,det)
roi=(abs(dx)<=.50000001)&(abs(dy)<=1.30000001)
# Independent square pixel overlaps in physical sky coordinates.
W=np.clip(np.minimum(det[:,None]+outpix/2,x[None]+fine/2)-np.maximum(det[:,None]-outpix/2,x[None]-fine/2),0,None)
sigma=math.sqrt((.3/2.354820045)**2-outpix**2/12)
H5=hermgauss(5)
H23=hermgauss(23)


def image(a):
    blurred=gaussian_filter(a,sigma/fine,mode='constant',truncate=5)
    return (W@blurred@W.T)/outpix**2


def checked_input(branch,key,dtype):
    m=plan['buffers'][branch][key]
    b=(base/m['basename']).read_bytes()
    assert len(b)==m['bytes'] and sha256(b).hexdigest()==m['sha256']
    return np.frombuffer(b,dtype=dtype)


def checked_native(name,kind):
    p=base/(name+'-'+kind+'.f32')
    raw=p.read_bytes()
    assert sha256(raw).hexdigest()==caps[name][kind+'SHA']
    return np.frombuffer(raw,'<f4').reshape(n,n,4)[::-1].astype(float)


def norm(v,denom):
    return float(np.sum(np.abs(v[roi]))/denom)


def calculation(branch):
    proj=checked_input(branch,'projected','<u4').reshape(-1,20)
    cl=checked_input(branch,'projected_clear','<u4').reshape(-1,20)
    assert np.array_equal(np.flatnonzero(proj.ravel()!=cl.ravel()),[7])
    assert sum(np.count_nonzero(proj[1:,i]&65535) for i in (7,))==0
    assert not np.any(proj[0,16:19])
    entries=checked_input(branch,'entries','<u4').reshape(-1,2)
    caps_=checked_input(branch,'caps','<u4')
    offsets=checked_input(branch,'offsets','<u4')
    depth={}; position={}
    for start,count in zip(offsets,caps_,strict=True):
        q=[tuple(map(int,row)) for row in entries[start:start+count]]
        assert q==sorted(q)
        ids=[slot for _,slot in q]
        assert ids.count(0)==1 and len(set(ids))==len(ids)
        veil=ids.index(0)
        for k,(z,slot) in enumerate(q):
            if slot in depth: assert depth[slot]==z and position[slot]==(k>veil)
            depth[slot]=z
            position[slot]=k>veil
    assert set(depth)==set(range(len(proj)))
    assert all(position[i]==(depth[i]>=depth[0]) for i in range(1,len(proj)))
    f=proj.view('<f4')
    screen_x,screen_y,screen_z=float(f[0,0]),-float(f[0,1]),-float(f[0,2])-4.
    sx0,sy0,sz0=[1./float(f[0,i]) for i in (4,9,14)]
    kappa=float(np.uint16(proj[0,7]&65535).view(np.float16))
    t_full=(kappa*sz0)*np.exp(-.5*(((xx-screen_x)/sx0)**2+((yy-screen_y)/sy0)**2))
    transmission=np.exp(-t_full)
    maps={k:np.zeros_like(xx) for k in ('finite5','finite23','whole','tie_error','non_tie_error',
                    'non_tie_within_1sigma','non_tie_within_2sigma','tie_all_foreground_delta','clear','mean_depth')}
    tie_slots=[]
    by_depth={'within_1sigma':0,'within_2sigma':0}

    def direct_factor(column,z,sz,rule):
        nodes,mas=rule
        ts=z+math.sqrt(2)*sz*nodes
        # The source-to-eye depth CDF is measured from literal eye z=-4, not from -infinity.
        # At these widths the Gaussian tail beyond the eye evaluates to zero in f64.
        cdf=.5*(erf((ts-screen_z)/(math.sqrt(2)*sz0))-erf((-4-screen_z)/(math.sqrt(2)*sz0)))
        gain=np.zeros_like(column)
        for wi,fi in zip(mas/math.sqrt(math.pi),cdf,strict=True):
            gain+=wi*np.exp(-column*fi)
        return gain

    for slot,row in enumerate(f[1:],1):
        x0,y0,z=float(row[0]),-float(row[1]),-float(row[2])-4
        sx,sy,sz=[1./float(row[i]) for i in (4,9,14)]
        box=(slice(*np.searchsorted(x,[y0-8*sy-1e-8,y0+8*sy+1e-8])),
             slice(*np.searchsorted(x,[x0-8*sx-1e-8,x0+8*sx+1e-8])))
        q=((xx[box]-x0)/sx)**2+((yy[box]-y0)/sy)**2
        weight=float(row[16])*sz*np.exp(-.5*q)*(q<=float(row[3]))
        f5=weight*direct_factor(t_full[box],z,sz,H5)
        f23=weight*direct_factor(t_full[box],z,sz,H23)
        whole=weight*transmission[box] if position[slot] else weight
        maps['finite5'][box]+=f5
        maps['finite23'][box]+=f23
        maps['whole'][box]+=whole
        maps['clear'][box]+=weight
        cdf=.5*(math.erf((z-screen_z)/(math.sqrt(2)*sz0))-math.erf((-4-screen_z)/(math.sqrt(2)*sz0)))
        maps['mean_depth'][box]+=weight*np.exp(-t_full[box]*cdf)
        by_depth['within_1sigma']+=int(abs(z-screen_z)<=sz0)
        by_depth['within_2sigma']+=int(abs(z-screen_z)<=2*sz0)
        tie=(depth[slot]==depth[0])
        if tie:
            tie_slots.append({'slot':slot,'x_world':x0+.25,'y':y0,'z':z,'tile_depth_code':depth[slot]})
            maps['tie_error'][box]+=whole-f23
            maps['tie_all_foreground_delta'][box]+=weight-whole
        else:
            maps['non_tie_error'][box]+=whole-f23
            if abs(z-screen_z)<=sz0:
                maps['non_tie_within_1sigma'][box]+=whole-f23
            if abs(z-screen_z)<=2*sz0:
                maps['non_tie_within_2sigma'][box]+=whole-f23
    em=checked_native(branch+'_A','emission')
    trans=checked_native(branch+'_A','transmission')
    clean=checked_native(branch+'_clear','emission')
    assert np.all(clean[...,3]==0)
    native_det=image(em[...,0])
    finite_det=image(maps['finite23'])
    old_dm=image(maps['whole'])
    saved=np.load(numeric/'local-inputs/manufactured-planes.npz')
    ref=float(np.sum(finite_det[roi]))
    assert norm(finite_det-saved[branch+'_packed_finite'],ref)<2e-7
    discrepancy=native_det-finite_det
    tie=image(maps['tie_error'])
    non=image(maps['non_tie_error'])
    fullerr=old_dm-finite_det
    assert np.max(np.abs(tie+non-fullerr))<1e-14
    res={k:norm(image(v),ref) for k,v in maps.items()
         if k in ('tie_error','non_tie_error','non_tie_within_1sigma','non_tie_within_2sigma')}
    for k in (.05,.15,.25,.35):
        m=roi & (abs(dx)<=k+1e-9)
        res[f'x_world_within_{k:.2f}_of_0.25_fraction_native_residual_L1']=float(
            abs(discrepancy[m]).sum()/abs(discrepancy[roi]).sum())
    return {
        'branch':branch,'native_tau_max_error':float(np.abs(em[...,3]-t_full).max()),
        'native_T_max_error':float(np.abs(trans[...,0]-transmission).max()),
        'native_projection_roi_relative_L1':norm(native_det-old_dm,ref),
        'native_clear_projection_roi_relative_L1':norm(image(clean[...,0])-image(maps['clear']),ref),
        'native_to_finite_roi_L1':norm(discrepancy,ref),
        'cpu_screen_ties_flip_roi_L1':norm(fullerr+image(maps['tie_all_foreground_delta']),ref),
        'cpu_perfect_finite_on_only_ties_roi_L1':norm(non,ref),
        'cpu_perfect_finite_on_only_nonties_roi_L1':norm(tie,ref),
        'centre_finite_column_roi_L1': norm(image(maps['mean_depth'])-finite_det,ref),
        'exploratory_correct_only_veil_near_sources': {
            band: {'source_count':by_depth[band],
                   'roi_L1':norm(non-image(maps['non_tie_'+band]),ref)}
            for band in ('within_1sigma','within_2sigma')},
        'five_to_23_hermite_relative_L1':norm(image(maps['finite5'])-finite_det,ref),
        'depth_ties':tie_slots,'decomposition':res,
    }

a,b=(checked_native(k+'_A','emission') for k in ('crossing','fixed_order'))
ta,tb=(checked_native(k+'_A','transmission') for k in ('crossing','fixed_order'))
assert np.array_equal(a[...,3],b[...,3]) and np.array_equal(ta[...,:3],tb[...,:3])
print(json.dumps({'native_cross_branch_tau_trans_exact':True,'native_sha':sha256((base/'native-report.json').read_bytes()).hexdigest(),
    'branches':[calculation(k) for k in ('crossing','fixed_order')]},indent=2))
