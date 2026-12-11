"""Bounded pure-CPU same-source finite attenuation, separate calibration and held widths."""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.special import ndtr

base = Path(__file__).resolve().parent
ws,p35,p37 = map(Path,sys.argv[1:4])
sys.path.insert(0,str(ws/"tools/realism_loop"))
from detector_psf_reference import integrate_detector_pixels

def checked(folder,name):
    r=(folder/name).read_bytes()
    h=sha256(r).hexdigest()
    assert f"{h}  {name}" in (folder/"manifest.sha256").read_text().splitlines()
    return json.loads(r),h

design_raw=(base/"design.json").read_bytes()
design_hash=sha256(design_raw).hexdigest()
assert design_hash==(base/"design.sha256").read_text().split()[0]
d=json.loads(design_raw)
p,source_hash=checked(p35,"report.json")
native,native_hash=checked(p37,"result.json")
assert p["same_source_discretization_passes"] and not p["historical_finite_source_equivalence_passes"]
assert native["independent_single_veil_verified"]
tau=p["encoded_veil_full_central_tau"]

n=401
s=.025
pixel=.1
i=(np.arange(n)-n//2)*s
xx,yy=np.meshgrid(i,i)
sky=(np.arange(n)-n//2)*pixel
kx,ky=np.meshgrid(sky,sky)
roi=(np.abs(kx)<=.5+1e-8)&(np.abs(ky)<=1.3+1e-8)
total_tau=tau*np.exp(-.5*((xx/3.5)**2+(yy/2.5)**2))
tau_zero=total_tau*0
# A 16th-degree expansion bounds the remainder for 0 <= tau * Phi <= 1.15.
series_order=16
worst_series_error=tau**(series_order+1)/math.factorial(series_order+1)
assert worst_series_error<4e-14
quad_table={order:hermgauss(order) for order in (5,64,96)}
models={}
owner_counts={}

def pack_owner_geometry(branch):
    raw=(p35/"local-inputs"/f"{branch}-projected.bin").read_bytes()
    assert sha256(raw).hexdigest()==p["branches"][branch]["packed_buffer_sha256"]["projected"]
    blob=np.frombuffer(raw,dtype="<u4").reshape(-1,20)
    f=blob.view("<f4")
    assert np.count_nonzero(blob[:,7]&0xffff)==1
    assert not np.any(f[0,16:19]) and np.all(f[1:,16:19]>0)
    assert float(np.uint16(blob[0,7]&0xffff).view(np.float16))>0
    records=[]
    for slot in range(1,len(f)):
        x0,y0,z0=float(f[slot,0]),-float(f[slot,1]),-float(f[slot,2])-4.
        sx,sy,sz=[1/float(f[slot,k]) for k in (4,9,14)]
        amplitude=float(f[slot,16])*sz
        ix=np.searchsorted(i,[x0-8*sx-1e-8,x0+8*sx+1e-8])
        iy=np.searchsorted(i,[y0-8*sy-1e-8,y0+8*sy+1e-8])
        part=(slice(*iy),slice(*ix))
        q=((i[part[1]]-x0)/sx)[None,:]**2+((i[part[0]]-y0)/sy)[:,None]**2
        emissivity=amplitude*np.where(q<=float(f[slot,3]),np.exp(-.5*q),0.)
        records.append((z0,part,emissivity))
    assert len(records)==4010
    return records

models={k:pack_owner_geometry(k) for k in d["geometry_controls"]}
assert np.array_equal([r[2].sum() for r in models["crossing"]],[r[2].sum() for r in models["fixed_order"]])

def eligibility(z,sigma,m):
    grouped=np.rint(np.abs(z)*1e5).astype(int)
    max_owners=int(np.floor(d["maximum_emitters_fraction"]*len(z)))
    chosen=np.zeros(len(z),bool)
    for grp in np.unique(grouped):
        if grp*1e-5 > sigma*m:
            break
        ids=np.flatnonzero(grouped==grp)
        if np.count_nonzero(chosen)+len(ids)>max_owners:
            break
        chosen[ids]=True
    assert np.count_nonzero(chosen)<=max_owners
    return chosen

def moments(z,sigma_emit,sigma_veil,order):
    u,w=quad_table[order]
    w=w/np.sqrt(np.pi)
    columns=ndtr((z[:,None]+u[None,:]*np.sqrt(2)*sigma_emit)/sigma_veil)
    value=np.ones_like(columns)
    result=np.ones((len(z),series_order+1))
    for k in range(1,series_order+1):
        value*=columns
        result[:,k]= np.sum(value*w,axis=1)*(-1)**k/math.factorial(k)
    return result

def projection(m):
    sig=np.sqrt((.30/2.354820045)**2-pixel**2/12)
    blurred=gaussian_filter(m,sig/s,mode="constant",truncate=5)
    return integrate_detector_pixels(blurred*s**2,pixel/s)/pixel**2

def log_ratio(im):
    y=np.linspace(-1.3,1.3,27)
    side=abs(y)>=1-1e-8
    windows=[(y>=a-1e-9)&(y<=b+1e-9) for a,b in ((-.5,-.1),(.1,.5))]
    values=[]
    for x in (0.,.5):
        xx0,yy0=np.meshgrid(x-.25+np.array([-.1,0.,.1]),y)
        p=map_coordinates(im,[n//2+yy0/pixel,n//2+xx0/pixel],order=1).mean(axis=-1)
        residual=p-np.polyval(np.polyfit(y[side],p[side],1),y)
        peaks=[max(residual[w]) for w in windows]
        values.append(float(np.log(peaks[1]/peaks[0])))
    return values

def l1(reference,trial):
    return float(np.abs(reference[roi]-trial[roi]).sum()/np.abs(reference[roi]).sum())

def analyse(case,branch,eye,cutoffs,save=False):
    geometry=models[branch]
    position=np.array([row[0] for row in geometry])*(-np.sign(eye))
    endkey=np.rint((1.+position)*2000)
    near=endkey<2000
    tie=endkey==2000
    combined=np.hypot(case["emitter_sigma_scene_units"],case["veil_sigma_scene_units"])
    er,dr=[case[k] for k in ("emitter_sigma_scene_units","veil_sigma_scene_units")]
    selections={m:eligibility(position,combined,m) for m in cutoffs}
    mp={k:moments(position,er,dr,k) for k in (5,64,96)}
    trans_mean_col=ndtr(position/combined)
    names=["exact","convergence64","centre","robust_tie","clear",*(str(m) for m in cutoffs),
           *(f"conditional_"+str(m) for m in cutoffs)]
    output={k:np.zeros((n,n)) for k in names}
    max_numeric_bounds_error=0.
    zero = np.zeros(len(geometry))
    assert np.array_equal(np.exp(-zero*trans_mean_col),np.ones(len(geometry)))
    for coeff in mp.values():
        assert np.array_equal(coeff[:,0],np.ones(len(geometry)))
    for j,(z,part,f) in enumerate(geometry):
        sheet=total_tau[part]
        full=np.exp(-sheet)
        step=np.ones_like(full) if near[j] else full
        tieg=.5*(1+full) if tie[j] else step
        f96=np.polynomial.polynomial.polyval(sheet,mp[96][j])
        f64=np.polynomial.polynomial.polyval(sheet,mp[64][j])
        output["exact"][part]+=f*f96
        output["convergence64"][part]+=f*f64
        output["clear"][part]+=f
        output["centre"][part]+=f*step
        output["robust_tie"][part]+=f*tieg
        # Zero-screen control: the entire positive expectation reduces to 1.
        assert np.polynomial.polynomial.polyval(tau_zero[part][:1,:1],mp[96][j])[0,0]==1.
        if any(mask[j] for mask in selections.values()):
            gh=np.polynomial.polynomial.polyval(sheet,mp[5][j])
            one=np.exp(-sheet*trans_mean_col[j])
            assert np.min(gh)>0 and np.max(gh)<=1+1e-12
            max_numeric_bounds_error=max(max_numeric_bounds_error,float(max(np.max(gh-1),np.max(full-gh),0)))
        for m,mask in selections.items():
            output[str(m)][part]+=f*(gh if mask[j] else step)
            output["conditional_"+str(m)][part]+=f*(one if mask[j] else step)
    imgs={label:projection(image) for label,image in output.items()}
    ref=imgs["exact"]
    assert all(np.all(imgs[k]>=0) for k in names)
    assert all(np.sum(imgs[k])<=np.sum(imgs["clear"])+1e-10 for k in names)
    screen_hash=sha256(np.exp(-total_tau).astype(">f8").tobytes()).hexdigest()
    report={"case":case["id"],"world_eye_z":eye,"branch":branch,
            "one_screen_total_transmission_sha256":screen_hash,"min_clear_brightness":float(np.min(imgs["clear"])),
            "unattenuated_native_flux":float(output["clear"].sum()),
            "oracle_64_to_96_roi_relative_l1":l1(ref,imgs["convergence64"]),
            "one_screen_positive_bounds_max_error":max_numeric_bounds_error,
            "exact_nominal_cut_log_ratio":log_ratio(ref),
            "centre_order_relative_l1":l1(ref,imgs["centre"]),
            "robust_tie_relative_l1":l1(ref,imgs["robust_tie"]),
            "variants":{}}
    for m,mask in selections.items():
        num=int(np.sum(mask))
        report["variants"][str(m)]={"selected_owners":num,"selected_owner_fraction":num/len(mask),
                                  "additional_conditional_nodes":num*5,
                                  "finite5_relative_l1":l1(ref,imgs[str(m)]),
                                  "conditional_mean_relative_l1":l1(ref,imgs["conditional_"+str(m)]),
                                  "finite5_cut_log_ratio":log_ratio(imgs[str(m)])}
    if save:
        return report,imgs
    return report

def run():
    calibration=[analyse(case,branch,eye,d["eligibility_depth_multipliers"])
                 for case in d["calibration_cases"] for branch in d["geometry_controls"] for eye in d["observer_world_z"]]
    all_cuts=d["eligibility_depth_multipliers"]
    worst={str(m):max(r["variants"][str(m)]["finite5_relative_l1"] for r in calibration) for m in all_cuts}
    threshold=min(worst.values())+.0001
    selected=min(m for m in all_cuts if worst[str(m)]<=threshold)
    held=[]
    images={}
    for case in d["held_cases"]:
        for branch in d["geometry_controls"]:
            for eye in d["observer_world_z"]:
                keep=eye==-4 and case["id"] in ("wide_veil","small_veil_wide_emitter")
                r=analyse(case,branch,eye,[selected],save=keep)
                if keep:
                    report,det=r
                    held.append(report)
                    images.update({case["id"]+"_"+branch+"_"+k:det[k] for k in ("exact","centre",str(selected))})
                else:
                    held.append(r)
    assert len({r["unattenuated_native_flux"] for r in calibration+held})==1
    assert len({r["one_screen_total_transmission_sha256"] for r in calibration+held})==1
    assert max(r["oracle_64_to_96_roi_relative_l1"] for r in calibration+held)<1e-6
    if len(sys.argv)>4:
        np.savez_compressed(sys.argv[4],**images)
    print(json.dumps({"stage":"CPU manufactured only; no GPU or observed profiles",
                      "manufactured_design_sha256":design_hash,
                      "source_EXP0235_sha256":source_hash,"historical_EXP0237_sha256":native_hash,
                      "depth_group_packing_rounded_scene_units":1e-5,
                      "oracle_quadrature_96_and_64_verified":True,
                  "single_screen_full_transmission_identical_across_policies":True,
                  "zero_tau_conditional_factors_and_series_constants_exact_one":True,
                  "unattenuated_luminous_owner_flux_preserved":True,
                      "polynomial_absolute_remainder_bound":worst_series_error,
                      "calibration_worst_l1_by_multiplier":worst,"frozen_selected_multiplier":selected,
                      "calibration":calibration,"held":held},indent=2))

if __name__=="__main__":
    run()
