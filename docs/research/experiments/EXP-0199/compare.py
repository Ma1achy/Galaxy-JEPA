"""Compare fixed global/local support rules on paired admitted-background injections."""
from pathlib import Path
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree

from patches import LOCAL, STEP,BEAMS,X,Y,sha
import shared_solver as method

OUT=Path(__file__).resolve().parent
method.TARGETS=LOCAL
CASES=("attached","attached_compact","detached","detached_compact","occluded")
CONTRASTS=(.75,1.5,3.)
PARENT=np.array([[-1030.,-270.],[1015.,-270.]])
CHILD=np.array([[-860.,-270.],[950.,580.]])
DIRECTIONS=np.array([[1.,0.],[1.,0.]])
SY,SX=np.indices(LOCAL.shape[:2],dtype=float)


def smooth(x):
    u=np.clip(x,0.,1.)
    return u*u*(3.-2.*u)


def y_child(x):
    return -270.+850.*smooth((x+860.)/1140.)


def make_injection(case,beam,phi,inc):
    margin=12
    xs=np.arange(X[0]-margin*STEP,X[-1]+(margin+1)*STEP,STEP)
    ys=np.arange(Y[0]-margin*STEP,Y[-1]+(margin+1)*STEP,STEP)
    ax,ay=np.meshgrid(xs,ys,indexing="xy")
    parent_line=np.exp(-.5*((ay+270.)/83.)**2)
    child_line=np.exp(-.5*((ay-y_child(ax))/83.)**2)
    child_line*=parent_line.sum(axis=0)/child_line.sum(axis=0)
    transfer=.56*smooth((ax+860.)/475.)
    if case.startswith("detached"):
        transfer*=smooth((ax-45.)/185.)
    source=(1.-transfer)*parent_line+transfer*child_line
    source_debit_error=float(np.max(np.abs(source.sum(axis=0)-parent_line.sum(axis=0))/parent_line.sum(axis=0)))
    if case.endswith("compact"):
        sx,sy=(-466.,255.) if case=="attached_compact" else (-300.,120.)
        source+=4.8*np.exp(-.5*((ax-sx)**2+(ay-sy)**2)/36.**2)
    p=np.deg2rad(phi)
    local_to_disk=np.array([[-np.sin(p),np.cos(p)],[np.cos(p),np.sin(p)]])
    factor=beam/2.354820045
    cov=local_to_disk.T @ np.diag([factor**2,(factor/np.cos(np.deg2rad(inc)))**2]) @ local_to_disk
    delta=np.arange(-margin,margin+1)*STEP
    coords=np.stack(np.meshgrid(delta,delta,indexing="xy"),axis=-1)
    kernel=np.exp(-.5*np.einsum("...i,ij,...j->...",coords,np.linalg.inv(cov),coords))
    kernel/=kernel.sum()
    convolved=fftconvolve(source,kernel,mode="same")[margin:-margin,margin:-margin]
    valid=np.ones(convolved.shape,dtype=bool)
    if case=="occluded":
        valid &= ~((LOCAL[...,0]>=-80.) & (LOCAL[...,0]<=305.) & (LOCAL[...,1]>40.))
    return convolved,valid,source_debit_error


def sample(field,dy,dx,order=1):
    return map_coordinates(field,(SY+dy,SX+dx),order=order,mode="constant",cval=0.)


def normal_prominence(data,valid,beam):
    score=np.full(data.shape,-np.inf)
    mask=valid.astype(float)
    data=np.where(valid,data,0.)
    for angle in np.arange(12)*np.pi/12.:
        tangent=np.array([np.cos(angle),np.sin(angle)])*beam/STEP
        normal=np.array([-np.sin(angle),np.cos(angle)])*.70*beam/STEP
        evidence=np.full(data.shape,np.inf)
        for distance in (-.30,0.,.30):
            mid=distance*tangent
            center,left,right=(mid,mid-normal,mid+normal)
            levels=[sample(data,v[1],v[0]) for v in (center,left,right)]
            eligible=np.logical_and.reduce([sample(mask,v[1],v[0])>=.995 for v in (center,left,right)])
            evidence=np.minimum(evidence,np.where(eligible,levels[0]-np.maximum(levels[1],levels[2]),-np.inf))
        score=np.maximum(score,evidence)
    return score


def noise_proxy(data,valid):
    weighted=gaussian_filter(valid.astype(float),1.)
    smooth=gaussian_filter(np.where(valid,data,0.),1.)/np.maximum(weighted,1e-12)
    delta=(data-smooth)[valid & (weighted>=.995)]
    return float(1.4826*np.median(abs(delta-np.median(delta))))


def root_excluded_p90(path,anchor,beam,child=False):
    if path is None:
        return None
    x=np.linspace(-1190.,1190.,501)
    center=y_child(x) if child else np.full(len(x),-270.)
    d=cKDTree(np.column_stack((x,center))).query(path)[0]
    eligible=np.linalg.norm(path-anchor,axis=1)>beam
    return float(np.quantile(d[eligible],.90)/beam) if eligible.any() else None


def evaluate(data,valid,noise,beam,budget,case,algorithm,record):
    positive=data[valid & (data>0)]
    scale=max(float(np.quantile(positive,.9)),1e-8) if positive.size else max(4*noise,1e-8)
    if algorithm=="global":
        threshold=max(.07*float(data[valid].max()),4*noise)
        support=valid & (data>=threshold)
    else:
        threshold=max(4*noise,.20*budget)
        support=valid & (normal_prominence(data,valid,beam)>=threshold)
    m,primary=method.solve(data,valid,noise,beam,PARENT,DIRECTIONS,support,scale)
    n,child=method.solve(data,valid,noise,beam,CHILD,DIRECTIONS,support,scale)
    geom=method.connected(primary,child,beam,CHILD[0])
    p_err=root_excluded_p90(primary,CHILD[0],beam)
    c_err=root_excluded_p90(child,CHILD[0],beam,child=True)
    parent_faithful=p_err is not None and p_err <= .75
    if case.startswith("attached"):
        if parent_faithful and geom["attached"] and c_err is not None and c_err <= .75:
            status="true_positive"
        elif geom["attached"]:
            status="unknown_wrong_route"
        else:
            status="unknown_positive_missing_connectivity"
    elif case=="occluded":
        if parent_faithful and child is None:
            status="correct_abstention"
        elif geom["attached"]:
            status="false_attachment"
        elif child is not None:
            status="unknown_mask_unfaithful_child"
        else:
            status="unknown_mask_unfaithful_parent"
    elif geom["attached"]:
        status="false_attachment"
    elif child is not None:
        status="correct_nonattachment_supported_child"
    elif parent_faithful:
        status="correct_nonattachment_child_unavailable"
    else:
        status="unknown_negative_parent_unavailable"
    return {"status":status,"parent":m["reason"],"child":n["reason"],
            "parent_error_p90_beams":p_err,"child_error_p90_beams":c_err,
            "connected":geom,"support_threshold":threshold,
            "valid_pixel_fraction_available":float(support[valid].mean())}, (data,valid,support,primary,child)


def show_examples(art):
    fig,axs=plt.subplots(3,5,figsize=(13,7),sharex=True,sharey=True)
    for ax, (title, (image,valid,support,path1,path2)) in zip(axs.flat,art.items()):
        lo,hi=np.quantile(image[valid],[.05,.98])
        ax.imshow(np.ma.masked_where(~valid,image),origin="lower",extent=[X[0]/1000,X[-1]/1000,Y[0]/1000,Y[-1]/1000],
                  cmap="gray",vmin=lo,vmax=hi)
        ax.contour(X/1000,Y/1000,support.astype(float),levels=[.5],colors="#80ad90",linewidths=.32)
        for path,color in ((path1,"#f4aa2e"),(path2,"#68dbfc")):
            if path is not None:
                ax.plot(*path.T/1000,color=color,lw=1.05)
        ax.set_title(title,fontsize=8.4)
        ax.set_aspect("equal")
    for ax in axs.flat[len(art):]:
        ax.set_visible(False)
    fig.supxlabel("Tangential patch coordinate (kpc)")
    fig.supylabel("Radial patch coordinate (kpc)")
    fig.tight_layout()
    fig.savefig(OUT/"held-in-example.png",dpi=130)
    plt.close(fig)


def summarize(rows):
    output={}
    for pid in sorted({k.split("/")[0] for k in rows}):
        subset={k:v for k,v in rows.items() if k.startswith(pid+"/")}
        variants=Counter()
        differences=Counter()
        for name,entry in subset.items():
            global_result,local_result=entry["global"]["status"],entry["local"]["status"]
            variants[("global",global_result)]+=1
            variants[("local",local_result)]+=1
            if global_result != local_result:
                differences[(global_result,local_result)]+=1
        output[pid]={"split":next(iter(subset.values()))["split"],
                     "pairs":len(subset),"methods":{f"{b}/{s}":n for (b,s),n in sorted(variants.items())},
                     "changed_status":{f"{g} -> {l}":n for (g,l),n in sorted(differences.items())}}
    return output


def main():
    manifest=json.loads((OUT/"patch-manifest.json").read_text())
    rows,art={},{}
    budget_error=[]
    with np.load(OUT/"patches.npz") as data:
        for band,patches in manifest["selected"].items():
            inc=22. if band=="m51r" else 23.5
            for patch in patches:
                pid=patch["id"]
                bas=data[f"{pid}/200/residual"]
                valid200=data[f"{pid}/200/valid"]
                budget=float(np.subtract(*np.quantile(bas[valid200],[.9,.1])))
                for beam in BEAMS:
                    bg=data[f"{pid}/{beam}/residual"]
                    real_valid=data[f"{pid}/{beam}/valid"]
                    if beam==200 and pid in ("m51r-00","m61r-00"):
                        art[f"{pid} clean background"]=(bg,real_valid,np.zeros_like(real_valid),None,None)
                    noise=noise_proxy(bg,real_valid)
                    beam_disk=beam/np.cos(np.deg2rad(inc))
                    for case in CASES:
                        source,injected_valid,flux_error=make_injection(case,beam,patch["azimuth_deg"],inc)
                        budget_error.append(flux_error)
                        valid=real_valid&injected_valid
                        for contrast in CONTRASTS:
                            inp=bg+contrast*budget*source
                            key=f"{pid}/{beam}/{case}/{contrast}"
                            result=rows[key]={"split":patch["split"],"background_sigma_proxy":noise,
                                              "background_q90_p10":budget}
                            for algorithm in ("global","local"):
                                one,panel=evaluate(inp,valid,noise,beam_disk,budget,case,algorithm,patch)
                                result[algorithm]=one
                                if pid=="m51r-00" and beam==200 and contrast==1.5:
                                    art[f"{case} · {algorithm}"]=panel
    out={"rows":rows,"patch_metrics":summarize(rows),
         "maximum_pre_psf_column_flux_error_before_explicit_compact_addition":max(budget_error),
         "hashes":{p:sha(OUT/p) for p in ("protocol.md","implementation-freeze.md","patch-manifest.json",
              "patches.npz","patches.py","shared_solver.py","compare.py")}}
    (OUT/"report.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    show_examples(art)


if __name__=="__main__":
    main()
