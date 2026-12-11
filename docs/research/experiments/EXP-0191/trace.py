"""Run preregistered EXP-0189 geometry on separately nominated EXP-0191 DEV labels."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

import prepare as prep
import geodesic_0189 as method

OUT=Path(__file__).resolve().parent
TARGET= np.stack((prep.GRID_X, prep.GRID_Y),axis=2)
method.TARGETS=TARGET
PRIMARY=(prep.R>=3800.)&(prep.R<=6240.)
BACKGROUNDS=(30,50,70)
LABELS={name:json.loads((OUT/f"anchors-{name}.json").read_text()) for name in ("reader1","reader2")}


def pose_map(pa,inc):
    p,i=np.deg2rad((pa,inc))
    return np.array([[np.sin(p), -np.cos(p)*np.cos(i)],
                     [np.cos(p), np.sin(p)*np.cos(i)]])


def background(array,valid,quantile):
    edges=np.arange(2700.,6460.,250.)
    xs=(edges[1:]+edges[:-1])/2
    bins=np.digitize(prep.R,edges)-1
    vals=np.array([np.quantile(array[(bins==b)&valid], quantile/100) for b in range(len(xs))])
    vals=gaussian_filter1d(vals,1.,mode="nearest")
    return np.interp(prep.R,xs,vals)


def sigma_proxy(array,valid):
    weights=gaussian_filter(valid.astype(float),1.)
    smoothed=gaussian_filter(np.where(valid,array,0.),1.)/np.maximum(weights,1e-12)
    residual=(array-smoothed)[valid & (weights>.995)]
    return float(1.4826*np.median(abs(residual-np.median(residual))))


def path_length(xy):
    return float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())


def overlap(a,b,beam):
    """Bidirectional nearest distance. Differences in requested extent stay explicit."""
    d1=cKDTree(b).query(a)[0]/beam
    d2=cKDTree(a).query(b)[0]/beam
    return {"a_within_one_beam_fraction":float((d1<=1.).mean()),
            "b_within_one_beam_fraction":float((d2<=1.).mean()),
            "bidirectional_median_beams":float(np.median(np.r_[d1,d2])),
            "bidirectional_p90_beams":float(np.quantile(np.r_[d1,d2],.9))}


def pitch_profile(path,beam):
    """Nonoverlapping arclength blocks. Sign follows each nominated path direction."""
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    phi=np.unwrap(np.arctan2(path[:,1],path[:,0]))
    radius=np.linalg.norm(path,axis=1)
    widths=3*beam
    rows=[]
    for start in np.arange(0.,length[-1]-widths+.001,widths):
        a,b=np.interp([start,start+widths],length,radius)
        az0,az1=np.interp([start,start+widths],length,phi)
        pitch=np.degrees(np.arctan2(b-a, .5*(a+b)*(az1-az0)))
        # Fold modulo 180 for orientation-invariant signed slope.
        rows.append(float((pitch+90.)%180.-90.))
    return rows


def figure(bundle,paths):
    fig,axes=plt.subplots(2,3,figsize=(13,8.2),sharex=True,sharey=True)
    for row,beam in enumerate((200,220)):
        for ax,name in zip(axes[row],prep.PLOTS):
            array=bundle[f"{beam}/{name}/nominal/values"]
            valid=bundle[f"{beam}/nominal_mask"] & PRIMARY
            lo,hi=np.quantile(array[valid],[.1,.985])
            stretch=np.arcsinh(5*np.clip((array-lo)/(hi-lo),0.,1.))/np.arcsinh(5)
            ax.imshow(np.ma.masked_where(~valid,stretch),origin="lower",cmap="gray",
                extent=[prep.AZ[0]/1000,prep.AZ[-1]/1000,prep.AZ[0]/1000,prep.AZ[-1]/1000],vmin=0,vmax=1)
            for reader,color in (("reader1","#faaa31"),("reader2","#73c8fb")):
                for name_l,desc in LABELS[reader][name[:3]].items():
                    a=np.array([desc["start"],desc["end"]])
                    ax.scatter(*a.T,color=color,s=7,zorder=2)
                    key=(beam,name,"nominal","common",50,reader,name_l)
                    if (p:=paths.get(key)) is not None:
                        ax.plot(*p.T/1000,c=color,lw=1.)
            ax.set_title(f"{name.upper()} · {beam} pc")
            ax.set_xlim(-6.3,6.3); ax.set_ylim(-6.3,6.3)
            ax.set_aspect("equal")
    fig.supxlabel("Disk x (kpc) · orange reader 1 · blue reader 2")
    fig.supylabel("Disk y (kpc)")
    fig.tight_layout()
    fig.savefig(OUT/"trace-overlay.png",dpi=132)
    plt.close(fig)


def main():
    with np.load(OUT/"admitted-arrays.npz") as archive:
        arrays={k:archive[k] for k in archive.files}
    report={"trace":{},"cross_reader":{},"cross_band":{},"cross_beam":{},"branches":{}}
    paths={}
    for beam in (200,220):
        for name in prep.PLOTS:
            pa,inc=(prep.phase.PA,prep.phase.INC) if name.startswith("m51") else (prep.source.M61_PA,prep.source.M61_INC)
            initial=pose_map(pa,inc)
            width=beam/np.cos(np.deg2rad(inc))
            for pose,(pa_new,inc_new) in zip(prep.POSES,prep.variants(pa,inc)):
                pose_matrix=np.linalg.solve(pose_map(pa_new,inc_new),initial)
                covariance_inverse=np.linalg.inv(pose_matrix)
                vals=arrays[f"{beam}/{name}/{pose}/values"]
                own=arrays[f"{beam}/{name}/{pose}/valid"]
                noise=sigma_proxy(vals,own)
                masks={"strict":arrays[f"{beam}/all_pose_mask"]&own&PRIMARY}
                if pose=="nominal":
                    masks.update({"own":own&PRIMARY,"common":arrays[f"{beam}/nominal_mask"]&own&PRIMARY})
                for q in BACKGROUNDS:
                    net=vals-background(vals,own,q)
                    for mask_name,valid in masks.items():
                        for reader in LABELS:
                            for name_l,desc in LABELS[reader][name[:3]].items():
                                anchors=np.array([desc["start"],desc["end"]])*1000 @ pose_matrix.T
                                directions=np.array([desc["start_forward"],desc["end_forward"]]) @ pose_matrix.T
                                directions=directions/np.linalg.norm(directions,axis=1)[:,None]
                                metrics,trace=method.solve(net,valid,noise,width,anchors,directions)
                                metrics["post_psf_high_frequency_sigma_proxy"]=noise
                                metrics["valid_area_fraction"]=float(valid[PRIMARY].mean())
                                metrics["anchor_radii_kpc"]= (np.linalg.norm(anchors,axis=1)/1000).tolist()
                                if trace is not None:
                                    metrics["length_pc"]=path_length(trace)
                                    trace=trace @ covariance_inverse.T
                                    metrics["pitch_deg_three_beam_blocks"]=pitch_profile(trace,width)
                                key=(beam,name,pose,mask_name,q,reader,name_l)
                                paths[key]=trace
                                report["trace"]["/".join(map(str,key))]=metrics
                        if name=="m61r":
                            for reader,d in LABELS.items():
                                for main,sub in d["branch_pair"]:
                                    base=(beam,name,pose,mask_name,q,reader)
                                    a,b=paths[base+(main,)],paths[base+(sub,)]
                                    root=np.array(d["m61"][main]["start"])*1000
                                    report["branches"]["/".join(map(str,base))]=method.connected(a,b,width,root)
                print(beam,name,pose,flush=True)
    for k,a in paths.items():
        beam,name,pose,mask,q,reader,label=k
        if a is None:
            continue
        pa,inc=(prep.phase.PA,prep.phase.INC) if name.startswith("m51") else (prep.source.M61_PA,prep.source.M61_INC)
        width=beam/np.cos(np.deg2rad(inc))
        key="/".join(map(str,k))
        if reader=="reader1" and (b:=paths.get(k[:5]+("reader2",label))) is not None:
            report["cross_reader"][key]=overlap(a,b,width)
        if name=="m51r" and (b:=paths.get((beam,"m51i",*k[2:]))) is not None:
            report["cross_band"][key]=overlap(a,b,width)
        if beam==200 and (b:=paths.get((220,*k[1:]))) is not None:
            report["cross_beam"][key]=overlap(a,b,1.10*width)
    report["manifest"]={name:method.digest(OUT/name) for name in
        ("protocol.md","anchors-reader1.json","anchors-reader2.json","prepare.py","nomination-200.png",
        "nomination-220.png","trace.py","input-manifest.json","geodesic_0189.py","admitted-arrays.npz")}
    figure(arrays,paths)
    (OUT/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
