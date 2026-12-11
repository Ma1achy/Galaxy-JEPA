"""Passive endpoint diagnostics for EXP-0191, without changing the trace solver."""
from pathlib import Path
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

import trace

OUT=Path(__file__).resolve().parent
STATS={}
ELIGIBILITY=[]
RATIOS=[]
with np.load(OUT/"admitted-arrays.npz") as f:
    for beam in (200,220):
        for name in trace.prep.PLOTS:
            width=beam/np.cos(np.deg2rad(trace.prep.phase.INC if name.startswith("m51") else trace.prep.source.M61_INC))
            vals=f[f"{beam}/{name}/nominal/values"]
            own=f[f"{beam}/{name}/nominal/valid"]
            box=f[f"{beam}/nominal_mask"] & own & trace.PRIMARY
            sigma=trace.sigma_proxy(vals,own)
            for q in trace.BACKGROUNDS:
                residual=vals-trace.background(vals,own,q)
                peak=float(residual[box].max())
                ix=np.argwhere(box)[int(np.argmax(residual[box]))]
                peak_xy=trace.TARGET[tuple(ix)].tolist()
                floor=max(.07*peak,4*sigma)
                chosen=box & (residual>=floor)
                candidates=cKDTree(trace.TARGET[chosen])
                RATIOS.append(.07*peak/(4*sigma))
                key=f"{beam}/{name}/{q}"
                STATS[key]={"geodesic_floor":floor,"retained_valid_pixel_fraction":float(chosen.sum()/box.sum()),
                            "global_peak_kpc":(np.array(peak_xy)/1000).tolist(),
                            "peak_over_positive_p99":peak/float(np.quantile(residual[box & (residual>0)],.99)),
                            "peak_support_rule_to_noise_rule":RATIOS[-1],"endpoints":{}}
                for reader,data in trace.LABELS.items():
                    for label,d in data[name[:3]].items():
                        points=np.array([d["start"],d["end"]])*1000
                        ds=candidates.query(points)[0]
                        stats={}
                        for k,a,e in zip(("start","end"),points,ds):
                            neighbourhood=(np.linalg.norm(trace.TARGET-a,axis=2)<=.4*width)&box
                            if not neighbourhood.any():
                                reason="masked_or_aperture_excluded"
                            elif not np.any(neighbourhood & chosen):
                                reason="within_valid_footprint_but_below_signal_floor"
                            else:
                                reason="signal_supported"
                            observed=residual[neighbourhood]
                            stats[k]={"reason":reason,"nearest_eligible_fwhm":float(e/width),
                                      "local_peak_to_floor":float(observed.max()/floor) if len(observed) else None}
                            ELIGIBILITY.append(reason)
                        STATS[key]["endpoints"][f"{reader}/{label}"]=stats

    # Inspect the only trace that returned under nominal common support at q=30.
    beam,name=220,"m61r"
    image=f[f"{beam}/{name}/nominal/values"]
    own=f[f"{beam}/{name}/nominal/valid"]
    keep=f[f"{beam}/nominal_mask"] & trace.PRIMARY
    p=trace.LABELS["reader1"]["m61"]["west_inner_approach"]
    anchor=np.array([p["start"],p["end"]])*1e3
    tangent=np.array([p["start_forward"],p["end_forward"]])
    tangent=tangent/np.linalg.norm(tangent,axis=1)[:,None]
    noise=trace.sigma_proxy(image,own)
    net=image-trace.background(image,own,30)
    width=beam/np.cos(np.deg2rad(trace.prep.source.M61_INC))
    m,xy=trace.method.solve(net,keep,noise,width,anchor,tangent)
    xv=trace.prep.AZ/1000.
    extent=[xv[0],xv[-1],xv[0],xv[-1]]
    fig,axs=plt.subplots(1,2,figsize=(8.5,4.5),sharex=True,sharey=True)
    for ax,array,title in zip(axs,(image,net),("Original continuum","30th-percentile pedestal residual")):
        local=keep&(trace.prep.GRID_X<-1000)&(trace.prep.GRID_Y<-1200)&(trace.prep.GRID_Y>-4600)&(trace.prep.GRID_X>-5150)
        low,high=np.quantile(array[local],[.05,.98])
        ax.imshow(np.ma.masked_where(~keep,array),origin="lower",extent=extent,cmap="gray",vmin=low,vmax=high)
        ax.plot(*xy.T/1000,color="#faaa31",lw=1.3)
        ax.scatter(*anchor.T/1000,s=11,c="#73c8fb")
        ax.set_title(title)
        ax.set_xlim(-5.15,-1.1)
        ax.set_ylim(-4.6,-1.2)
        ax.set_aspect("equal")
    fig.supxlabel("M61 disk x (kpc) · 220 pc · one conditional trace")
    fig.supylabel("Disk y (kpc)")
    fig.tight_layout()
    fig.savefig(OUT/"m61-single-trace.png",dpi=132)
    plt.close(fig)

out={"nominal_common_endpoint_categories":Counter(ELIGIBILITY),
     "global_peak_to_noise_rule": [float(min(RATIOS)),float(max(RATIOS))],
     "fields":STATS}
(OUT/"eligible-endpoints.json").write_text(json.dumps(out,indent=2)+"\n")
print(out["nominal_common_endpoint_categories"],out["global_peak_to_noise_rule"])
