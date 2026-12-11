"""Observed manufacture residuals and explicit payload/fallback tradeoff."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
summary=json.loads((root/"summary.json").read_text())
images=np.load(root/"local-fixture/synthetic-images.npz")
stem="twelve_narrow_overlaps_"
q=(np.arange(129)-64)*.1
select_x=np.flatnonzero(abs(q)<=.75+1e-9)
select_y=np.flatnonzero(abs(q)<=.85+1e-9)
e=[q[select_x[0]]-.05+.25,q[select_x[-1]]+.05+.25,q[select_y[0]]-.05,q[select_y[-1]]+.05]
crop=np.ix_(select_y,select_x)
ex=images[stem+"exact"][crop]
coarse=images[stem+"uniform-packed-half"][crop]-ex
fine=images[stem+"fine-uniform-packed-half"][crop]-ex
v=max(np.max(np.abs(coarse)),np.max(np.abs(fine)))
fig,axs=plt.subplots(2,3,figsize=(10,7.3),constrained_layout=True)
t0=axs[0,0].imshow(ex,origin="lower",extent=e,cmap="magma",interpolation="nearest")
for a,img in zip(axs[0,1:],(coarse,fine)):
    e0=a.imshow(img,origin="lower",extent=e,cmap="RdBu_r",vmin=-v,vmax=v,interpolation="nearest")
for a,label in zip(axs[0],("Exact finite reference","0.10 depth, half residual","0.04 depth, half residual")):
    a.set_title(label,fontsize=9)
    a.set_xlabel("x (arcsec)")
    a.set_ylabel("y (arcsec)")
fig.colorbar(t0,ax=axs[0,0],location="bottom",shrink=.88,label="Surface brightness")
fig.colorbar(e0,ax=axs[0,1:],location="bottom",shrink=.82,label="Signed error, matching scale")
cases=["one_depth_needle","two_projected_needles","four_oblique_widths","eight_empty_corridors","twelve_narrow_overlaps"]
labels=["One needle","Two needles","Four oblique","Eight islands","Twelve overlaps"]
keys=["uniform-packed-half","fine-uniform-packed-half","adaptive-packed-half"]
cols=["#ad4160","#247493","#52a08a"]
fmt=["0.10 uniform","0.04 uniform","Adaptive + fallback"]
for i,(name,col,label) in enumerate(zip(keys,cols,fmt)):
    data=[summary["cases"][k]["formats"][name] for k in cases]
    x=np.arange(len(cases))+(i-1)*.22
    axs[1,0].bar(x,[a["max_error_pct_exact160"] for a in data],.20,color=col,label=label)
    axs[1,1].bar(x,[a["max_bytes"]/1024 for a in data],.20,color=col)
    axs[1,2].bar(x,[(a["max_build_owner_evaluations"]+a["max_fallback_owner_evaluations"])/summary["cases"][k]["direct_exact_five_owner_operations"]
                    for a,k in zip(data,cases)],.20,color=col)
for a,label in zip(axs[1],("Worst held L1 (%)","Serialized payload (KiB)","Build + fallback / direct-five")):
    a.set_ylabel(label)
    a.set_xticks(np.arange(len(cases)),labels,rotation=39,ha="right")
    a.grid(axis="y",alpha=.13)
axs[1,0].axhline(1.,ls="--",color="#666",lw=.75)
axs[1,2].axhline(1.,ls="--",color="#666",lw=.75)
axs[1,0].legend(frameon=False,fontsize=7)
fig.suptitle("Sparse tile-prefix witness · packed-half options",fontweight="bold")
fig.savefig(root/"tile-prefix.png",dpi=155,metadata={"Software":"matplotlib"})
