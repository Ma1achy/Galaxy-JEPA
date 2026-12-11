"""Visualize matched pure-synthetic held transport residuals and worst-case errors."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
doc=json.loads((root/"report.json").read_text())
key=str(doc["frozen_selected_multiplier"])
ranges=np.load(root/"private-images.npz")
n=401
axis=(np.arange(n)-n//2)*.1
yidx=np.flatnonzero(abs(axis)<=1.1+1e-8)
xidx=np.flatnonzero(abs(axis)<=.65+1e-8)
extent=[axis[xidx[0]]-.05+.25,axis[xidx[-1]]+.05+.25,axis[yidx[0]]-.05,axis[yidx[-1]]+.05]
c=tuple(np.ix_(yidx,xidx))
base="wide_veil_fixed_order_"
exact=ranges[base+"exact"][c]
centre=ranges[base+"centre"][c]
candidate=ranges[base+key][c]
zero=np.max(np.abs(centre-exact))
fig,ax=plt.subplots(2,3,figsize=(10,6.8),constrained_layout=True)
im=ax[0,0].imshow(exact,origin="lower",extent=extent,cmap="magma",interpolation="nearest")
ax[0,0].set_title("Finite oracle")
for q,a,title in ((ax[0,1],centre-exact,"Centre-order error"),(ax[0,2],candidate-exact,"Five-node error")):
    res=q.imshow(a,origin="lower",extent=extent,cmap="RdBu_r",vmin=-zero,vmax=zero,interpolation="nearest")
    q.set_title(title)
for q in ax[0]:
    for x,v in ((0.,":"),(.5,"--")):
        q.axvline(x,color="#555" if q is not ax[0,0] else "#ddd",lw=.75,ls=v)
    q.set_xlabel("x (arcsec)")
ax[0,0].set_ylabel("y (arcsec)")
fig.colorbar(im,ax=ax[0,0],location="bottom",shrink=.8,label="Surface brightness")
fig.colorbar(res,ax=ax[0,1:],location="bottom",shrink=.7,label="Signed error, same scale")
ax[1,1].remove()
ax[1,2].remove()
grid=ax[1,0].get_subplotspec().get_gridspec()
ax[1,0].remove()
bar=fig.add_subplot(grid[1,:])
ids=("wide_emitter","wide_veil","dual_wide","small_veil_wide_emitter")
labels=("Wide emitter","Wide veil","Dual wide","Thin veil, wide emitter")
metrics=[
 ("Centre order","#787d8b",lambda r:r["centre_order_relative_l1"]),
 ("Tie average","#a85b6d",lambda r:r["robust_tie_relative_l1"]),
 ("Mean column","#28769a",lambda r:r["variants"][key]["conditional_mean_relative_l1"]),
 ("Five nodes","#278f7f",lambda r:r["variants"][key]["finite5_relative_l1"])
]
width=.17
for j,(label,col,f) in enumerate(metrics):
    heights=[100*max(f(r) for r in doc["held"] if r["case"]==k) for k in ids]
    bar.bar(np.arange(len(ids))+(j-1.5)*width,heights,width,color=col,label=label)
bar.set_xticks(range(len(ids)),labels)
bar.set_yscale("log")
bar.set_ylim(.005,10)
bar.axhline(1,ls="--",color="#666",lw=1)
bar.text(3.5,1.07,"1% criterion",ha="right",fontsize=8,color="#555")
bar.set_ylabel("Worst held ROI L1 (%)")
bar.legend(ncol=4,frameon=False,loc="upper center",fontsize=8)
bar.grid(axis="y",alpha=.17)
fig.suptitle("Bounded finite attenuation · manufactured held overlaps",fontweight="bold")
fig.savefig(root/"held-controls.png",dpi=155,metadata={"Software":"matplotlib"})
