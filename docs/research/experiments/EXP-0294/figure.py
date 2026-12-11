"""Actual matched native F814W panels and fixed annular metrics."""
import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

root=Path(sys.argv[1])
meta=json.loads((root/"result.json").read_text())
m=json.loads(Path("annular-results.json").read_text())
n=meta["size"]
raw={f["tag"]:np.fromfile(root/f["file"],dtype="<f4").reshape(3,n,n)
     for f in meta["frames"]}
names=["off","dust-only","combined"]
titles=["Legacy chord placement","Dust positions refined","All archived gas-linked positions refined"]
bounds=(slice(164,448),slice(20,430))
a,b,c=[raw[k][0][bounds] for k in names]
mx=np.percentile(a[a>0],99.5)
du=b-a
co=c-a
dmax=np.percentile(np.abs(np.r_[du.ravel(),co.ravel()]),99.5)
img=lambda v: np.arcsinh(12*np.maximum(v,0)/mx)/np.arcsinh(12)
delta=lambda v: np.arcsinh(4*v/dmax)/np.arcsinh(4)
fig,axes=plt.subplots(2,3,figsize=(11.8,5.6),layout="constrained")
fig.suptitle("Antennae analogue at timeline 0 · native F814W")
for ax,data,label in zip(axes[0],[a,b,c],titles):
    ax.imshow(img(data),origin="upper",cmap="gray",vmin=0,vmax=1)
    ax.set_title(label,fontsize=10)
for ax,data,label in zip(axes[1,:2],[du,co],["Dust-only − legacy","Combined − legacy"]):
    ax.imshow(delta(data),origin="upper",cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_title(label+" · common signed scale",fontsize=10)
for ax in [*axes[0],*axes[1,:2]]:
    ax.set_axis_off()
ax=axes[1,2]
colors=["#355675","#b96c42","#436b46"]
for name,label,color in zip(names,["Legacy","Dust only","Combined"],colors):
    ax.plot(m["ring_centres_eq_px"],m["profiles"][name+"_F814W"]["ring_contrasts"],"o-",
            label=label,c=color,markersize=3.5)
ax.axhline(0,c="#555555",lw=.6)
ax.set(xlabel="Fixed deprojected radius (px)",ylabel="Median log-intensity contrast",title="Frozen annular windows")
ax.legend(frameon=False,fontsize=7,loc="lower right")
fig.savefig("native-comparison.png",dpi=140)
