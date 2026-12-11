"""Display held-view reference/baked cell averages on common physical scales."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullLocator
import numpy as np

base=Path(__file__).resolve().parent
maps=np.load(base/"refined-maps.npz")
r=json.loads((base/"summary.json").read_text())
fig=plt.figure(figsize=(11,6.8),layout="constrained")
gs=fig.add_gridspec(3,7,height_ratios=(1.0,1.0,1.5))
ids=("64_s8","96_s8","128_s8")
all_bands=[maps[k] for k in ("reference",*ids)]
for band in range(2):
    ar=all_bands[0][...,band]
    top=max(a[...,band].max() for a in all_bands)
    soft=top/12
    vmax=max(np.percentile(np.abs(a[...,band]-ar),99) for a in all_bands[1:])
    for col, k in enumerate(("reference",*ids)):
        ax=fig.add_subplot(gs[band,col])
        ax.imshow(np.arcsinh(maps[k][...,band].T/soft),origin="lower",cmap="gray",vmin=0,vmax=np.arcsinh(top/soft),interpolation="nearest")
        if band==0: ax.set_title("Reference" if col==0 else k.split("_")[0]+"³")
        if col==0: ax.set_ylabel(("F657N","F814W")[band])
        ax.set_xticks([])
        ax.set_yticks([])
    for col,k in enumerate(ids,start=4):
        ax=fig.add_subplot(gs[band,col])
        ax.imshow((maps[k][...,band]-ar).T,origin="lower",cmap="coolwarm",norm=TwoSlopeNorm(0,-vmax,vmax),interpolation="nearest")
        if band==0: ax.set_title(k.split("_")[0]+"³ residual")
        ax.set_xticks([])
        ax.set_yticks([])
a=fig.add_subplot(gs[2,:3])
b=fig.add_subplot(gs[2,3:])
for axis,metric,label in [(a,"worst_map_l1","Worst detector-map error (%)"),
                          (b,"worst_pencil_ray_l1","Worst pencil-ray error (%)")]:
    y=[]
    x=[]
    for k in ids:
        v=r["refined_cell_averages"][k]
        y.append(100*v[metric])
        x.append(v["worst_sparse_8_cube_bytes_including_32bit_index"]/2**20)
    axis.plot(x,y,"o-",color="#245a88")
    axis.set_xscale("log")
    axis.set_xticks(x,[f"{v:.2f}" for v in x])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.axhline(10,color="#666666",ls="--",lw=1)
    axis.set_xlabel("Sparse RG16F per root (MiB)")
    axis.set_ylabel(label)
    axis.grid(alpha=.18)
fig.suptitle("Positive H II cell averages · Shared stretches on one held view")
fig.savefig(base/"refined-projection.png",dpi=145)
