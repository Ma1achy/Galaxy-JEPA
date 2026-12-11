"""Render a paired detector-space visual aid using identical scales within each band."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from raster_analysis import crop_bounds, read, registered_points


root = Path(sys.argv[1])
meta = json.loads((root/"result.json").read_text())
geometry = json.loads(Path("geometry.json").read_text())
n = meta["size"]
crop = geometry["crop"]
frames = {f["tag"]: f for f in meta["frames"]}
off = read(root,frames["off"],"raster",n,crop)[:,crop_bounds(crop)[0],crop_bounds(crop)[1]]
dust = read(root,frames["dust"],"raster",n,crop)[:,crop_bounds(crop)[0],crop_bounds(crop)[1]]
old = read(root,frames["off"],"emission",n,crop)[3]
new = read(root,frames["dust"],"emission",n,crop)[3]
offset=np.asarray([crop["x"],crop["y"]])
curves=[registered_points(geometry,values)[0]-offset
        for values in geometry["windows_center_inner_outer_rd"].values()]
fig,axes=plt.subplots(3,3,figsize=(8,8),layout="constrained")
for row, band in enumerate(("F814W","F657N","V-band optical depth")):
    left,right=(off[row],dust[row]) if row<2 else (old,new)
    a,b,d=axes[row]
    hi=max(float(np.quantile(np.r_[left.ravel(),right.ravel()], .995)),1e-30)
    stretch=lambda v: np.arcsinh(v/(hi*.08))
    for ax,im in ((a,left),(b,right)):
        ax.imshow(stretch(im),cmap="gray",vmin=0,vmax=stretch(hi),origin="upper")
    lim=max(np.quantile(np.abs(right-left),.995),1e-30)
    image=d.imshow(right-left,cmap="RdBu_r",vmin=-lim,vmax=lim,origin="upper")
    for curve in curves:
        d.plot(curve[:,0],curve[:,1],color="#ffb700",lw=.4,alpha=.65)
    bar=fig.colorbar(image,ax=d,shrink=.75,format="%.2g")
    for panel in (a,b,d):
        panel.set_xticks([])
        panel.set_yticks([])
    a.set_ylabel(band)
for ax,title in zip(axes[0],("Legacy","Dust relocation","Dust minus legacy")):
    ax.set_title(title)
fig.suptitle("Synthetic seed 2207 · primary host · 1344 px · t=0",fontsize=12)
fig.savefig(sys.argv[2],dpi=144)
