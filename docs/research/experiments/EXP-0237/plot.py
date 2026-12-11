"""Shared-scale exact native and same-source finite comparator image."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

base = Path(__file__).resolve().parent
data = np.load(base/"local-detectors.npz")
n=401
q=np.arange(n)-n//2
ix=np.flatnonzero((q>=-13)&(q<=13))
iy=np.flatnonzero((q>=-13)&(q<=13))
extent=np.array([-.5+q[ix[0]],.5+q[ix[-1]],-.5+q[iy[0]],.5+q[iy[-1]]])*.1+np.array([.25,.25,0.,0.])
branches = ("crossing","fixed_order")
crop = {k:data[k][np.ix_(iy,ix)] for k in data.files}
bright = max(float(a.max()) for k,a in crop.items() if not k.endswith("history"))
limit = max(float(np.max(np.abs(crop[branch+"_native"]-crop[branch+"_finite"]))) for branch in branches)
fig,ax = plt.subplots(2,3,figsize=(10,6.7),sharex=True,sharey=True,constrained_layout=True)
for row,branch in enumerate(branches):
    a,b=[crop[branch+"_"+k] for k in ("native","finite")]
    for column,array in enumerate((a,b,a-b)):
        if column<2:
            im = ax[row,column].imshow(array,origin="lower",extent=extent,vmin=0,vmax=bright,cmap="magma",interpolation="nearest")
        else:
            residual = ax[row,column].imshow(array,origin="lower",extent=extent,vmin=-limit,vmax=limit,cmap="RdBu_r",interpolation="nearest")
        for c,style in ((0.,":"),(.5,"--")):
            ax[row,column].axvline(c,color="#ddd" if column<2 else "#444",ls=style,lw=.7)
        ax[row,column].set_xlim(-.60,1.05)
        ax[row,column].set_ylim(-.80,.80)
    ax[row,0].set_ylabel(("Depth crossover" if row==0 else "Fixed-order null")+"\ny (arcsec)")
for column,title in enumerate(("Historical GPU","Packed finite reference","GPU minus finite")):
    ax[0,column].set_title(title,fontsize=10)
    ax[1,column].set_xlabel("x (arcsec)")
fig.colorbar(im,ax=ax[:,:2],location="bottom",shrink=.75,label="Common surface-brightness scale")
fig.colorbar(residual,ax=ax[:,2],location="bottom",shrink=.82,label="Signed residual")
fig.suptitle("Aligned Rosse diagnostic · same packed sources and one veil",fontweight="bold")
fig.savefig(base/"native-vs-finite.png",dpi=150,metadata={"Software":"matplotlib"})
