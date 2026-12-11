"""Same-scale held residuals where quadrature wins and where budget remains limiting."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
report=json.loads((root/"report.json").read_text())
m=str(report["locked_trigger_multiplier"])
tiles=np.load(root/"private-images.npz")
axis=(np.arange(129)-129//2)*.1
x=np.flatnonzero(np.abs(axis)<=.8+1e-9)
y=np.flatnonzero(np.abs(axis)<=1.0+1e-9)
extent=[axis[x[0]]-.05+.25,axis[x[-1]]+.05+.25,axis[y[0]]-.05,axis[y[-1]]+.05]
ids=("compact_thick_pair","competing_oblique_widths")
fig,ax=plt.subplots(2,3,figsize=(8.2,7.2),sharex=True,sharey=True,constrained_layout=True)
pack={}
for label in ids:
    prefix=label+"_"
    truth=tiles[prefix+"exact"][np.ix_(y,x)]
    pack[label]=[truth,*[tiles[prefix+k+m][np.ix_(y,x)]-truth for k in ("one","five")]]
lim=max(np.max(np.abs(r)) for case in pack.values() for r in case[1:])
mx=max(np.max(case[0]) for case in pack.values())
for j,label in enumerate(ids):
    for k,panel in enumerate(pack[label]):
        ax[j,k].axvline(0.,color="#777",lw=.7,ls=":")
        ax[j,k].axvline(.5,color="#777",lw=.7,ls="--")
        if k==0:
            im=ax[j,k].imshow(panel,origin="lower",extent=extent,vmin=0,vmax=mx,cmap="magma",interpolation="nearest")
        else:
            dx=ax[j,k].imshow(panel,origin="lower",extent=extent,vmin=-lim,vmax=lim,cmap="RdBu_r",interpolation="nearest")
        ax[j,k].set_xlim(-.45,.95)
        ax[j,k].set_ylim(-.82,.82)
    ylab="Compact thick pair" if j==0 else "Competing oblique widths"
    ax[j,0].set_ylabel(ylab+"\ny (arcsec)")
for k,title in enumerate(("Finite reference","One-sample residual","Five-node residual")):
    ax[0,k].set_title(title,fontsize=10)
    ax[1,k].set_xlabel("x (arcsec)")
fig.colorbar(im,ax=ax[:,0],location="bottom",shrink=.9,label="Surface brightness")
fig.colorbar(dx,ax=ax[:,1:],location="bottom",shrink=.85,label="Signed error, identical scale")
fig.suptitle("Held multi-veil prefix controls · fixed-order branch",fontweight="bold")
fig.savefig(root/"held-controls.png",dpi=155,metadata={"Software":"matplotlib"})
