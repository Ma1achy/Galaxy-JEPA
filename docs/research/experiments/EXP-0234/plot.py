from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

maps=np.load(sys.argv[1])
fig, axes=plt.subplots(2,3,figsize=(10.5,6.9),layout="constrained",sharex=True,sharey=True)
size=2.0
fine=.025
indices=np.flatnonzero(abs((np.arange(401)-200)*fine)<=size/2)
vmax=max(float(maps[f"{t}_{b}"].max()) for t in (0,12,24) for b in ("crossing","fixed_order"))
extent=(-.75-fine/2,1.25+fine/2,-1-fine/2,1+fine/2)
for row, branch in enumerate(("crossing","fixed_order")):
    for col, theta in enumerate((0,12,24)):
        ax=axes[row,col]
        image=maps[f"{theta}_{branch}"][np.ix_(indices,indices)]
        h=ax.imshow(image,origin="lower",extent=extent,cmap="magma",vmin=0,vmax=vmax)
        for x in (0,.5):
            ax.axvline(x,color="white",linestyle=":",alpha=.65,linewidth=.8)
        for y0,y1 in ((-.5,-.1),(.1,.5)):
            ax.axhspan(y0,y1,facecolor="none",edgecolor="cyan",alpha=.4,linewidth=.7)
        if row==0:
            ax.set_title(f"{theta}° camera tilt")
        else:
            ax.set_xlabel("Fixed sky x (arcsec)")
    axes[row,0].set_ylabel(("Depth crossover" if row==0 else "Fixed-order scene")+"\nSky y (arcsec)")
fig.colorbar(h,ax=axes,label="Common monochromatic intensity")
fig.suptitle("Finite-ray emission at 0.55 µm before detector blur")
fig.savefig(Path(sys.argv[2]),dpi=165)
