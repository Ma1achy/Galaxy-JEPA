from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

p=Path(__file__).resolve().parent
j=json.loads((p/"report.json").read_text())
r=j["summary"]["fixed-a__fixed-b"]["scene"]
a,b=[np.fromfile(p/f"output/fixed-{s}--scene--linear.bin","<f4").reshape(3,640,640)[0]
      for s in ["a","b"]]
ys,xs=np.where(a!=b)
cut=(int(xs.min())-9,int(xs.max())+11,int(ys.min())-9,int(ys.max())+11)
x0,x1,y0,y1=cut
aa,bb=[z[y0:y1,x0:x1] for z in (a,b)]
d=bb.astype(float)-aa
fig,axes=plt.subplots(1,3,figsize=(10.4,4.9),layout="constrained")
limits=(np.min(aa),np.quantile(aa,.995))
for ax,vals,title in zip(axes[:2],[aa,bb],["Stock A · F814W","Stock B · F814W"]):
    ax.imshow(vals,extent=[x0,x1,y1,y0],vmin=limits[0],vmax=limits[1],cmap="gray",interpolation="nearest")
    ax.set_title(title)
lim=float(np.max(np.abs(d)))
im=axes[2].imshow(d,cmap="RdBu_r",extent=[x0,x1,y1,y0],
                  norm=TwoSlopeNorm(vmax=lim,vmin=-lim,vcenter=0),interpolation="nearest")
for i in r["tileMemberHashDifferences"]:
    axes[2].add_patch(Rectangle((16*(i%40),16*(i//40)),16,16,fill=False,edgecolor="#d28c35",linewidth=1.))
axes[2].set_title("Stock B minus A · changed tile lists")
for ax in axes:
    ax.set_xlabel("Detector column")
axes[0].set_ylabel("Detector row")
fig.colorbar(im,ax=axes[2],label="Native linear difference")
fig.savefig(p/"overflow-witness.png",dpi=145)
