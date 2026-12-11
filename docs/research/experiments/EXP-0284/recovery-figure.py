"""Fixed-stretch native F814W microscopy for the held admission sensitivity."""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

root=Path(__file__).parent/"capture-recovery"
n=448
def load(case):
    return np.fromfile(root/(case+'.f32'),dtype="<f4").reshape(3,n,n)[0]
a,b=load("ordinary-before"),load("selected")
d=b-a
fig,axs=plt.subplots(2,3,figsize=(10.3,6.8),layout="constrained")
scale=np.percentile(a[a>0],99.6)
strength=np.max(np.abs(d))
stretch=lambda v:np.arcsinh(12*np.maximum(v,0)/scale)/np.arcsinh(12)
signed=lambda v:np.arcsinh(12*v/strength)/np.arcsinh(12)
for ax,data,title in zip(axs[0],[stretch(a),stretch(b),signed(d)],
                         ["Ordinary admission","Held exact selection","Signed flux difference"]):
    if title.startswith("Signed"):
        ax.imshow(data,cmap="RdBu_r",vmin=-1,vmax=1,origin="upper")
    else:
        ax.imshow(data,cmap="gray",vmin=0,vmax=1,origin="upper")
    for tile in [41,71,713]:
        x,y=(tile%28)*16,(tile//28)*16
        ax.add_patch(Rectangle((x-.5,y-.5),16,16,fill=False,edgecolor="#e2ab4d",linewidth=.8))
    ax.set_title(title)
for ax,tile in zip(axs[1],[41,71,713]):
    x,y=(tile%28)*16,(tile//28)*16
    ax.imshow(signed(d[y:y+16,x:x+16]),cmap="RdBu_r",vmin=-1,vmax=1,origin="upper",interpolation="nearest")
    ax.set_title(f"Tile {tile} · same signed scale")
for ax in axs.ravel():
    ax.set_xticks([]);ax.set_yticks([])
fig.suptitle("Held native F814W sensitivity · Antennae analogue, timeline 0")
fig.savefig(Path(__file__).parent/'recovery-preview.png',dpi=128)
