"""Native fixed-stretch four-state controls, emitted response and two windows."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root=Path("capture")
m=json.loads(Path("factorial-results.json").read_text())
r=json.loads((root/"result.json").read_text())
n=r["size"]
scope=(slice(164,448),slice(20,430))
def crop(tag):
    return np.fromfile(root/(tag+".f32"),dtype="<f4").reshape(3,n,n)[0][scope]
names=["off","emitters","dust-only","combined"]
titles=["Legacy","Emitters relocated","Dust relocated","Dust and emitters relocated"]
off,emit,dust,both=[crop(x) for x in names]
mx=np.percentile(off[off>0],99.5)
dn=np.percentile(np.abs(np.r_[(emit-off).ravel(),(both-dust).ravel()]),99.)
gray=lambda x: np.arcsinh(12*np.maximum(x,0)/mx)/np.arcsinh(12)
signed=lambda x: np.arcsinh(6*x/dn)/np.arcsinh(6)
fig,ax=plt.subplots(2,4,figsize=(13,6.2),layout="constrained")
fig.suptitle("Native Antennae analogue · gas-sheet factorial, F814W")
for p,x,title in zip(ax[0],[off,emit,dust,both],titles):
    p.imshow(gray(x),vmin=0,vmax=1,cmap="gray",origin="upper")
    p.set_title(title,fontsize=9)
    p.axis("off")
for p,x,title in zip(ax[1,:2],[emit-off,both-dust],
                     ["Emitter response with legacy dust","Emitter response with relocated dust"]):
    p.imshow(signed(x),vmin=-1,vmax=1,cmap="RdBu_r",origin="upper")
    p.set_title(title+"\nCommon signed scale",fontsize=9)
    p.axis("off")
for p,metric,title in zip(ax[1,2:],["first_midpoint","outer_179p72"],
                         ["First midpoint · 37.58 px","Outer ring · 179.72 px"]):
    blocks=[m["factorial"]["raster"][band]["all"][metric] for band in ["F814W","F657N","F555W"]]
    for i,(k,color,label) in enumerate(zip(["legacy","emitters_only","dust_only","combined"],
               ["#355675","#a45a46","#aa8b4a","#426b56"],titles)):
        p.plot(np.arange(3),[v[k] for v in blocks],"o-",label=label,color=color,lw=1.1,markersize=3)
    p.axhline(0,color="#777",lw=.7)
    p.set_xticks(np.arange(3),["F814W","F657N","F555W"])
    p.set_title(title,fontsize=9)
    p.set_ylabel("Median log-intensity contrast",fontsize=8)
fig.savefig("native-factorial.png",dpi=140)
