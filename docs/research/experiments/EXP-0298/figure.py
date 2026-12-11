"""Four actual 3× native collar panels and measured raster/transport contrasts."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse

root=Path("capture")
result=json.loads(Path("analysis.json").read_text())
manifest=json.loads((root/"result.json").read_text())
geometry=json.loads(Path("prospective.json").read_text())
base=json.loads(Path("layout-448.json").read_text())
n=manifest["size"]
crop=geometry["fixed_crop_for_collar_sidebands"]
x,y,w,h=[crop[k] for k in ("x","y","width","height")]
arms=["off","emitters","dust-only","combined"]
names=["Legacy","Emitters relocated","Dust relocated","Both relocated"]
keys=["legacy","emitters_only","dust_only","combined"]
colors=["#355675","#a45a46","#aa8b4a","#426b56"]
raw={a:np.fromfile(root/(a+".f32"),dtype="<f4").reshape(3,n,n)[0,y:y+h,x:x+w] for a in arms}
scale=np.quantile(raw["off"][raw["off"]>0],.995)
img=lambda a:np.arcsinh(12*np.maximum(a,0)/scale)/np.arcsinh(12)
R=np.array(base["rotation"]).reshape(3,3)[:2]@np.array([base["gals"][0]["e1"],base["gals"][0]["e2"]]).T
(U,S,_V)=np.linalg.svd(R)
widths=2*S*geometry["windows"]["collar_radius_px"]
angle=np.arctan2(U[1,0],U[0,0])*180/np.pi
center=(geometry["projected_core_new"][0]-x,geometry["projected_core_new"][1]-y)
fig,axs=plt.subplots(2,4,figsize=(12.7,6.2),layout="constrained")
fig.suptitle("Antennae analogue · fixed central collar at 1344² native sampling")
for ax,a,title in zip(axs[0],arms,names):
    ax.imshow(img(raw[a]),vmin=0,vmax=1,cmap="gray",origin="upper")
    ax.add_patch(Ellipse(center,*widths,angle=angle,fill=False,edgecolor="#efb741",linewidth=.8))
    ax.set_title(title+" · F814W",fontsize=9)
    ax.axis("off")
xvalues=["F814W","F657N","F555W"]
for ax,(window,quantity,label) in zip(axs[1],[
    ("central_collar","raster","Central collar · intensity"),
    ("central_collar","transmission","Central collar · transmittance"),
    ("first_midpoint","raster","First midpoint · intensity"),
    ("outer_179p72","raster","Outer ring · intensity"),
]):
    for k,color in zip(keys,colors):
        values=[line["sectors"]["all"][k] for line in result["windows"][window][quantity][:3]]
        ax.plot(xvalues,values,"o-",markersize=3,c=color,lw=1.1)
    ax.axhline(0,color="#777",lw=.7)
    ax.set_title(label,fontsize=9)
    ax.set_ylabel("Median log contrast",fontsize=8)
fig.savefig("native-collar.png",dpi=140)
