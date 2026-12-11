"""Common-stretch fourth-arm images and the preregistered radial metrics."""
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

capture=Path(sys.argv[1])
results=json.loads(Path(sys.argv[2]).read_text())
geometry=json.loads(Path("evidence/annular-layout.json").read_text())
meta=json.loads((capture/"result.json").read_text())
records={f["tag"]:f for f in meta["frames"]}
side=meta["size"]
arms=("off","macro-only","camera-only","emitters")
titles=("Legacy","Macro emitters relocated","Camera-base stars relocated","Both groups relocated")
labels=("Legacy","Macro only","Camera only","Together")
colors=("#34567a","#ad4531","#aa8b4a","#426b56")
images={a:np.fromfile(capture/records[a]["file"],"<f4").reshape(3,side,side)[0] for a in arms}
legacy=images["off"]
roi=np.full((side,side),True)
for idx in results["pressure_union"]:
    x,y=(idx%(side//16))*16,(idx//(side//16))*16
    roi[y:y+16,x:x+16]=False
roi[:164]=False
positive=legacy[roi & (legacy>0)]
white=np.percentile(positive,99.5)
signed_max=np.percentile(np.concatenate([np.abs((images[a]-legacy)[roi]) for a in arms[1:]]),99.5)
radii=results["windows_eq_px"]
basis=np.array(geometry["rotation"]).reshape(3,3)[:2]@np.array(
    [geometry["gals"][0]["e1"],geometry["gals"][0]["e2"]]).T
theta=np.linspace(0,2*np.pi,1000)
lines=np.column_stack([np.cos(theta),np.sin(theta)])@basis.T
fig,axs=plt.subplots(3,4,figsize=(14,9),layout="constrained")
fig.suptitle("EXP-0299 · Internal source groups at fixed dust placement · F814W",fontsize=15)

def image_axis(ax):
    for idx in results["pressure_union"]:
        x,y=(idx%(side//16))*16,(idx//(side//16))*16
        if y+16>=164:
            ax.add_patch(Rectangle((x-.5,y-.5),16,16,facecolor="#aaa",alpha=.45,edgecolor="none"))
    ax.set(xlim=(5,443),ylim=(447,164),xticks=[],yticks=[])

for ax,arm,title in zip(axs[0],arms,titles):
    gray=np.arcsinh(12*np.maximum(images[arm],0)/white)/np.arcsinh(12)
    ax.imshow(gray,origin="upper",cmap="gray",vmin=0,vmax=1)
    ax.set_title(title)
    image_axis(ax)
for ax,arm,title in zip(axs[1,1:],arms[1:],labels[1:]):
    signed=np.arcsinh(6*(images[arm]-legacy)/signed_max)/np.arcsinh(6)
    ax.imshow(signed,origin="upper",cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_title(title+" minus legacy")
    curve=np.array(geometry["screen_core"])+radii["outer"]*lines
    ax.plot(curve[:,0],curve[:,1],color="#ac8442",lw=.5,alpha=.8)
    image_axis(ax)
axs[1,0].axis("off")
axs[1,0].text(.06,.55,"Signed residuals"+chr(10)+"Common scale"+chr(10)+"Gold curve: 179.72 px",transform=axs[1,0].transAxes,va="center")
for ax,key,title in zip(axs[2],("outer_179p72","outer_center_level","outer_shoulder_level","first_midpoint"),
                        ("Outer contrast · 179.72 px","Change at outer centre","Change at outer shoulders",
                         "First midpoint · 37.58 px")):
    rows=[results["factorial"]["raster"][b]["all"][key] for b in ("F814W","F657N","F555W")]
    for arm,color,label in zip(("legacy","macro_only","camera_only","together"),colors,labels):
        values=[r[arm]-r["legacy"] if "level" in key else r[arm] for r in rows]
        ax.plot(range(3),values,"o-",color=color,label=label,lw=1.2,markersize=4)
    ax.axhline(0,color="#777",lw=.7)
    ax.set(xticks=range(3),xticklabels=("F814W","F657N","F555W"),title=title)
axs[2,0].set_ylabel("Median log-intensity contrast")
axs[2,1].set_ylabel("Change in median log intensity")
handles,legend_labels=axs[2,0].get_legend_handles_labels()
fig.legend(handles,legend_labels,loc="outside lower center",ncols=4,frameon=False)
fig.savefig(sys.argv[3],dpi=140)
