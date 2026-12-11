"""Make a matched linear-family contact sheet from the signed native rasters."""
from argparse import ArgumentParser
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT=Path(__file__).resolve().parent
p=ArgumentParser(description=__doc__)
p.add_argument("diffuse_reference",type=Path)
args=p.parse_args()
calibration=json.loads((ROOT/"manifest.json").read_text())
side=calibration["side"]
p_c=calibration["scenePixelArcsec"]
width=int(np.ceil(151/p_c))
lo=side//2-width
hi=side//2+width
fig,axes=plt.subplots(3,6,figsize=(13,7.30),layout="constrained")
stretch={}
titles=("Full signed F814W","Diffuse stellar","Point-star archetype","Star-cluster archetype","Direct H II","H II · signed detail")
def load(path,channel):
    m=np.memmap(path,dtype="<f4",mode="r",shape=(3,side,side))
    return np.array(m[channel,lo:hi,lo:hi],dtype=float)
for row,seed in enumerate((7,628,941)):
    full=load(ROOT/"control"/f"{seed}.f32",0)
    diffuse=load(args.diffuse_reference/"probe"/f"{seed}.f32",1)
    families=[load(ROOT/name/f"{seed}.f32",1) for name in ("point","cluster","hii")]
    top=float(np.percentile(full[full>0],99.6))
    soft=top/35
    signed_lim=float(np.percentile(np.abs(families[-1]),99.7))
    assert top>0 and signed_lim>0
    stretch[str(seed)]={"crop_halfwidth_arcsec":width*p_c,"common_scale":top,
                        "arcsinh_softening":soft,"hii_detail_clip":signed_lim}
    for j,(a,title) in enumerate(zip([full,diffuse,*families,families[-1]],titles)):
        ax=axes[row,j]
        if j==5:
            ax.imshow(a,cmap="coolwarm",norm=TwoSlopeNorm(0,-signed_lim,signed_lim),origin="lower")
        else:
            ax.imshow(np.arcsinh(np.maximum(a,0)/soft),vmin=0,vmax=np.arcsinh(top/soft),cmap="gray",origin="lower")
        if row==0:
            ax.set_title(title,fontsize=9)
        if j==0:
            ax.set_ylabel(str(seed),fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("EXP-0147 · Signed raster components · Common intensity stretch within each row")
fig.savefig(ROOT/"f814w-families.jpg",dpi=150)
(ROOT/"figure-stretches.json").write_text(json.dumps(stretch,indent=2)+"\n")
