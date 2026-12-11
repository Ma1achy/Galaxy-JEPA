"""Held accuracy and operation counts for ranking and shared finite optical prefixes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

here=Path(__file__).resolve().parent
r=json.loads((here/"report.json").read_text())
rows=r["held"]
weight=r["frozen_new_score"]
caps=(.10,.22,.40,.70,1.)
sparse=[weight+"-"+str(c) for c in caps]
fig,axes=plt.subplots(1,2,figsize=(9.3,4.2),constrained_layout=True)
ax=axes[0]
for lab,col,summ in (("Worst held","#ad4160",max),("Median held","#246d8e",np.median)):
    pts=[100*summ([x["sparse"][k]["roi_l1"] for x in rows]) for k in sparse]
    ax.plot(np.array(caps)*100,pts,marker="o",label=lab,color=col)
prior=[100*x["sparse"]["prior-0.22"]["roi_l1"] for x in rows]
ax.scatter([22,22],[max(prior),np.median(prior)],marker="x",color="#343f44",s=40,label="Prior rank at 22%")
ax.axhline(1,ls="--",color="#555",lw=.8)
ax.set_xlabel("Emitter correction cap (%)")
ax.set_ylabel("Relative detector ROI L1 (%)")
ax.set_title("Sparse footprint rank")
ax.set_yscale("log")
ax.grid(alpha=.2)
ax.legend(fontsize=8,frameon=False)
ax=axes[1]
names=("0.1","0.2","0.4")
for lab,md,summ,color in (("Worst held","o",max,"#ad4160"),("Median held","s",np.median,"#246d8e")):
    for j,k in enumerate(names):
        px=np.median([x["coarse_shared_prefix"][k]["atlas_screen_column_evaluations"]/x["direct_full_five_conditional_pair_pixel_nodes"] for x in rows])
        q=100*summ([x["coarse_shared_prefix"][k]["roi_l1"] for x in rows])
        ax.scatter(px,q,marker=md,color=color,s=42,label=lab if j==0 else None)
        if lab=="Worst held":
            ax.annotate(f"Δz {k}",(px,q),xytext=(-4 if k=="0.1" else 4,5),
                        ha="right" if k=="0.1" else "left",textcoords="offset points",fontsize=7)
ax.axhline(1,ls="--",color="#555",lw=.8)
ax.set_xlabel("Atlas owner evaluations / full-five owner nodes")
ax.set_ylabel("Relative detector ROI L1 (%)")
ax.set_title("Shared depth prefix")
ax.set_yscale("log")
ax.grid(alpha=.2)
ax.legend(fontsize=8,frameon=False)
fig.suptitle("Held synthetic prefix accuracy and work",fontweight="bold")
fig.savefig(here/"tradeoff.png",dpi=155,metadata={"Software":"matplotlib"})
