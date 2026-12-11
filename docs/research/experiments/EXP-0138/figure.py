"""Show one held map and summarize the actual error and leaf count tradeoff."""
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

root=Path(__file__).resolve().parent
summary=json.loads((root/"summary.json").read_text())["screen"]
images=np.load(root/"maps.npz")
a=images["reference"][...,0]
b=images["fine"][...,0]
c=images["budget_050_local_30"][...,0]
top=max(a.max(),b.max(),c.max())
soft=top/12
delta=max(np.percentile(np.abs(b-a),99),np.percentile(np.abs(c-a),99))
fig=plt.figure(figsize=(10.9,6.6),layout="constrained")
gs=fig.add_gridspec(2,5,height_ratios=(1,1.6))
for j,(t,v) in enumerate((("Reference",a),("128³ baseline",b),("Budget 5%, local cap 30%",c))):
    ax=fig.add_subplot(gs[0,j])
    ax.imshow(np.arcsinh(v.T/soft),origin="lower",cmap="gray",vmin=0,vmax=np.arcsinh(top/soft),interpolation="nearest")
    ax.set_title(t,fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
for j,(t,v) in enumerate((("Baseline residual",b-a),("Adaptive residual",c-a)),3):
    ax=fig.add_subplot(gs[0,j])
    ax.imshow(v.T,origin="lower",cmap="coolwarm",norm=TwoSlopeNorm(0,-delta,delta),interpolation="nearest")
    ax.set_title(t,fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
ax=fig.add_subplot(gs[1,:3])
bx=fig.add_subplot(gs[1,3:])
budget=["0%","0.1%","0.5%","2%","5%"]
x=np.arange(len(budget))
for label,m,color in (("Detector map","worst_map_l1","#368467"),("Pencil ray","worst_pencil_l1","#a84131"),
                      ("Detector gradient","worst_gradient_l1","#354f82")):
    ax.plot(x,[100*r[m] for r in summary.values()],"o-",label=label,color=color)
ax.axhline(10,ls="--",lw=1,color="#666666")
ax.set_ylabel("Worst held error (%)")
ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.02),ncol=3,fontsize=9)
for label,m,color in (("Cell crossings","mean_visits_fraction_vs_dense","#a84131"),):
    v=np.array([r[m] for r in summary.values()])
    bx.plot(x,100*v.mean(axis=1),"o-",label=label,color=color)
    bx.fill_between(x,100*v[:,0],100*v[:,1],alpha=.18,color=color)
v=np.array([r["encoded_storage_fraction_of_sparse_bricks_by_root"] for r in summary.values()])
bx.plot(x,100*v.mean(axis=1),"o-",label="Estimated packed bytes",color="#354f82")
bx.fill_between(x,100*v.min(axis=1),100*v.max(axis=1),alpha=.18,color="#354f82")
bx.axhline(100,ls="--",lw=1,color="#666666")
bx.set_ylabel("Percent of prior baseline cost proxy")
bx.legend(frameon=False,loc="lower center",bbox_to_anchor=(0.5,1.02),ncol=2,fontsize=8)
for p in (ax,bx):
    p.set_xticks(x,budget)
    p.set_xlabel("Allocated view-independent volume error")
    p.grid(alpha=.24)
fig.suptitle("Adaptive positive H II leaves · F657N held-view comparison")
fig.savefig(root/"adaptive-tradeoff.png",dpi=145)
