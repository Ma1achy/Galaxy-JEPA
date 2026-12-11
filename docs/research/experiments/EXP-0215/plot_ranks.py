"""Compact fabricated-case evidence curves, with no observational assets."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
r=json.loads((root/"rank-results.json").read_text())
labels=[("left","child","Attached (left)"),("right","child","Attached (right)"),
        ("detached","child","Detached"),("knot_chain","child","Knot chain"),
        ("shoulder","child","Unresolved shoulder"),("child_mask","child","Masked child"),
        ("primary_mask","parent","Cut primary"),("reversal","parent","Reversing parent")]
colors=["#0072B2","#56B4E9","#D55E00","#CC79A7","#009E73","#E69F00","#161616","#787878"]
styles=["-","--","-",":","-","--","--",":"]
fig,axs=plt.subplots(1,2,sharex=True,sharey=True,figsize=(11,4.7))
for b,ax in zip((200,220),axs):
    for k,(case,path,caption) in enumerate(labels):
        v=[row["paths"][path]["curve"] for key,row in r["rows"].items() if key.startswith(f"{b}/{case}/")]
        fraction=np.mean(v,axis=0)
        ax.plot([0],[fraction[0]],marker=".",color=colors[k])
        ax.plot(r["rank_levels"][1:],fraction[1:],color=colors[k],linestyle=styles[k],lw=1.8,
                marker="." if case in ("detached","primary_mask") else None,label=caption)
    ax.set_title(f"{b} pc projected beam")
    ax.set_xlabel("Minimum normalized residual rank")
    ax.grid(alpha=.22)
axs[0].set_ylabel("Fraction of manufactured trials with a route")
axs[-1].legend(ncols=2,loc="center",fontsize=8)
fig.suptitle("Connectivity evidence from fixed anchors")
fig.tight_layout()
fig.savefig(root/"rank-evidence.png",dpi=130)
