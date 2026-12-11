"""Render inspected EXP-0199 evidence with identical stretches across each pair."""
from pathlib import Path
from collections import Counter
import json

from compare import (OUT, make_injection, evaluate, noise_proxy, X, Y,
                     np, plt)

report=json.loads((OUT/"report.json").read_text())
manifest=json.loads((OUT/"patch-manifest.json").read_text())
table={p["id"]:p for v in manifest["selected"].values() for p in v}
panels=(("m61r-08","attached"),("m61r-08","occluded"),("m51r-09","detached_compact"))
fig,axs=plt.subplots(3,2,figsize=(8.9,8.9),sharex=True,sharey=True)
with np.load(OUT/"patches.npz") as arrays:
    for row,(pid,case) in enumerate(panels):
        beam,contrast=220,3.0
        patch=table[pid]
        inc=22 if pid.startswith("m51") else 23.5
        coarse=arrays[f"{pid}/200/residual"]
        admitted=arrays[f"{pid}/{beam}/valid"]
        b=np.subtract(*np.quantile(coarse[admitted],[.9,.1]))
        sky=arrays[f"{pid}/{beam}/residual"]
        pr,good,_=make_injection(case,beam,patch["azimuth_deg"],inc)
        valid=good&admitted
        data=sky+b*contrast*pr
        low,high=np.quantile(data[valid],[.04,.98])
        noise=noise_proxy(sky,admitted)
        for j,algorithm in enumerate(("global","local")):
            _,e=evaluate(data,valid,noise,beam/np.cos(np.deg2rad(inc)),b,case,algorithm,patch)
            data,valid,support,pa,ch=e
            ax=axs[row,j]
            ax.imshow(np.ma.masked_where(~valid,data),origin="lower",extent=(X[0]/1000,X[-1]/1000,Y[0]/1000,Y[-1]/1000),
                      cmap="gray",vmin=low,vmax=high)
            ax.contour(X/1000,Y/1000,support,levels=[.5],colors="#83bd92",linewidths=.42)
            for trace,c in ((pa,"#f8a32c"),(ch,"#72d9fa")):
                if trace is not None:
                    ax.plot(*trace.T/1000,c=c,lw=1.2)
            ax.set_title(f"{pid} {case.replace('_',' ')} · {algorithm}",fontsize=9)
            ax.set_aspect("equal")
fig.supxlabel("Local tangential coordinate (kpc)")
fig.supylabel("Local radial coordinate (kpc)")
fig.tight_layout()
fig.savefig(OUT/"checked-cases.png",dpi=131)
plt.close(fig)

calibrated={}
for split in ("development_patch","held_out_patch"):
    aggregate={}
    for alg in ("global","local"):
        by=Counter(v[alg]["status"] for v in report["rows"].values() if v["split"]==split)
        aggregate[alg]=dict(by)
    calibrated[split]=aggregate
(OUT/"outcomes-by-split.json").write_text(json.dumps(calibrated,indent=2)+"\n")
