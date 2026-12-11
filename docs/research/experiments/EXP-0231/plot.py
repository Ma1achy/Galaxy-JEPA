"""Shared stretch and fixed profiles for the two manufactured scene controls."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
d = json.loads((root/"design.json").read_text())
r = json.loads((root/"report.json").read_text())
arr = np.load(root/"private-arrays.npz")
main = next(a for a in r["fixed_cut_results"] if a["tau"]==1.15 and a["eye_z"]==-4 and a["psf"]==.30 and a["phase_xy"]==[0,0])
fig, axes = plt.subplots(3,2,figsize=(9,8),constrained_layout=True)
x = arr["fine_axis"]+.25
colors = ["#2579ad","#c63f45"]
mx = max(arr["crossing"].max(),arr["fixed_order"].max())
for j,(branch,title) in enumerate((("crossing","Curved depth crossover"),("fixed_order","Fixed-order null"))):
    a = axes[0,j]
    a.plot(x,arr["bending_depth" if j==0 else "fixed_depth"][0],color=colors[0],label="Lower projected ridge")
    a.plot(x,arr["bending_depth" if j==0 else "fixed_depth"][1],color=colors[1],label="Upper projected ridge")
    a.axhspan(-.13,.13,color="#9e8467",alpha=.35,label="Dust veil ±1σ")
    a.set(xlim=(-.85,1.35),ylim=(-.75,.79),title=title,xlabel="x (arcsec)")
    b = axes[1,j]
    im = arr[branch]
    cent = im.shape[0]//2
    step = d["detector_sampling_arcsec"]
    e=(.25+(np.array([0,im.shape[1]])-cent-.5)*step).tolist()+((np.array([0,im.shape[0]])-cent-.5)*step).tolist()
    hm = b.imshow(im,origin="lower",extent=e,vmin=0,vmax=mx,cmap="magma",interpolation="nearest",aspect="equal")
    b.set(xlim=(-.85,1.35),ylim=(-1.05,1.05),xlabel="x (arcsec)")
    for i,v in enumerate(d["fixed_cut_x_arcsec"]):
        a.axvline(v,color="#545c62",ls=("--",":")[i],lw=1.0)
        b.axvline(v,color="#f0f3f4",ls=("--",":")[i],lw=1.0)
    c = axes[2,j]
    for s,label,color in zip(main["branches"][branch],("x = 0.0″","x = +0.5″"),colors):
        c.plot(s["y_arcsec"],s["fixed_sideband_residual"],color=color,lw=2,marker="o",ms=2,label=label)
    for lo,hi in d["primary_ridge_windows_y_arcsec"]:
        c.axvspan(lo,hi,color="#747c88",alpha=.13)
    c.axhline(0,color="#8c8b94",lw=.7)
    c.set(xlim=(-1.3,1.3),ylim=(-.025,.68),xlabel="Transverse y (arcsec)")
axes[0,0].set_ylabel("Scene depth")
axes[1,0].set_ylabel("Transverse y (arcsec)")
axes[2,0].set_ylabel("Residual surface brightness")
axes[0,0].legend(loc="upper left",fontsize=7,frameon=False)
axes[2,0].legend(loc="upper left",fontsize=8,frameon=False)
fig.colorbar(hm,ax=axes[1,:],location="right",shrink=.82,label="Common intensity scale")
fig.suptitle("Manufactured depth-order control · nominal 0.30″ PSF",fontweight="bold")
fig.savefig(root/"comparison.png",dpi=155,metadata={"Software":"matplotlib"})
