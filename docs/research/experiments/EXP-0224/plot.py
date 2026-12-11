"""Render only observed retained DF2 profile samples from the verified report."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

base = Path(__file__).resolve().parent
doc = json.loads((base/"report.json").read_text())
data = [r for r in doc["raw_profile_points_mjy_sr"] if r["target"]==.30]
fig, axes = plt.subplots(3,2,figsize=(10,8.0),sharex=True,constrained_layout=True)
labels = ("F212N","F210M")
colors = ("#0e588a","#a05514")
for k,r in enumerate(data):
    y = np.array(r["y_arcsec"])
    side = np.abs(y)>=1.-1e-8
    axes[0,k].set_title(f"DF2 · fixed x = {r['x_arcsec']:+.1f}″")
    for name,color in zip(labels,colors):
        axes[0,k].plot(y,r[f"matched_{name}"],color=color,lw=2,marker=".",label=name)
    diff = np.array(r["signed_difference"])
    mir = np.array(r["matched_F770W"])
    axes[1,k].plot(y,diff,color="#254f76",lw=2,marker=".",label="Signed F212N − F210M")
    axes[1,k].plot(y,np.polyval(np.polyfit(y[side],diff[side],1),y),color="#6f7280",ls="--",label="Fixed sideband fit")
    for series,label,color in ((diff,"Signed contrast","#254f76"),(mir,"F770W","#ab3f45")):
        residual = series-np.polyval(np.polyfit(y[side],series[side],1),y)
        factor = max(residual)
        axes[2,k].plot(y,residual/factor,label=label,color=color,lw=2,marker=".")
    axes[2,k].axhline(0,color="#aaa",lw=.75)
    axes[2,k].axhline(.8,color="#7c828b",lw=.65,ls=":")
    for ax in axes[:,k]:
        ax.axvspan(-1.3,-1.,color="#abb2be",alpha=.25)
        ax.axvspan(1.,1.3,color="#abb2be",alpha=.25)
        ax.axvline(0,color="#838794",lw=.65)
        ax.set_xlim(-1.3,1.3)
        ax.grid(axis="y",alpha=.15)
    axes[2,k].axvline(-.65,color="#b1b2be",lw=.75,ls="--")
    axes[2,k].axvline(.65,color="#b1b2be",lw=.75,ls="--")
    axes[2,k].set_xlabel("Fixed transverse coordinate y (arcsec)")
axes[0,0].set_ylabel("Matched brightness (MJy sr⁻¹)")
axes[1,0].set_ylabel("Signed contrast (MJy sr⁻¹)")
axes[2,0].set_ylabel("Relative residual peak")
for ax in axes[:,0]:
    ax.legend(loc="upper left",fontsize=8,frameon=False)
fig.suptitle("Orion Bar · fixed DF2 cut profiles at nominal 0.30″ PSF",fontweight="bold")
fig.savefig(base/"profiles.png",dpi=160,metadata={"Software":"matplotlib"})
