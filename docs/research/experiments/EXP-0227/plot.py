"""Plot manufactured controls only; rows show inference and its degeneracies."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
d = json.loads((root/"design.json").read_text())
j = json.loads((root/"manufactured.json").read_text())
sep = d["double_intrinsic_separations_arcsec"]
ratio = d["double_intrinsic_amplitude_ratios"]
fig, axes = plt.subplots(2,3,figsize=(9.3,6.5),constrained_layout=True)
colors = ("#1a7198","#a8423a")
for ax,psf in zip(axes[0,:2],d["psf_fwhm_arcsec"]):
    y = np.linspace(-1.3,1.3,27)
    s = abs(y)>=1.-1e-8
    width = np.hypot(.36,psf)
    for spacing,color in zip((.15,.6),colors):
        p = sum(f*np.exp(-.5*((y-.025-v)*2.35482/width)**2) for v,f in ((-spacing/2,1.),(spacing/2,.85)))
        p -= np.polyval(np.polyfit(y[s],p[s],1),y)
        ax.plot(y,p/p.max(),label=f"{spacing:.2f}″ separation",color=color,lw=1.8,marker="o",ms=2)
    ax.set_title(f"{psf:.2f}″ nominal PSF")
    ax.set_xlabel("Cut position (arcsec)")
    ax.grid(alpha=.16)
axes[0,0].set_ylabel("Normalized residual")
axes[0,0].legend(fontsize=7,frameon=False)
ax = axes[0,2]
null = j["single_ridge_false_positive_controls"]
populations = [[z["selected_two"]["fraction"] for z in null if z["curved_continuum"]==c] for c in (False,True)]
for a,(v,color) in enumerate(zip(populations,colors)):
    ax.scatter(np.full(len(v),a)+np.linspace(-.19,.19,len(v)),v,color=color,alpha=.72,s=9)
    ax.hlines(np.mean(v),a-.3,a+.3,color="#192e35",lw=2)
ax.set(ylim=(-.02,1.03),xlim=(-.5,1.5),xticks=(0,1),xticklabels=("Linear","Curved"),ylabel="Fraction selecting two")
ax.set_title("Manufactured single-ridge null")
ax.grid(axis="y",alpha=.16)
for ax,cov in zip(axes[1],("independent","correlated","smooth_spatial")):
    rs = [r for r in j["main_two_ridge_grid"] if (r["psf"],r["snr"],r["covariance"])==(.34,16,cov)]
    z = np.array([[next(r for r in rs if r["true_sep"]==s and r["true_ratio"]==v)["selected_and_correct_two"]["fraction"]
                   for v in ratio] for s in sep])
    im = ax.imshow(z,vmin=0,vmax=1,cmap="viridis",aspect="auto")
    for k,l in np.ndindex(z.shape):
        ax.text(l,k,f"{100*z[k,l]:.0f}",ha="center",va="center",fontsize=8,color="white" if z[k,l]<.6 else "#131b1c")
    ax.set_xticks(range(len(ratio)),[f"{v:.2f}" for v in ratio])
    ax.set_yticks(range(len(sep)),[f"{v:.2f}" for v in sep])
    ax.set_title(cov.replace("_"," ").capitalize())
    ax.set_xlabel("Weaker / stronger input peak")
axes[1,0].set_ylabel("Input separation (arcsec)")
fig.colorbar(im,ax=axes[1,:],location="bottom",shrink=.68,pad=.02,label="Joint selection and recovery · 0.34″ PSF, sample S/N 16")
fig.suptitle("Manufactured transverse ridge discrimination",fontweight="bold")
fig.savefig(root/"manufactured.png",dpi=150,metadata={"Software":"matplotlib"})
