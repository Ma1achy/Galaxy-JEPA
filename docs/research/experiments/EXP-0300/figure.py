"""Visualize paired outer source-centre shifts and actually rendered residuals."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np

metrics=json.loads(Path("ledger-results.json").read_text())
cohort=np.genfromtxt("contributors.csv",delimiter=",",names=True)
profiles=np.load("profiles.npz")
r=profiles["radius"]
outer=metrics["windows"]["r"]
fig,ax=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
fig.suptitle("EXP-0300 · Camera-base positions near the fixed outer trough")
r0=cohort["legacy_radius"]-outer
r1=cohort["relocated_radius"]-outer
marks=10+18*np.sqrt(np.minimum(cohort["luminosity"],4))
ax[0].scatter(r0,r1,s=marks,color="#315a81",alpha=.55,linewidth=0)
ax[0].plot([-23,23],[-23,23],color="#777",lw=.8)
ax[0].axvspan(-1.5,1.5,color="#d8d8d8",alpha=.5,zorder=-1)
ax[0].axhspan(-1.5,1.5,color="#d8d8d8",alpha=.5,zorder=-1)
ax[0].set(xlim=(-14,14),ylim=(-21,21),xlabel="Legacy radius from centre (px)",
    ylabel="Relocated radius from centre (px)",title="Matched source centres")
bands=("F814W","F657N","F555W")
visible=abs(r-outer)<=15
extent=np.concatenate([(profiles[f"camera-only_{group}_{band}"]-profiles[f"off_{group}_{band}"])[visible]
    for group in ("native","projection") for band in bands])
vertical=float(extent.min())*1.15,float(extent.max())*1.25
for panel,group,title_label in [(ax[1],"native","Native camera-only residual"),(ax[2],"projection","Unattenuated aperture approximation")]:
    for band,color in zip(bands,("#345675","#963b39","#426b56")):
        delta=profiles[f"camera-only_{group}_{band}"]-profiles[f"off_{group}_{band}"]
        panel.plot(r-outer,delta,color=color,label=band,lw=1.15)
    panel.axhline(0,color="#777",lw=.8)
    panel.axvspan(-1,1,color="#d8d8d8",alpha=.5,zorder=-1)
    panel.axvspan(-9,-5,color="#e5b768",alpha=.25,zorder=-1)
    panel.axvspan(5,9,color="#e5b768",alpha=.25,zorder=-1)
    panel.set(xlim=(-15,15),ylim=vertical,xlabel="Radius from centre (px)",ylabel="Mean linear intensity change",
            title=title_label)
ax[2].legend(loc="lower right",frameon=False)
fig.savefig("outer-source-ledger.png",dpi=144)
