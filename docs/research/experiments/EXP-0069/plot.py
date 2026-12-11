"""Plot the preregistered sensitivity. No empirical line/continuum data."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base=Path(__file__).parent
doc=json.loads((base/'results.json').read_text())
colors={.6:"#4c78a8",1.0:"#72b7b2",1.9:"#f58518",3.0:"#b279a2"}
fig,axes=plt.subplots(3,3,figsize=(10,7),sharex=True,sharey=True)
for i,seed in enumerate(("628","7","941")):
    row=doc["scenes"][seed]
    for j,ax in enumerate(axes[i]):
        continuum=row["continuum_fixed"][j]["bounded_contrast"]
        c0=row["line_baseline"][j]["bounded_contrast"]-continuum
        for ell,color in colors.items():
            values=[v for v in row["candidates"] if v["core_kpc"]==.15 and v["lambda_kpc"]==ell and v["source"]=="all"]
            x=[0]+[v["transfer_fraction"] for v in values]
            y=[c0]+[v["line_profiles"][j]["bounded_contrast"]-continuum for v in values]
            ax.plot(x,y,marker='o',ms=4,label=f'{ell:g} kpc',color=color)
        compact=next(v for v in row["candidates"] if v["source"]=="compact_proxy")
        ax.scatter([.37],[compact["line_profiles"][j]["bounded_contrast"]-continuum],
                   c="#333333",marker="D",s=24,label="Compact proxy")
        ax.axhline(0,color='#888888',lw=.6)
        ax.grid(axis='y',alpha=.25)
        if i==0:
            lo,hi=row["line_baseline"][j]["stratum_arcsec"]
            ax.set_title(f'{lo}–{hi} arcsec')
        if j==0: ax.set_ylabel(f'Seed {seed}')
        if i==2: ax.set_xlabel('Transferred fraction of eligible flux')
axes[0,2].legend(frameon=False,fontsize=8,loc='lower left')
fig.suptitle('Projected F657N redistribution reduces the arm contrast gap',fontsize=13)
fig.supylabel('F657N nebular contrast minus continuum contrast',x=.015)
fig.subplots_adjust(left=.12,right=.98,top=.90,bottom=.10,wspace=.12,hspace=.16)
fig.savefig(base/'dig_contrast_sweep.png',dpi=200)
