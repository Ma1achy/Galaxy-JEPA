"""Plot EXP-0127's converged reference and fixed-view output error."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
report=json.loads((ROOT/'summary.json').read_text())
assert report["reference_limits"]["passes"]
schemes=[("legendre","Gauss–Legendre","#3f5485"),
         ("gaussian_cdf","Gaussian CDF","#b54a34"),
         ("linear","Linear reconstruction","#378467")]
fig,axes=plt.subplots(1,2,figsize=(10.7,4.4),layout='constrained')
for key,fancy,color in schemes:
    pairs=[(int(k.split('_')[-1]),row) for k,row in report['candidate_summary'].items()
           if k.rsplit('_',1)[0]==key]
    pairs.sort()
    x=[max(v["extra_texture_taps_by_scale"]) for _,v in pairs]
    for ax,metric in zip(axes,("worst_case_band_absolute_flux_bias","worst_case_band_ray_l1")):
        y=[v[metric]*100 for _,v in pairs]
        ax.plot(x,y,'o-',label=fancy,color=color,lw=1,ms=3)
        ax.set_xscale('symlog',linthresh=4)
        ax.set_yscale('log')
        ax.set_xlabel("Maximum extra 3D texture lookups per ray")
        ax.set_ylabel("Worst fixed case/band error (%)")
        ax.grid(True,which="major",alpha=0.28)
for ax,label,threshold in zip(axes,("Integrated flux bias","Integrated absolute ray error"),(2,10)):
    ax.axhline(threshold,color="#777777",linestyle="--",lw=1)
    ax.set_title(label,loc="left")
axes[1].legend(frameon=False,loc="upper right")
fig.suptitle("Sampling the fixed H II texture along rays")
fig.savefig(ROOT/'low-node-error-cost.png',dpi=150)
