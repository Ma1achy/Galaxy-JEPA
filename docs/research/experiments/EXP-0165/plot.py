"""Plot held profile errors in the two primary bands."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

folder=Path(__file__).parent
report=json.loads((folder/'report.json').read_text())
knots=report['held_profiles']
fig,axes=plt.subplots(1,2,figsize=(9,3.65),layout='constrained',sharey=True)
selected={'original_linear':'Six knots, linear','profile_linear':'Eight transition knots, linear',
          'profile_pchip':'Eight transition knots, PCHIP','fixed_profile':'Exact profile reference'}
for ax,target,title in zip(axes,('assigned','signed_compatibility'),
                           ('Assigned source budget','Legacy signed volume compatibility')):
    for key,name in selected.items():
        errors=[100*max(np.abs(r['measurements'][str(x)]['relative_errors'][key][target])[2:4].max()
                        for r in report['records']) for x in knots]
        ax.plot(knots,errors,marker='.',label=name)
    ax.set_xlabel('Texture profile (log₂ diameter)')
    ax.set_title(title)
    ax.axhline(1,color='black',linewidth=.8,linestyle='--',label='1% screen')
    ax.set_ylim(0,3.6)
    ax.grid(alpha=.2)
axes[0].set_ylabel('Worst F657N or F814W budget error (%)')
axes[1].legend(fontsize=8)
fig.suptitle('Held-profile interpolation on eight packed H II roots')
fig.savefig(folder/'held-profile-errors.png',dpi=150)
