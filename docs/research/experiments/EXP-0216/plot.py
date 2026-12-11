import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

p=Path(sys.argv[1])
a=json.loads((p/'summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
items=(('historical','Archived stock'),('late_octave_worktree','Isolated worktree alternate'))
for i,(key,label) in enumerate(items):
    s=a['primary_chart'][key]
    x=np.array(list(s),dtype=float)
    m=np.array([v['mean'] for v in s.values()])
    rng=np.array([v['range'] for v in s.values()]).T
    axs[0].errorbar(x,m,yerr=np.abs(rng-m),fmt='o-' if i==0 else 's--',label=label,capsize=2)
axs[0].axhline(1,color='0.6',ls=':',lw=1)
axs[0].legend()
axs[0].set(xlabel='log₂ projected diameter',ylabel='Mean coefficient',title='Uniform primary texture chart',ylim=(0,1.05))
cloud=[r for r in a['cloud_order_sensitivity']['historical']['cases'] if r['branch']=='nominal']
orders=['12','20','28']
for i,c in enumerate(cloud):
    v=c['orders']
    axs[1].plot([12,20,28],[v[k] for k in orders],color='#006b80',alpha=.45,marker='o',markersize=3)
axs[1].set(xticks=[12,20,28],xlabel='Gauss–Hermite order per axis',ylabel='Weighted coefficient',
           title='Archived cloud phases, nominal size',ylim=(0,1.05))
fig.savefig(p/'native-profile.png',dpi=155)
