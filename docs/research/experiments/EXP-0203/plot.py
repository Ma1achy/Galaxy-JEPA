"""Render normalized native profiles and actual standardized residuals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
series=json.loads((root/'local-raw'/'diagnostic-series.json').read_text())
rest={'H I Pa delta':1.00521,'H I Br gamma':2.16612,'H2 1-0 S(1)':2.12183,'H2 1-0 O(5)':3.23499}
panels=[('HII','H I Pa delta'),('HII','H I Br gamma'),('DF3','H I Pa delta'),
        ('DF3','H I Br gamma'),('DF3','H2 1-0 S(1)'),('DF3','H2 1-0 O(5)')]
f,ax=plt.subplots(4,3,figsize=(13.2,9),layout='constrained',
                  gridspec_kw={'height_ratios':[2.1,1,2.1,1]})
for j,(ap,line) in enumerate(panels):
    r,c=(j//3)*2,j%3
    p=series[ap][line]
    w=(np.asarray(p['wavelength_um'])-rest[line])*1000
    y=np.asarray(p['observed_mjy_sr'])
    e=np.asarray(p['unc_mjy_sr'])
    common=series[ap][line]['fits']
    a,b=ax[r,c],ax[r+1,c]
    a.plot(w,y,'k.',ms=4,label='Observed')
    for k,label,color in [('0.0-one','Single line','tab:blue'),('0.0-fe','Plus [Fe II]','tab:orange')]:
        if k not in common:
            continue
        fit=common[k]
        a.plot(w,fit['fitted_mjy_sr'],lw=1.25,color=color,label=label)
        b.plot(w,np.asarray(fit['residual_mjy_sr'])/e,'.-',lw=.9,ms=3,color=color)
    a.axvline(0,color='.6',ls=':',lw=.8)
    a.set_title(f'{ap} · {line}')
    a.legend(fontsize=8,loc='upper left')
    b.axhline(0,color='.4',lw=.75)
    b.axhspan(-3,3,color='.8',alpha=.27)
    b.set_xlabel('Offset from vacuum line (nm)')
    if c==0:
        a.set_ylabel('Aperture mean (MJy/sr)')
        b.set_ylabel('Residual / noise scale')
    a.tick_params(labelbottom=False)
f.savefig(root/'fit-diagnostics.png',dpi=145)
