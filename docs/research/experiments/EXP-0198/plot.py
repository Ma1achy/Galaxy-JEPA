"""Inspect observed aperture spectra inside the frozen wavelength requests."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parent
spectra=json.loads((root/'local-raw'/'aperture-spectra.json').read_text())
centres={'H I Pa delta':1.00494,'H I Br gamma':2.16612,'H2 1-0 S(1)':2.12183,'H2 1-0 O(5)':3.23499}
fig,axes=plt.subplots(1,4,figsize=(15,3.8),layout='constrained')
for ax,(line,c) in zip(axes,centres.items()):
    for ap,color in [('HII','tab:blue'),('DF3','tab:orange')]:
        if line not in spectra[ap]:
            continue
        spectrum=spectra[ap][line]
        w=np.array(spectrum['wave_um'])
        f=np.array(spectrum['surface_brightness_mjy_sr'])
        x=(w-c)*2700/c
        side=(abs(x)>=5)&(abs(x)<=12)
        p=np.polyfit(x[side],f[side],1)
        y=f-np.polyval(p,x)
        ax.plot((w-c)*1000,y,'.-',label=ap,color=color,lw=1)
    ax.axvspan(-3*c/2.7,3*c/2.7,color='gray',alpha=.15)
    ax.axvline(0,ls=':',lw=.8,color='black')
    if line=='H I Pa delta':
        ax.axvline((1.00521-c)*1000,ls='--',lw=.9,color='green',label='Vacuum Paδ')
    if line=='H I Br gamma':
        ax.axvline((2.1644-c)*1000,ls='--',lw=.9,color='green',label='[Fe II]')
    ax.set_title(line)
    ax.set_xlabel('Offset from frozen centre (nm)')
    ax.legend(fontsize=8)
axes[0].set_ylabel('Continuum-subtracted aperture mean (MJy/sr)')
fig.savefig(root/'profiles.png',dpi=130)
