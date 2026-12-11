"""Render observed native band pairs and residuals with matched stretches."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

base = Path(__file__).resolve().parent
manifest = json.loads((base / 'capture-manifest.json').read_text())
target = ('628-z5-raster', '628-z48-raster', '7-z12-scene', '941-z12-scene')
rows = {1:'F657N',2:'F814W'}

def native(label, band, version):
    shape = manifest['frames'][label]['shape']
    image = np.memmap(base / 'rasters' / f'{label}-{version}.f32', mode='r', dtype='<f4', shape=tuple(shape))
    width = 512
    y,x = shape[1]//2,shape[2]//2
    return image[band,y-width//2:y+width//2,x-width//2:x+width//2].astype(float)

stretches = {}
fig,axes=plt.subplots(len(target),6,figsize=(13.5,9.1),layout='constrained')
for row,label in enumerate(target):
    stretches[label]={}
    for j,(band,name) in enumerate(rows.items()):
        a,b=(native(label,band,v) for v in ('stock-a','candidate'))
        top=float(np.percentile(np.maximum(a,b),99.5))
        soft=max(top/12,1e-15)
        d=b-a
        residual=max(float(np.percentile(np.abs(d),99.5)),1e-12)
        stretches[label][name]={'shared_99_5_flux':top,'arcsinh_softening_flux':soft,'residual_cut_each_side':residual}
        for k,(data,title) in enumerate(((a,'Stock'),(b,'Floor'))):
            ax=axes[row,j*3+k]
            ax.imshow(np.arcsinh(data/soft), cmap='gray', vmin=0, vmax=np.arcsinh(top/soft), origin='lower')
            if row==0: ax.set_title(name+' '+title)
        ax=axes[row,j*3+2]
        ax.imshow(d,cmap='coolwarm',norm=TwoSlopeNorm(0,-residual,residual),origin='lower')
        if row==0: ax.set_title(name+' signed difference')
    axes[row,0].set_ylabel(label)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle('EXP-0123 · Native linear 512-pixel crops · Stock and floor share a stretch within each pair')
fig.savefig(base/'native-hii-pairs.jpg',dpi=145)
(base/'native-figure-stretches.json').write_text(json.dumps(stretches,indent=2)+'\n')
