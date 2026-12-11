"""Produce narrowly cropped signed contributions from the gated native buffers."""
import json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

root=Path(__file__).resolve().parent
size=1280
d={k:np.memmap(root/(k+'.f32'),dtype='<f4',mode='r',shape=(size,size,4))
   for k in ('stock','removed','floor','compat')}
v=np.asarray(d['stock'][:,:,1],float)-np.asarray(d['removed'][:,:,1],float)
y,x=np.unravel_index(np.argmin(v),v.shape)
sl=np.s_[y-40:y+41,x-40:x+41,1:3]
layers={k:np.asarray(d[k][sl],float)-np.asarray(d['removed'][sl],float) for k in ('stock','floor','compat')}
fig,axes=plt.subplots(2,4,figsize=(10.0,5.8),layout='constrained')
meta={'center_xy':[int(x),int(y)],'crop_side':81,'bands':['F657N','F814W'],'stretch':[]}
for j,band in enumerate(meta['bands']):
    af=[layers[k][:,:,j] for k in ('stock','floor','compat')]
    top=np.percentile(abs(af[0]),99.7)
    soft=top/10
    difference=af[2]-af[0]
    lim=np.percentile(np.abs(difference),99.7)
    meta['stretch'].append(dict(max_stock_percentile=float(top),soft=float(soft),delta_limit=float(lim)))
    for i,(name,a) in enumerate(zip(('Stock root','Floored root','Compatible root','Compatibility − stock'),[*af,difference])):
        ax=axes[j,i]
        if i<3:
            aa=np.arcsinh(a/soft)
            v=np.arcsinh(top/soft)
            ax.imshow(aa,cmap='coolwarm',norm=TwoSlopeNorm(0,-v,v),origin='lower')
        else:
            ax.imshow(a,cmap='coolwarm',norm=TwoSlopeNorm(0,-lim,lim),origin='lower')
        ax.plot(40,40,'k+',ms=5)
        if j==0: ax.set_title(name)
        if i==0: ax.set_ylabel(band)
        ax.set_xticks([])
        ax.set_yticks([])
fig.suptitle("EXP-0161 · Signed slot 3106 contribution at 48× ")
fig.savefig(root/'signed-root.png',dpi=145)
(root/'figure-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
