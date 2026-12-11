import hashlib
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

capture=Path(sys.argv[1])
spec=json.loads((capture/'capture.json').read_text())
assert not spec['errors']
q={(r['scene'],r['variant'],s['id']):s for r in spec['captures'] for s in r['samples']}
roles=[
    ('Antennae stock t=24 A/A','antennae_merger','stock','endpoint-24','stock','aa-24'),
    ('Antennae stock first boundary','antennae_merger','stock','left-0.000001-minus','stock','left-0.000001-plus'),
    ('Antennae candidate first boundary','antennae_merger','candidate','left-0.000001-minus','candidate','left-0.000001-plus'),
    ('Antennae shortened pre-anchor sample','antennae_merger','stock','terminal-0','candidate','terminal-0'),
    ('Antennae shortened future sample','antennae_merger','stock','terminal-1','candidate','terminal-1'),
    ('Minor merger shortened future sample','rosse_merger_minor','stock','terminal-1','candidate','terminal-1'),
]
size=spec['size']
def img(x):
    raw=(capture/x['file']).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==x['sha256']
    a=np.frombuffer(raw,dtype='<f4').reshape(3,size,size).astype('float64')
    assert np.isfinite(a).all()
    return a
metrics={}
fig,ax=plt.subplots(len(roles),3,figsize=(9,16.8),layout='constrained')
for row,(label,scene,ar,at,br,bt) in enumerate(roles):
    a,b=(q[scene,ar,at],q[scene,br,bt])
    p1,p2=img(a),img(b)
    d=p2-p1
    denom=.5*(np.abs(p1)+np.abs(p2)).sum(axis=(1,2))
    f1=np.maximum(p1,0); f2=np.maximum(p2,0)
    relative=np.abs(d).sum(axis=(1,2))/denom
    signed=d.sum(axis=(1,2))/denom
    norm=np.abs(f2/f2.sum(axis=(1,2))[:,None,None]-f1/f1.sum(axis=(1,2))[:,None,None]).sum(axis=(1,2))
    all_signal=.5*(p1+p2)
    band=1
    e=np.abs(d[band])
    tile=e.reshape(size//16,16,size//16,16).sum(axis=(1,3))
    order=np.argsort(tile.ravel())[::-1]
    loc=np.array(np.unravel_index(int(e.argmax()),(size,size)))
    residual_sort=np.sort(e.ravel())[::-1]
    high_tiles=[list(map(int,np.unravel_index(i,tile.shape)[::-1])) for i in order[:5]]
    keep=(all_signal[band] >= np.quantile(all_signal[band],.99))
    max_a=max(float(p1[band].max()),float(p2[band].max()))
    metrics[label]=dict(times=[a['time'],b['time']],absoluteL1=relative.tolist(),
        signedFlux=signed.tolist(),unitPositiveL1=norm.tolist(),peak_difference_xy=loc[::-1].tolist(),
        residual_in_top1pct_mean_brightness=float(e[keep].sum()/e.sum()),
        residual_in_top1pct_residual_pixels=float(residual_sort[:e.size//100].sum()/e.sum()),
        max_difference_in_peak_signal_units=float(e.max()/max_a),
        strongest_tile_xy=high_tiles,
        strongest_5_tiles_fraction=float(tile.ravel()[order[:5]].sum()/e.sum()),
        residual_positive_fraction=float(np.maximum(d[band],0).sum()/e.sum()),
        active_difference_pixels=int(np.count_nonzero(e)),
        same_macro=a['macroHash']==b['macroHash'],same_residual=a['residualHash']==b['residualHash'],
        same_counts_caps=a['pressure']['pressureHash']==b['pressure']['pressureHash'],
        raw_max_demand=[a['pressure']['maxDemand'],b['pressure']['maxDemand']],
        band_flux=[float(p1[band].sum()),float(p2[band].sum())])
    floor=np.quantile(all_signal[band],.58)
    vmax=np.quantile(all_signal[band],.999)
    # Each image pair uses exactly the same level and asinh stretch. A row's
    # diverging residual is in linear units; use its printed numerical scale.
    soft=(vmax-floor)/18
    display=lambda x: np.clip(np.arcsinh(np.maximum(x-floor,0)/soft)/np.arcsinh(18),0,1)
    lim=float(np.quantile(e[e>0],.99))
    ax[row,0].imshow(display(p1[band]),cmap='gray',vmin=0,vmax=1)
    ax[row,1].imshow(display(p2[band]),cmap='gray',vmin=0,vmax=1)
    ax[row,2].imshow(d[band],cmap='RdBu_r',vmin=-lim,vmax=lim)
    for col in range(3):ax[row,col].set_axis_off()
    ax[row,0].set_title(label,fontsize=10)
    ax[row,1].set_title(f'{ar} → {br} | F657N narrowband',fontsize=10)
    ax[row,2].set_title(f'B − A | ±{lim:.2g} | L1 {100*relative[band]:.5g}%',fontsize=10)
fig.savefig('actual-crops.jpg',dpi=140)
print(json.dumps(metrics,indent=2))
