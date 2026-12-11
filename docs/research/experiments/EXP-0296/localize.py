"""Check native sideband difference magnitudes at exact common-mask pixels."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from annular import geometry, prevent
from factorial import read, records

root=Path("capture")
src,rows=records(root)
m=json.loads(Path("factorial-results.json").read_text())
g=json.loads(Path("evidence/annular-layout.json").read_text())
n=src["size"]
mask=np.ones((n,n),bool)
prevent(mask,m["pressure_union"])
_,_,p,_=geometry(g,mask)
out={}
for A,B in [("off","emitters"),("dust-only","combined")]:
    pair={}
    for kind,channels in [("transmission",(0,1,2)),("emission",(3,))]:
        a=read(root,rows[A],kind,n); b=read(root,rows[B],kind,n)
        d=b.astype(float)-a.astype(float)
        d=d[list(channels)]
        outside=d[:,mask]
        diff_mask=np.max(np.abs(d),axis=0)>0
        d_tiles=set(int(i//n//16*(n//16)+(i%n)//16) for i in np.flatnonzero(diff_mask&mask))
        samples=np.array([map_coordinates(z,[p[:,:,1],p[:,:,0]],order=1,cval=0.) for z in d])
        pair[kind]={"outside_changed_pixels":int(np.count_nonzero(diff_mask&mask)),
            "outside_changed_tiles":sorted(d_tiles),"maximum_absolute_change":float(np.max(np.abs(outside))),
            "fixed_annular_sample_nonzero_counts":np.count_nonzero(samples,axis=(1,2)).tolist(),
            "fixed_annular_sample_maximum_absolute": np.max(np.abs(samples),axis=(1,2)).tolist()}
    out[A+"__"+B]=pair
print(json.dumps(out,indent=2))
