"""Assess the predeclared collar coverage; never fit windows or select angles post hoc."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates
from texel import scale_texel_coordinate

base=json.loads(Path("layout-448.json").read_text())
plan=json.loads(Path("prospective.json").read_text())
center=np.array(base["screen_core"])
basis=np.array(base["rotation"]).reshape(3,3)[:2]@np.array([base["gals"][0]["e1"],base["gals"][0]["e2"]]).T
theta=np.linspace(0,2*np.pi,720,endpoint=False)
ray=np.stack([np.cos(theta),np.sin(theta)],axis=1)@basis.T

def mask(size,tiles):
    n=size//16
    m=np.full((size,size),True)
    for tile in tiles:
        if not 0<=tile<n*n:
            raise ValueError("Pressure tile outside captured viewport")
        x,y=tile%n*16,tile//n*16
        m[y:y+16,x:x+16]=False
    return m

def footprint(m,points):
    return map_coordinates(m.astype(float),[points[:,:,1],points[:,:,0]],order=1,cval=0.)>.99999

old=center+np.arange(16.,225)[:,None,None]*ray[None,:,:]
y_cutoff=plan["y_cutoff_reference_texel_index"]
valid=footprint(mask(448,[41,69,71,713]),old)&(old[:,:,1]>=y_cutoff)
target=valid.all(axis=0)
assert target.sum()==404
collar_r=base["radii_eq_px"][0]+np.array([-1,0,1])
radii=np.r_[collar_r,4.,5.,6.,11.,12.,13.]
collar=center+radii[:,None,None]*ray[None,target,:]
old_valid=footprint(mask(448,[41,69,71,713]),collar)
assert not np.all(old_valid)
if sys.argv[1]=="--baseline-demo":
    n=448
    tiles=[41,69,71,713]
    report={"diagnostic":"archived mask geometry only","size":n,"pressure_tiles":tiles}
else:
    meta=json.loads(Path(sys.argv[1]).read_text())
    if not meta.get("runnerComplete") or meta.get("fatal") or meta.get("errors"):
        raise ValueError("Native report incomplete")
    n=meta["size"]
    assert n==plan["selection"]["detector_size"]
    tiles=sorted(set().union(*(set(row["pressure"]) for row in meta["frames"])))
    report={"size":n,"pressure_tiles":tiles}
K=n/448
scaled_old=scale_texel_coordinate(old,K)
scaled_y_cutoff=scale_texel_coordinate(y_cutoff,K)
assert np.all((scaled_old[:,:,1]>=scaled_y_cutoff)==(old[:,:,1]>=y_cutoff))
points=scale_texel_coordinate(collar,K)
safe=footprint(mask(n,tiles),points)
report.update({"fixed_angles":int(target.sum()),"scaled_y_cutoff_texel_index":scaled_y_cutoff,"supporting_all_radii_angles":int(np.all(safe,axis=0).sum()),
    "per_radius_unavailable_samples":np.count_nonzero(~safe,axis=1).tolist(),
    "collar_supported":bool(np.all(safe)),
    "rule":"A single missing fixed reference sample leaves the collar unavailable."})
print(json.dumps(report,indent=2))
