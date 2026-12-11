"""Localize any transport changes within the fixed crop and sampled collar."""
import json
from pathlib import Path

import numpy as np

from analyse import frozen_geometry, read, sample

root=Path("capture")
manifest=json.loads((root/"result.json").read_text())
plan=json.loads(Path("prospective.json").read_text())
base=json.loads(Path("layout-448.json").read_text())
crop=plan["fixed_crop_for_collar_sidebands"]
n=manifest["size"]
_,_,_,_,coords=frozen_geometry(base,plan)
coords=coords-np.array([crop["x"],crop["y"]])
frames={r["tag"]:r for r in manifest["frames"]}
result={}
for a,b in [("off","emitters"),("dust-only","combined")]:
    row={}
    for mode,ix in [("emission",[3]),("transmission",[0,1,2])]:
        v0=read(root,frames[a],mode,n,crop)[ix]
        v1=read(root,frames[b],mode,n,crop)[ix]
        diff=v1.astype(float)-v0.astype(float)
        bitdiff=v0.view("<u4")!=v1.view("<u4")
        diff_samples=np.array([sample(c,coords) for c in diff])
        row[mode]={"native_collar_crop_different_words":int(np.count_nonzero(bitdiff)),
                   "exact_404_rays":bool(np.all(diff_samples==0)),
                   "max_abs_sample_difference":float(np.max(np.abs(diff_samples)))}
    result[a+"__"+b]=row
print(json.dumps(result,indent=2))
