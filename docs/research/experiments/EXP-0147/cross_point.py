"""Compare the new whole point-star archetype with the old base-slot DEV capture."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
p=ArgumentParser(description=__doc__)
p.add_argument("archived_exp0098",type=Path)
args=p.parse_args()
current=json.loads((root/"manifest.json").read_text())
previous=json.loads((args.archived_exp0098/"output-manifest.json").read_text())
for name in ("camera","side","sceneArcsecPerHr","scenePixelArcsec"):
    assert current[name]==previous[name]
assert previous["filters"][2]==current["filters"][1]=="hst.acs.f814w"
n=current["side"]
result={}
for s in ("7","628","941"):
    old=args.archived_exp0098/f"only-{s}.f32"
    f=root/"point"/f"{s}.f32"
    old_sha=sha256(old.read_bytes()).hexdigest()
    new_sha=sha256(f.read_bytes()).hexdigest()
    assert old_sha==previous["captures"][s]["only"]["sha256"]
    assert new_sha==current["captures"]["point"][s]
    slots=previous["captures"][s]["only"]["slots"]
    assert slots["base"]==26000 and slots["activeTotalSlots"]==slots["macroAndLodSlots"]+slots["base"]
    old_plane=np.fromfile(old,dtype="<f4").reshape(3,n,n)[2]
    new_plane=np.fromfile(f,dtype="<f4").reshape(3,n,n)[1]
    assert old_plane.tobytes()==new_plane.tobytes()
    a,b=old_plane.astype(float),new_plane.astype(float)
    assert np.isfinite(a).all() and np.isfinite(b).all() and (a>=0).all() and (b>=0).all()
    result[s]={"f814w_pixel_bytes_exact":True,"old_signed_raster_base_slots":slots, "old_sha256":old_sha,"new_sha256":new_sha,
               "point_archetype_over_base_flux":float(b.sum()/a.sum()),
               "absolute_difference_relative_to_old_l1":float(np.abs(b-a).sum()/a.sum()),
               "shape_l1_after_each_unit_normalization":float(np.abs(b/b.sum()-a/a.sum()).sum()),
               "nonzero_footprint_jaccard":float(np.sum((a>0)&(b>0))/np.sum((a>0)|(b>0)))}
print(json.dumps({"older_capture_filters":previous["filters"],"new_capture_filters":current["filters"],
                  "comparison":"Cross-capture residual only; equal F814W channel but different companion band selection and readback conditions.",
                  "results":result},indent=2))
