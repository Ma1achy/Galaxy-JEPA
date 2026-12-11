"""Exploratory distinction between pixel interaction and profile nonlinearity."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from annular import contrast, geometry, prevent
from factorial import read, records

capture=Path(sys.argv[1])
factorial=json.loads(Path(sys.argv[2]).read_text())
if not factorial["exact_repeat_and_archive_controls"]:
    raise ValueError("Exact native controls failed")
meta,shots=records(capture)
side=meta["size"]
layout=json.loads(Path("evidence/annular-layout.json").read_text())
mask=np.ones((side,side),bool)
prevent(mask,factorial["pressure_union"])
radius,_,points,_=geometry(layout,mask)
outer=factorial["windows_eq_px"]["outer"]
images=[read(capture,shots[tag],"raster",side).astype(float)
        for tag in ("off","macro-only","camera-only","emitters")]
report={}
for name,legacy,macro,camera,together in zip(("F814W","F657N","F555W"),*images):
    prediction=macro+camera-legacy
    residual=together-prediction
    floor=max(np.median(legacy[legacy>0])*1e-6,1e-30)
    def profile(image):
        sampled=map_coordinates(image,[points[:,:,1],points[:,:,0]],order=1)
        return np.median(np.log(np.maximum(sampled,floor)),axis=1)
    native=contrast(profile(together),outer,radius)
    reconstructed=contrast(profile(prediction),outer,radius)
    normalization=np.abs(together[mask]).sum()
    report[name]={"native_outer_contrast":native,"linear_prediction_outer_contrast":reconstructed,
           "outer_contrast_residual":native-reconstructed,"masked_relative_l1":np.abs(residual[mask]).sum()/normalization,
           "masked_relative_signed_flux":residual[mask].sum()/normalization,
           "masked_negative_prediction_pixels":int(np.count_nonzero((prediction<0)&mask))}
print(json.dumps(report,indent=2,allow_nan=False))
