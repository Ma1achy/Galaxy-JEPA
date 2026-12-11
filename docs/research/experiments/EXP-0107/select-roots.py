"""Choose the flux extremes in predefined narrow, middle, and broad cluster bins."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

packed, experiment = map(Path,sys.argv[1:])
sys.path.insert(0,str(experiment/'EXP-0094'))
sys.path.insert(0,str(experiment/'EXP-0090'))
from attribute import band, checked_buffer

metadata_raw = (packed/'inputs.json').read_bytes()
data = json.loads(metadata_raw)
seed = '628'
macro = checked_buffer(packed,data['seeds'][seed]['paths']['roots']).reshape(8951,16)
lut = checked_buffer(packed,data['compiledLut'])
flags = macro.view('<u4')[:,3] >> 14
scale = data['cameraScalePx']
axes = np.maximum(macro[:,4:7].astype(float),.008)*scale
diameter = 2.*np.sqrt(np.max(axes**2,axis=1)+.09)
project = np.array(data['cameraMatrix']).reshape(3,3)
centres = macro[:,:3].astype(float)@project[:2].T*scale+(data['camera']['width']-1)*.5
continuum, nebula = band(macro,flags,lut)
flux = continuum + nebula
all_clusters = np.arange(3350,4351)
# Avoid a clipped field or crowded nucleus. Restrict projected radii to 65–125 arcsec.
radius = np.hypot(*(centres-(data['camera']['width']-1)*.5).T)*data['scenePixelArcsec']
eligible = all_clusters[(radius[all_clusters]>=65.) & (radius[all_clusters]<125.)]
diameter_quantiles = np.quantile(diameter[eligible],[0,.20,.40,.60,.80,1])
chosen = []
for role, lo, hi in zip(('narrow','middle','broad'),
                       diameter_quantiles[[0,2,4]], diameter_quantiles[[1,3,5]],strict=True):
    pool = eligible[(diameter[eligible]>=lo) & (diameter[eligible]<=hi)]
    order = pool[np.argsort(flux[pool],kind='stable')]
    # Use the 15th and 85th percentile rank to avoid effectively subtracted-out
    # tertiary/final entrance roots and outlying special emitters.
    for brightness, rank in [('faint',.15),('bright',.85)]:
        slot = int(order[round(rank*(len(order)-1))])
        chosen.append({'slot':slot,'diameter_bin':role,'brightness_rank':rank,
                       'brightness_group':brightness,'predicted_diameter_px':diameter[slot],
                       'pixel_centre_x_y':centres[slot].tolist(),
                       'unattenuated_intrinsic_f814w_nmgy':flux[slot]})
print(json.dumps({'seed':628,'packed_meta_sha256':sha256(metadata_raw).hexdigest(),
                  'selection':'15th and 85th F814W flux ranks in 0–20, 40–60, 80–100th diameter percentile bins; projected sky 65–125 arcsec',
                  'slots':chosen},indent=2))
