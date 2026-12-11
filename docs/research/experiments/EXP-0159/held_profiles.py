"""Test transport of one field's width scale to independent detector positions."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import sys

import numpy as np

here = Path(__file__).resolve().parent
with redirect_stdout(io.StringIO()):
    trial = runpy.run_path(str(here/'compare.py'))
assert trial['module_path'] is not None
profile_set = trial['meta']['fields']
gates = trial['gate']['verified']
model = trial['model']
summary = trial['summary']
bands = trial['bands']
keys = sorted(profile_set)
assert len(keys) == 2

def width(record):
    return float(np.sqrt(np.prod(record['native_FWHM_row_column_arcsec'])))

rows = []
with np.load(trial['arrays']) as data:
    for key, held_key in (keys,keys[::-1]):
        train = profile_set[key]
        held = profile_set[held_key]
        scale = gates[held_key]['native_pixel_scale_arcsec']
        axis = (np.arange(51)-25)*scale
        radius = np.hypot(axis[:, None], axis)
        for band_id,index in zip('gri',(1,2,3)):
            band = bands[f'sdss.{band_id}']
            train_qa = train['psField_QA']['ugriz_catalogue_PSF_width_arcsec'][index]
            held_qa = held['psField_QA']['ugriz_catalogue_PSF_width_arcsec'][index]
            ratio = width(train['positions'][band_id]['field_centre']) / train_qa
            held_width = float(ratio * held_qa)
            fixed = {}
            for label,value in [('registry',band['typical_psf_fwhm_arcsec']),
                                ('held_field_qa',held_qa),('other_field_scale',held_width)]:
                fixed[label] = model({**band,'typical_psf_fwhm_arcsec':float(value)},scale,1)[0]
            for name, entry in held['positions'][band_id].items():
                observed = data[f'{held_key}_{band_id}_{name}']
                oracle = model({**band,'typical_psf_fwhm_arcsec':width(entry)},scale,1)[0]
                rows.append({'training_field':train['sdss_field'],'held_field':held['sdss_field'],
                             'location':name,'band':band_id,'calibrated_seeing_ratio':ratio,
                             'errors':{label:summary(observed,vector,radius)['signed_core_l1']
                                       for label,vector in {**fixed,'target_width_oracle':oracle}.items()}})
print(json.dumps({'outcomes':rows},indent=2))
