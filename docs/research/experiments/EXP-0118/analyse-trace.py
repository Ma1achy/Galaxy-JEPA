"""Localize split closure to the output clamp using sparse native raster traces."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('capture',type=Path)
args=parser.parse_args()
root=args.capture
manifest_raw=(root/'trace-manifest.json').read_bytes()
manifest=json.loads(manifest_raw)
first=json.loads((root/'output-manifest.json').read_bytes())
area=np.square(np.float32(256/first['side']))
labels=('parent','family-off','continuum-y','nebular-y')
results={}
for zoom,case in manifest['cases'].items():
    src={}
    prev_tras=None
    px=np.array([x['pixel'] for x in case['captures']['parent']['trace']])
    for label in labels:
        capture=case['captures'][label]
        assert capture['sha256']==first['cases'][zoom]['captures'][label]['sha256']
        plane=(root/f'z{zoom}-{label}.f32').read_bytes()
        assert sha256(plane).hexdigest()==capture['sha256']
        rows=capture['trace']
        np.testing.assert_array_equal([x['pixel'] for x in rows],px)
        raw=np.array([row['emission'] for row in rows],dtype=np.float32)
        trans=np.array([row['transmission'] for row in rows],dtype=np.float32)
        if prev_tras is not None:
            np.testing.assert_array_equal(trans,prev_tras)
        prev_tras=trans
        original=np.frombuffer(plane,dtype='<f4').reshape(3,-1)[:,px].T
        reconstructed=np.maximum(raw[:,:3],np.float32(0.))*area
        np.testing.assert_array_equal(reconstructed,original)
        src[label]={'before':raw[:,1].astype(float),'after':original[:,1].astype(float)}
    def difference(k):
        return src['continuum-y'][k]+src['nebular-y'][k]-src['parent'][k]-src['family-off'][k]
    before,after=difference('before'),difference('after')
    results[zoom]={
        'samples':len(px),'shared_transmittance_and_overdraw_exact':True,
        'raw_floor_area_identity_exact':True,
        'largest_abs_unclipped_residual':float(np.max(np.abs(before))),
        'largest_abs_clipped_residual':float(np.max(np.abs(after))),
        'worst_case_linear_index':int(px[0]),
        'worst_pixel_preclamp_y':{k:float(v['before'][0]) for k,v in src.items()},
        'worst_pixel_clamped_y':{k:float(v['after'][0]) for k,v in src.items()},
    }
a=first['cases']['5']['captures']['nominal']
b=first['cases']['48']['captures']['nominal']
assert a['witness']['children'][0]['seedId']==b['witness']['children'][0]['seedId']
pt=a['projectedEach'][1]
assert any(pt['bounds']) and not any(b['projectedEach'][1]['bounds'])
centre=first['side']*.5
small=np.array(pt['projection'][:2],dtype='<u4').view('<f4').astype(float)
predicted=centre+(small-centre)*(b['geometry']['scalePx']/a['geometry']['scalePx'])
assert (predicted<0).any()
print(json.dumps({
    'trace_manifest_sha256':sha256(manifest_raw).hexdigest(),
    'output_area_f32':float(area),
    'results':results,
    'child_viewport_witness':{
        'seed_id':a['witness']['children'][0]['seedId'],
        'fifth_zoom_pixel_centre_xy':small.tolist(),
        'zoom_48_position_extrapolated_from_literal_projection_xy':predicted.tolist(),
        'zoom_48_gpu_tile_bounds_are_zero':True,
    },
},indent=2))
