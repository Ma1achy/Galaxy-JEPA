"""Compare projected H II flux changes on matched orthographic footprints."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

captures = {int(scale): Path(value) for scale, value in zip((5,48),sys.argv[1:],strict=True)}
case = {scale: json.loads((path/'root-witness.json').read_text())['cases'][str(scale)]
        for scale, path in captures.items()}
cams = {scale: record['fixed_camera'] for scale,record in case.items()}
assert all({k:v for k,v in c.items() if k!='zoom'}=={k:v for k,v in cams[5].items() if k!='zoom'}
           and c['zoom']==z and c['persp']==0 and not c['autoPersp'] for z,c in cams.items())
assert case[5]['slot'] == case[48]['slot'] == 3106
# cameraScalePx() scales precisely with zoom in both held poses.
scale_ratio = cams[48]['zoom'] / cams[5]['zoom']
width,height=cams[5]['width'],cams[5]['height']


def load(path):
    digests={f:digest for digest,f in (line.split(maxsplit=1) for line in (path/'raw-sha256.txt').read_text().splitlines())}
    selected={}
    for stem in ('stock','removed','floor','compat','restored'):
        f=path/f'{stem}.f32'
        assert hashlib.sha256(f.read_bytes()).hexdigest() == digests[f.name]
        selected[stem]=np.memmap(f,dtype='<f4',mode='r',shape=(height,width,4))
    return selected


def aperture(height_px,width_px):
    px=np.arange(width)
    py=np.arange(height)
    x=np.maximum(0,np.minimum(px+1,width/2+width_px/2)-np.maximum(px,width/2-width_px/2))
    y=np.maximum(0,np.minimum(py+1,height/2+height_px/2)-np.maximum(py,height/2-height_px/2))
    return y[:,None]*x[None,:]


rows = {}
for zoom,path in captures.items():
    images=load(path)
    stock, removed = images['stock'],images['removed']
    assert np.array_equal(stock,images['restored'])
    assert all(np.array_equal(a[:,:,3],stock[:,:,3]) for a in images.values())
    extent=np.any(stock[:,:,:3]!=removed[:,:,:3],axis=2)
    y,x=np.where(extent)
    border=np.r_[extent[0],extent[-1],extent[1:-1,0],extent[1:-1,-1]]
    result={'source_difference_bbox_xyxy':[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
            'nonzero_border_pixels':int(border.sum()),'apertures':{}}
    for label,physical_frac in [('full_capture',None),('shared_viewport',1.0),('shared_inner_80pct',.8),('shared_inner_65pct',.65)]:
        frac=1.0 if physical_frac is None else physical_frac*zoom/48
        weights=aperture(height*frac,width*frac)
        result['apertures'][label]={}
        for band,j in [('F657N',0),('F814W',2)]:
            stock_root=stock[:,:,j].astype(float)-removed[:,:,j]
            nominal=float((stock_root*weights).sum())
            assert nominal>0
            result['apertures'][label][band]={
                'stock_root_aperture_sum':nominal,
                'fraction_full_stock_root':nominal/float(stock_root.sum()),
                'floor_delta_fraction':float(((images['floor'][:,:,j].astype(float)-stock[:,:,j])*weights).sum()/nominal),
                'compatibility_delta_fraction':float(((images['compat'][:,:,j].astype(float)-stock[:,:,j])*weights).sum()/nominal),
            }
    rows[zoom]=result
print(json.dumps({'zoom_scale_ratio':scale_ratio,'camera':cams,'captures':rows},indent=2))
