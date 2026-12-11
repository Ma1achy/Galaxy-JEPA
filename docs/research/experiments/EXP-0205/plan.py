"""Check exact Orion strip footprint and byte-range costs without opening image arrays."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
import numpy as np

root=Path(__file__).resolve().parent
worktree,prior,prereg=map(Path,sys.argv[1:4])
gate=json.loads((prior/'gate.json').read_text())
ap=json.loads((prereg/'apertures.json').read_text())['fields']
hdr=json.loads((root/'headers.json').read_text())
safe_catalogues={}
for name,expected in gate['partitions'].items():
    raw=(worktree/'datasets/splat_realism_bench'/name).read_bytes()
    assert sha256(raw).hexdigest()==expected['sha256']
    doc=json.loads(raw)
    rows=doc.get('entries',[])+doc.get('extended_cutouts',[])+doc.get('roman_first_images',[])
    if name=='manifest.json':
        parent,=[r for r in rows if r.get('uid')==gate['parent_uid']]
        assert parent['split']=='DEV' and parent['object_id']=='orion_m42'
    hs=[r for r in rows if r.get('split')=='HOLDOUT']
    assert len(hs)==expected['protected_footprints_screened']
    safe_catalogues[name]=(SkyCoord([r['ra'] for r in hs],[r['dec'] for r in hs],unit='deg'),
                           np.array([r['fov_deg'] for r in hs])*3600/np.sqrt(2))
pcoord=SkyCoord(parent['ra'],parent['dec'],unit='deg')
pradius=parent['fov_deg']*1800
start=SkyCoord(*ap['HII']['centre_icrs_deg'],unit='deg')
end=SkyCoord(*ap['DF3']['centre_icrs_deg'],unit='deg')
centre=start.directional_offset_by(start.position_angle(end),start.separation(end)/2)
pa=centre.position_angle(end).radian
width,height=8.,26.
kernel_guard=.90
regions={}


def tangent(x,y):
    return centre.spherical_offsets_by((x*np.cos(pa)+y*np.sin(pa))*u.arcsec,
                                       (-x*np.sin(pa)+y*np.cos(pa))*u.arcsec)


def pixel_edges(wcs,x0,x1,y0,y1):
    return wcs.pixel_to_world([x0-.5,x1+.5,x1+.5,x0-.5],[y0-.5,y0-.5,y1+.5,y1+.5])


def cap_proof(vertices):
    origin=SkyCoord(vertices.cartesian.mean()).icrs
    cap=float(origin.separation(vertices).arcsec.max())
    sky_sep=pcoord.separation(vertices).arcsec
    return {'parent_margin_arcsec':float(pradius-sky_sep.max()),
            'protection_clearance_arcsec':{name:float(np.min(origin.separation(coords).arcsec-radii)-cap)
                                           for name,(coords,radii) in safe_catalogues.items()},
            'corners_icrs_deg':list(zip(vertices.ra.deg.tolist(),vertices.dec.deg.tolist()))}


def components(s):
    for part in re.split(r'POLYGON(?: ICRS)?\s+',s)[1:]:
        coords=np.asarray([float(x) for x in part.split()]).reshape(-1,2)
        yield SkyCoord(coords[:,0],coords[:,1],unit='deg')


def edge_margin(points, polygon):
    """Signed minimum to polygon segments using small-field offset coordinates."""
    x,y=centre.spherical_offsets_to(points)
    u1,u2=centre.spherical_offsets_to(polygon)
    poly=np.column_stack((u1.arcsec,u2.arcsec))
    pts=np.column_stack((x.arcsec,y.arcsec))
    ending=np.roll(poly,-1,axis=0)
    vec=ending-poly
    rel=pts[:,None,:]-poly[None,:,:]
    l=np.clip(np.sum(rel*vec[None,:,:],axis=-1)/np.sum(vec*vec,axis=-1),0,1)
    distances=np.linalg.norm(rel-l[:,:,None]*vec,axis=-1).min(axis=1)
    x0,y0=poly.T
    x1,y1=ending.T
    yy=pts[:,1,None]
    crosses=(y0>yy)!=(y1>yy)
    ab=x0+(yy-y0)*(x1-x0)/np.where(y1==y0,1,y1-y0)
    status=np.count_nonzero(crosses&(ab>pts[:,0,None]),axis=1)%2
    return np.where(status,distances,-distances)


def byte_request(ext,a,started,stop,count):
    return dict(extension=ext,url=a['url'],etag=a['etag'],file_bytes=a['file_bytes'],
                start=started,end_inclusive=stop,payload_bytes=count,
                http_range=f'bytes={started}-{stop}',expected_content_range=f"bytes {started}-{stop}/{a['file_bytes']}")


axis_x,axis_y=width/2+kernel_guard,height/2+kernel_guard
verts=tangent(np.array([-axis_x,axis_x,axis_x,-axis_x]),np.array([-axis_y,-axis_y,axis_y,axis_y]))
# Verify nominal coverage using an explicit dense grid in the proposed strip.
# Bound interpolation to the nearest grid point by half the grid diagonal.
n_x,n_y=201,561
grid=np.meshgrid(np.linspace(-axis_x,axis_x,n_x),np.linspace(-axis_y,axis_y,n_y))
sample=tangent(grid[0].ravel(),grid[1].ravel())
cover_grid_guard=np.hypot(axis_x/(n_x-1),axis_y/(n_y-1))+.005
whole_rows=[]
for band,a in hdr.items():
    assert a['state']=='complete header read only' and a['etag']
    hdu={row['keywords'].get('EXTNAME','PRIMARY'):row for row in a['hdus']}
    hpath=root/'fits-headers'/f'{band}-01-SCI.header'
    hbuf=hpath.read_bytes()
    assert sha256(hbuf).hexdigest()==hdu['SCI']['sha256']
    h=Header.fromstring(hbuf.decode('ascii'))
    assert h['CTYPE1']=='RA---TAN' and h['CTYPE2']=='DEC--TAN'
    w=WCS(h,fix=False).celestial
    assert not w.has_distortion
    nx,ny=h['NAXIS1'],h['NAXIS2']
    scale=float(h['CDELT1']*3600)
    verdict=np.maximum.reduce([edge_margin(sample,p) for p in components(h['S_REGION'])])
    continuous_margin=float(verdict.min()-cover_grid_guard)
    assert continuous_margin>0
    xx,yy=w.world_to_pixel(verts)
    x0,x1=math.floor(xx.min()-.5),math.ceil(xx.max()+.5)
    y0,y1=math.floor(yy.min()-.5),math.ceil(yy.max()+.5)
    assert 0<=x0<x1<nx and 0<=y0<y1<ny
    bb=cap_proof(pixel_edges(w,x0,x1,y0,y1))
    full=cap_proof(pixel_edges(w,0,nx-1,y0,y1))
    assert bb['parent_margin_arcsec']>0 and min(bb['protection_clearance_arcsec'].values())>120
    allow_full_rows=full['parent_margin_arcsec']>0 and min(full['protection_clearance_arcsec'].values())>120
    required=['SCI','ERR','WHT','CON']
    for ext in required:
        plane=hdu[ext]
        q=plane['keywords']
        assert (q['NAXIS1'],q['NAXIS2'],q.get('NAXIS3',1),abs(q['BITPIX']))==(nx,ny,1,32)
        assert plane['data_bytes']==4*nx*ny
        if not allow_full_rows:
            continue
        pos=plane['data_start']+4*nx*y0
        length=4*nx*(y1-y0+1)
        stop=pos+length-1
        assert plane['data_start']<=pos<=stop<plane['data_start']+plane['data_bytes']<a['file_bytes']
        whole_rows.append(dict(band=band,**byte_request(ext,a,pos,stop,length)))
    regions[band]={'array_shape_yx':[ny,nx],'sampling_arcsec':scale,
                   'guarded_strip_minimum_nominal_polygon_clearance_arcsec':continuous_margin,
                   'native_bbox_inclusive_xyxy':[x0,y0,x1,y1],
                   'bbox_proof':bb,'whole_row_slab_proof':full,'allow_whole_rows_geometrically':allow_full_rows,
                   'strict_bbox_rows':y1-y0+1,
                   'strict_bbox_bytes_all_four_extensions':16*(x1-x0+1)*(y1-y0+1),
                   'contiguous_whole_rows_bytes':16*nx*(y1-y0+1) if allow_full_rows else None}

small=sum(x['strict_bbox_bytes_all_four_extensions'] for x in regions.values())
big=sum(x['payload_bytes'] for x in whole_rows)
out={'state':'metadata only; no image arrays opened',
     'region':{'centre_icrs_deg':[centre.ra.deg,centre.dec.deg],'width_height_arcsec':[width,height],
               'long_axis_pa_deg':float(np.degrees(pa)),'psf_guard_arcsec':kernel_guard,
               'guarded_corners_icrs_deg':list(zip(verts.ra.deg.tolist(),verts.dec.deg.tolist())),
               'guarded_corners_proof':cap_proof(verts)},
     'bands':regions,
     'bbox_row_requests':4*sum(x['strict_bbox_rows'] for x in regions.values()),
     'bbox_payload_bytes':small,
     'all_three_whole_row_slabs_geometrically_eligible':len(whole_rows)==12,
     'whole_row_requests':whole_rows,'whole_row_payload_bytes':big,
     'whole_rows_additional_spatial_payload_bytes':big-small if len(whole_rows)==12 else None}
print(json.dumps(out,indent=2))
