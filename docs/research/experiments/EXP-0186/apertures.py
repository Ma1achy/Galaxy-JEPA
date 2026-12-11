"""Check every aperture represented by the published Orion-only CDS tables."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from astropy.coordinates import SkyCoord
import numpy as np

parent = Path(sys.argv[1])
g = json.loads((parent/'gate.json').read_text())
p = json.loads((parent/'selected-products.json').read_text())['metadata_products']
assert g['parent_uid']=='s5_nebula_2mass_orion_m42_p0'
assert all(s['alias_matches']['HOLDOUT']==0 for s in g['partitions'].values())
templates = {
    'HII':('05h35m20.1545s','-05d24m59.646s',1.26,2.5,43.738),
    'APDR':('05h35m20.2307s','-05d25m02.555s',1.70,2.5,43.738),
    'DF1':('05h35m20.5105s','-05d25m11.931s',1.00,1.6,50.000),
    'DF2':('05h35m20.6135s','-05d25m14.691s',1.00,1.6,38.000),
    'DF3':('05h35m20.7095s','-05d25m20.351s',1.00,2.654,38.000),
}
gratings = ('G140H','G235H','G395H')
survey_center = SkyCoord(83.8221,-5.3911,unit='deg')
guard_center = SkyCoord(*g['cones']['bar_reference']['center_icrs_deg'],unit='deg')
results = {}
for label,(ra,dec,w,h,pa) in templates.items():
    c = SkyCoord(ra,dec,frame='icrs')
    radius = np.hypot(w,h)/2.
    raster_margins = {}
    for grating in gratings:
        region = p[grating]['s_region'].split()
        assert region[0]=='POLYGON' and len(region)==9
        sky = np.asarray([float(x) for x in region[1:]]).reshape(4,2)
        a,b = np.min(sky,axis=0),np.max(sky,axis=0)
        assert len(np.unique(sky[:,0]))==len(np.unique(sky[:,1]))==2
        assert a[0]<c.ra.deg<b[0] and a[1]<c.dec.deg<b[1]
        # DEC rectangle edges are constant declination; RA edges are meridians.
        longitude_arc = np.radians(np.array([c.ra.deg-a[0],b[0]-c.ra.deg]))
        east_west = np.degrees(np.arcsin(np.cos(c.dec.radian)*np.sin(longitude_arc)))
        centre_to_edge = float(min(east_west.min(), c.dec.deg-a[1],b[1]-c.dec.deg)*3600)
        raster_margins[grating] = centre_to_edge-radius
    inside_guard = g['cones']['bar_reference']['cap_arcsec']-guard_center.separation(c).arcsec-radius
    assert inside_guard>0
    inside_parent = g['parent_fov_deg']*1800-survey_center.separation(c).arcsec-radius
    assert inside_parent>0
    assert min(raster_margins.values())>.17
    results[label] = {'centre_icrs_deg':[c.ra.deg,c.dec.deg],'rectangle_arcsec':[w,h],
                      'position_angle_deg':pa,'bounding_circle_radius_arcsec':float(radius),
                      'parent_margin_arcsec':float(inside_parent),'broad_guard_margin_arcsec':float(inside_guard),
                      'science_product_nominal_rectangle_margins_arcsec':raster_margins}
print(json.dumps({'parent_gate_sha256':sha256((parent/'gate.json').read_bytes()).hexdigest(),
                  'metadata_status':'all five published template bounding circles eligible; no new pixels or spectral rows accessed',
                  'fields':results},indent=2))
