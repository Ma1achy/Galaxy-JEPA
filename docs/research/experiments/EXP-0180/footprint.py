"""Compare exact published template centres with selected MAST metadata polygons."""
import json
from pathlib import Path
import re
import sys

from astropy.coordinates import SkyCoord
import numpy as np

root = Path(sys.argv[1])
gate = json.loads((root/'gate.json').read_text())
out = root/'selected-products.json'
if '--replay' in sys.argv:
    original = out.read_bytes()
    selected = json.loads(original)
    full = {'request':selected['query'], 'page_count':selected['checked_records'],
            'records':list(selected['metadata_products'].values())}
else:
    full = json.loads((root/'mast.json').read_text())
wanted = {
    'F212N':'jw01288-o001_t011_nircam_clear-f212n',
    'F335M':'jw01288-o001_t011_nircam_clear-f335m',
    'F770W':'jw01288-o015_t012_miri_f770w-sub128',
    'G140H':'jw01288-o003_t014_nirspec_g140h-f100lp',
    'G235H':'jw01288-o003_t014_nirspec_g235h-f170lp',
    'G395H':'jw01288-o003_t014_nirspec_g395h-f290lp',
}
parent = SkyCoord(83.8221,-5.3911,unit='deg')
aperture_radius = {'hii':float(np.hypot(1.26,2.5)/2),'df3':float(np.hypot(1.0,2.654)/2)}


def boundary(vertices, centre):
    x,y = centre.spherical_offsets_to(vertices)
    polygon = np.column_stack((x.arcsec,y.arcsec))
    end = np.roll(polygon,-1,axis=0)
    # Ray casting in a small equatorial-offset chart, with segment-distance border clearance.
    x0,y0 = polygon.T
    x1,y1 = end.T
    crosses = (y0>0) != (y1>0)
    x_intersections = x0[crosses] - y0[crosses]*(x1[crosses]-x0[crosses])/(y1[crosses]-y0[crosses])
    inside = np.count_nonzero(x_intersections>0)%2
    edge = end-polygon
    projection = np.clip(-(polygon*edge).sum(axis=1)/(edge*edge).sum(axis=1),0,1)
    minimum = np.linalg.norm(polygon + projection[:,None]*edge,axis=1).min()
    return float(minimum if inside else -minimum)


products = {}
for band, product in wanted.items():
    r, = (r for r in full['records'] if r['obs_id']==product)
    poly = []
    for segment in re.split(r'POLYGON',r['s_region'])[1:]:
        coords = np.array([float(t) for t in segment.split()]).reshape(-1,2)
        poly.append(SkyCoord(coords[:,0],coords[:,1],unit='deg'))
    parent_radius = 252.
    halfspaces = {label:max(boundary(pol,SkyCoord(*gate['cones'][label]['center_icrs_deg'],unit='deg')) for pol in poly)
                  for label in aperture_radius}
    products[band] = {
        **r,
        'parent_inscribed_circle_vertex_margin_arcsec':parent_radius-max(float(parent.separation(p).arcsec.max()) for p in poly),
        'template_centre_border_arcsec':halfspaces,
        'template_conservative_bounding_circle_border_arcsec':{key:value-aperture_radius[key] for key,value in halfspaces.items()},
    }
result = json.dumps({'query':full['request'],'checked_records':full['page_count'],
                     'metadata_products':products},indent=2)+'\n'
if '--replay' in sys.argv:
    assert result.encode() == original
else:
    out.write_text(result)
