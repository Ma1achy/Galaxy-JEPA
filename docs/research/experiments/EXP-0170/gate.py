"""Verify a 100 arcsec query in the admitted l030 parent and native GLIMPSE footprint."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from astropy.coordinates import SkyCoord
import numpy as np

tree = Path(sys.argv[1])
root = tree / 'datasets/splat_realism_bench'
prior = json.loads((tree / 'docs/research/experiments/EXP-0024/glimpse-l030-provenance.json').read_text())
previous = prior['split_checks']
main = json.loads((root/'manifest.json').read_text())
parent, = [row for row in main['entries'] if row['uid'] == prior['parent_uid']]
assert parent['split'] == 'DEV' and parent['survey'] == 'twomass_mw_plane'
center = SkyCoord(parent['ra'], parent['dec'], unit='deg')
radius = 100.
clearance = {}
for filename, metadata in previous.items():
    raw = (root/filename).read_bytes()
    assert sha256(raw).hexdigest() == metadata['sha256']
    manifest = json.loads(raw)
    rows = manifest.get('entries', []) + manifest.get('roman_first_images', []) + manifest.get('extended_cutouts', [])
    holdout = [row for row in rows if row.get('split') != 'DEV']
    assert not any(row.get('uid') == parent['uid'] or row.get('object_id') == parent['object_id'] for row in holdout)
    sky = [row for row in holdout
           if all(row.get(key) is not None for key in ('ra', 'dec', 'fov_deg'))]
    coords = SkyCoord([row['ra'] for row in sky], [row['dec'] for row in sky], unit='deg')
    prior_margin = center.separation(coords).arcsec - np.array([row['fov_deg'] for row in sky])*3600/np.sqrt(2)
    clearance[filename] = {'sha256': metadata['sha256'],
                           'protected_coordinates_screened': len(sky), 'non_dev_without_coordinate_fov':len(holdout)-len(sky),
                           'min_protected_clearance_arcsec': float(prior_margin.min() - radius)}
    assert clearance[filename]['min_protected_clearance_arcsec'] > 120
corners = np.array(prior['products']['I1']['icrs_corners_deg'])
assert np.array_equal(corners, prior['products']['I4']['icrs_corners_deg'])
corner_coord = SkyCoord(corners[:,0], corners[:,1], unit='deg')
cornerv = corner_coord.cartesian.xyz.value.T
center_v = center.cartesian.xyz.value
normals = np.cross(cornerv, np.roll(cornerv, -1, axis=0))
normal_projections = normals @ center_v
assert np.all(normal_projections > 0.) or np.all(normal_projections < 0.)
inscribed_arcsec = np.min(np.arcsin(np.abs(normal_projections)/np.linalg.norm(normals, axis=1)))*180/np.pi*3600
assert radius < inscribed_arcsec and radius < parent['fov_deg']*1800
ukidss_ras = [281.502142, 281.541142]
ukidss_decs = [-2.628642, -2.589642]
ukidss_corners = SkyCoord([ra for ra in ukidss_ras for _ in ukidss_decs], ukidss_decs*2, unit='deg')
ukidss_cap = float(center.separation(ukidss_corners).arcsec.max())
assert ukidss_cap < radius
print(json.dumps({'state':'aggregate metadata and bounded query eligibility only',
                  'parent_uid':parent['uid'], 'center_icrs_deg':[parent['ra'],parent['dec']],
                  'center_galactic_deg':[center.galactic.l.deg,center.galactic.b.deg],
                  'cone_radius_arcsec':radius,
                  'ukidss_rectangle_icrs_deg':{'ra':ukidss_ras,'dec':ukidss_decs},
                  'ukidss_enclosing_cap_arcsec':ukidss_cap,
                  'native_border_clearance_arcsec':float(inscribed_arcsec-radius),
                  'parent_conservative_border_clearance_arcsec':parent['fov_deg']*1800-radius,
                  'frozen':clearance}, indent=2))
