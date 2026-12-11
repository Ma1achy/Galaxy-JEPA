"""Exact circle centre and prior metadata replay for reviewers."""
import json
from pathlib import Path
import numpy as np
from astropy.coordinates import SkyCoord

from verify_bundle import PLAN, PREFLIGHT, setup_source
from stage_once import scope_verify

scope_verify()
root = Path(__file__).resolve().parent
_, native, _, wcs, circle_bbox = setup_source()
yy, xx = np.indices((native['NAXIS2'], native['NAXIS1']))
ra, dec, radius = PLAN['circle_icrs_deg']
circle = SkyCoord(ra, dec, unit='deg', frame='icrs').separation(
    wcs.celestial.pixel_to_world(xx, yy)).deg <= radius
old = json.loads((root / 'metadata-comparison.json').read_text())['products']['soda_blue_HEAD']
left, top, right, bottom = old['native_footprint_xy_half_open']
missed = np.nonzero(circle & ((xx < left) | (xx >= right) | (yy < top) | (yy >= bottom)))
footprint = PREFLIGHT['preapproved_metadata_footprint']
assert all(circle_bbox[i] >= footprint[i] and circle_bbox[i+2] <= footprint[i+2] for i in (0, 1))
assert not old['stable_identity']
assert int(circle.sum()) == 31431 and len(missed[0]) == 18
print(json.dumps({
    'locked_circle_centres': int(circle.sum()),
    'exact_circle_centres_bbox_half_open': circle_bbox,
    'old_nominal_diagnostic_footprint': old['native_footprint_xy_half_open'],
    'old_footprint_missing_locked_centres': len(missed[0]),
    'missed_y': sorted(set(missed[0].tolist())),
    'missed_x_inclusive': [int(missed[1].min()), int(missed[1].max())],
    'required_complete_circle_for_all_actual_members': True,
    'corrected_bundle_footprint_unknown': True,
    'protected_data_read': False,
    'science_body_retrieved': False,
}, indent=2))
