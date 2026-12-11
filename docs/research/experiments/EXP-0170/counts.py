"""Fetch only aggregate support counts for positive DEV Gaia XP cone."""
import csv
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re
import sys

import requests

root = Path(sys.argv[1])
gate = json.loads((root / 'gate.json').read_text())
assert gate['parent_uid'] == 's5_mw_twomass_mw_plane_l030_bp00'
assert gate['center_icrs_deg'] == [281.521642, -2.609142] and gate['cone_radius_arcsec'] == 100.
assert gate['native_border_clearance_arcsec'] >= 19
assert all(row['min_protected_clearance_arcsec'] > 120 for row in gate['frozen'].values())
url = 'https://dc.g-vo.org/tap/sync'
region = "1 = CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',281.521642,-2.609142,0.0277777777777777))"
quality = 'quality_flags < 8 AND err_mod_parallax > 0 AND mod_parallax > 5 * err_mod_parallax AND err_ext > 0 AND err_ext < 0.5'
conditions = {
    'all': [],
    'basic_reliable': [quality],
    'strict_reliable': [quality, 'quality_flags = 0'],
    'basic_nominal_lt_1kpc': [quality, 'mod_parallax > 1.0'],
    'basic_nominal_1_to_3kpc': [quality, 'mod_parallax > 0.3333333333333333', 'mod_parallax <= 1.0'],
    'basic_nominal_gt_3kpc': [quality, 'mod_parallax <= 0.3333333333333333'],
    'basic_nominal_4p8_to_6p1kpc': [quality, 'mod_parallax BETWEEN 0.1639344262295082 AND 0.2083333333333333']
}


def count(item):
    label, extra = item
    query = 'SELECT COUNT(*) AS n FROM xpparams2.main WHERE ' + ' AND '.join([region]+extra)
    args = {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','MAXREC':'1','QUERY':query}
    with requests.get(url,params=args,headers={'Accept-Encoding':'identity'},stream=True,allow_redirects=False,timeout=25) as response:
        response.raise_for_status()
        assert response.status_code == 200
        assert 'csv' in response.headers.get('Content-Type','').lower()
        body = response.raw.read(128).decode('ascii')
    assert re.fullmatch(r'[Nn]\r?\n\d+\r?\n?', body), body
    return label, {'query':query,'n':int(next(csv.DictReader(io.StringIO(body)))[body.splitlines()[0]])}


with ThreadPoolExecutor(max_workers=4) as pool:
    results = dict(pool.map(count, conditions.items()))
assert sum(results[x]['n'] for x in ('basic_nominal_lt_1kpc','basic_nominal_1_to_3kpc','basic_nominal_gt_3kpc')) == results['basic_reliable']['n']
(root/'xp-counts.json').write_text(json.dumps({'tap':url,'results':results},indent=2)+'\n')
