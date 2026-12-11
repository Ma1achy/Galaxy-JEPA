"""Read only exact, screened NGC 1672 FITS headers using byte-aligned ranges."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import re
import sys

from astropy.coordinates import SkyCoord
from astropy.io.fits import Header
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
import requests


def probe(item):
    band, url = item
    raw = b''
    result = {'url': url}
    with requests.Session() as session:
        for start in range(0, 96 * 2880, 2880):
            stop = start + 2879
            with session.get(url, headers={'Range': f'bytes={start}-{stop}', 'Accept-Encoding': 'identity'},
                             stream=True, allow_redirects=False, timeout=15) as response:
                content_range = response.headers.get('Content-Range', '')
                result['last_http_status'] = response.status_code
                if response.status_code != 206 or not re.fullmatch(rf'bytes {start}-{stop}/\d+', content_range):
                    return band, dict(result, result='exact FITS header unavailable; body unopened',
                                      content_range=content_range)
                block = response.raw.read(2880)
                if len(block) != 2880:
                    return band, dict(result, result='incomplete header block')
            raw += block
            if any(block[j:j+8] == b'END     ' for j in range(0, 2880, 80)):
                break
        else:
            return band, dict(result, result='header too long')
    header = Header.fromstring(raw.decode('ascii'))
    assert header['NAXIS'] == 2
    assert abs(header['CRVAL1'] - centre.ra.deg) < .2 and abs(header['CRVAL2'] - centre.dec.deg) < .2
    wcs = WCS(header).celestial
    n0, n1 = header['NAXIS1'], header['NAXIS2']
    corners = wcs.pixel_to_world(
        [-.5, n0-.5, n0-.5, -.5], [-.5, -.5, n1-.5, n1-.5],
    )
    sky = [[float(coord.ra.deg), float(coord.dec.deg)] for coord in corners]
    cap = float(centre.separation(corners).arcsec.max())
    assert within_cap - cap >= 120
    (root / f'ngc1672-{band}.header').write_bytes(raw)
    return band, dict(result, result='exact header only', sha256=sha256(raw).hexdigest(), header_bytes=len(raw),
                      pixels=[n0,n1], pixel_scale_arcsec=list(proj_plane_pixel_scales(wcs)*3600),
                      sky_corners_icrs_deg=sky, enclosing_cap_arcsec=cap, remaining_clearance_arcsec=within_cap-cap)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    gate = json.loads((root / 'alternate1672_partition.json').read_text())
    assert gate['candidate'] == 'NGC 1672'
    assert gate['positive_DEV_identity'] and not gate['protected_identity_or_core_geometry']
    centre = SkyCoord(*gate['centre_icrs_deg'], unit='deg')
    within_cap = min(s['minimum_protected_footprint_clearance_at_centre_arcsec'] for s in gate['split_results'].values())
    data = json.loads((root / 'alternate_archive.json').read_text())
    url = next(x['link'] for x in data['links']['hst_overview'] if x['label'] == 'HLA Interactive Display')
    paths = parse_qs(urlparse(url).query)['image'][0].split(',')
    images = {}
    for path in paths:
        match = re.fullmatch(r'/hlsps/phangs-hst/ngc1672mosaic/hlsp_phangs-hst_hst_(?:acs-wfc|wfc3-uvis)_ngc1672mosaic_(f\d{3}w)_v1_exp-drc-sci\.fits', path)
        assert match, path
        images[match[1]] = 'https://archive.stsci.edu' + path
    assert len(images) == 5
    with ThreadPoolExecutor(max_workers=5) as pool:
        result = dict(pool.map(probe, images.items()))
    (root / 'alternate_hst_headers.json').write_text(json.dumps(result, indent=2) + '\n')
