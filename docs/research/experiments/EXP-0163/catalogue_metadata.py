"""Validate single-target DR4 product names with HEAD requests only."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import requests

root = Path(sys.argv[1])
gate = json.loads((root / 'alternate1672_partition.json').read_text())
assert gate['candidate'] == 'NGC 1672'
assert gate['positive_DEV_identity'] and not gate['protected_identity_or_core_geometry']
prefix = 'https://archive.stsci.edu/hlsps/phangs-cat/dr4/'
urls = [prefix + f'hlsp_phangs-cat_hst_{instrument}_ngc1672_multi_v1_obs-{classification}-cluster-class12.fits'
        for instrument in ('acs-uvis', 'uvis') for classification in ('human', 'machine')]
urls += [url.replace('/dr4/', f'/dr4/{subdir}/') for url in list(urls) for subdir in ('ngc1672', 'ngc1672mosaic')]


def head(url):
    with requests.head(url, timeout=12, allow_redirects=False) as response:
        return {'url': url, 'status': response.status_code,
                'content_type': response.headers.get('Content-Type'),
                'content_length': response.headers.get('Content-Length'),
                'accept_ranges': response.headers.get('Accept-Ranges')}


with ThreadPoolExecutor(max_workers=4) as pool:
    products = list(pool.map(head, urls))
(root / 'alternate_catalogue_head.json').write_text(json.dumps(products, indent=2) + '\n')
