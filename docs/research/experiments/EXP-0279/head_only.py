"""Metadata-only probes of repeated BAND support. This script never consumes a body."""
import json
from hashlib import sha256
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
PLAN = json.loads((ROOT / 'plan.json').read_text())
URL = PLAN['archive_soda_sync_url']
ID = PLAN['archive_publisher_did']
CIRCLE = ' '.join(map(str, PLAN['circle_icrs_deg']))
assert URL == 'https://dataportal.eso.org/dataPortal/soda/sync'
assert ID == 'ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967'
EXACT_RANGE = 'bytes=0-2879'
HEADERS = ['content-type', 'content-disposition', 'content-length',
           'content-range', 'accept-ranges', 'etag', 'last-modified',
           'content-encoding', 'transfer-encoding', 'location']

def run():
    results = {}
    with requests.Session() as session:
        for order in [('blue', 'line', 'red'), ('red', 'line', 'blue')]:
            query = [('ID', ID), ('CIRCLE', CIRCLE)] + [
                ('BAND', ' '.join(map(str, PLAN['windows'][color]['BAND_observed_air_m'])))
                for color in order
            ]
            receipt = {'method': 'HEAD', 'ordered_query': query, 'range': EXACT_RANGE,
                       'bytes_read': 0}
            try:
                with session.head(
                    URL, params=query, headers={'Range': EXACT_RANGE, 'Accept-Encoding': 'identity'},
                    stream=True, allow_redirects=False, timeout=(8, 17)
                ) as response:
                    receipt.update(url=response.url, status=response.status_code, headers={
                        key: response.headers[key] for key in HEADERS if key in response.headers
                    })
            except requests.RequestException as error:
                receipt['error_class'] = type(error).__name__
            results['-'.join(order)] = receipt
    return {'design_sha256': sha256((ROOT / 'DESIGN.md').read_bytes()).hexdigest(),
            'science_bytes_read': 0, 'requests': results}

if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
