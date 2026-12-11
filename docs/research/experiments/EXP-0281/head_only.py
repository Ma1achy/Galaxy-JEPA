"""Read only HTTP metadata from the preregistered official endpoint."""
import json
from hashlib import sha256
from pathlib import Path

import requests

root = Path(__file__).resolve().parent
frozen = json.loads((root / 'predictions.json').read_text())
plan = json.loads((root / 'plan.json').read_text())
url = 'https://dataportal.eso.org/dataPortal/soda/sync'
assert plan['archive_soda_sync_url'] == url
assert frozen['exact_publisher_id'] == 'ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967'
assert list(frozen['probes']) == [
    'blue-lower-wide', 'blue-upper-wide', 'red-lower-wide', 'red-upper-wide'
]
keys = ['content-type', 'content-disposition', 'content-length', 'content-range',
        'accept-ranges', 'etag', 'last-modified', 'content-encoding',
        'transfer-encoding', 'location']
results = {}
with requests.Session() as session:
    for label, probe in frozen['probes'].items():
        query = [
            ('ID', frozen['exact_publisher_id']), ('CIRCLE', frozen['exact_CIRCLE']),
            ('BAND', probe['BAND_m'])
        ]
        receipt = {'method': 'HEAD', 'ordered_query': query, 'range': 'bytes=0-2879',
                   'bytes_read': 0}
        try:
            with session.head(url, params=query, headers={
                'Range': receipt['range'], 'Accept-Encoding': 'identity'
            }, stream=True, allow_redirects=False, timeout=(8, 17)) as response:
                receipt.update(url=response.url, status=response.status_code, headers={
                    field: response.headers[field] for field in keys if field in response.headers
                })
        except requests.RequestException as error:
            receipt['error_class'] = type(error).__name__
        results[label] = receipt
print(json.dumps({
    'design_sha256': sha256((root / 'DESIGN.md').read_bytes()).hexdigest(),
    'metadata_probes': results,
    'science_bytes_read': 0,
}, indent=2))
