"""Send the single approved metadata request. No body access."""
import json
from hashlib import sha256
from pathlib import Path

import requests

root = Path(__file__).resolve().parent
scope = json.loads((root / 'preflight.json').read_text())
assert scope['endpoint'] == 'https://dataportal.eso.org/dataPortal/soda/sync'
assert scope['ordered_query'][0] == ['ID', 'ivo://eso.org/ID?ADP.2017-06-13T09:14:28.967']
assert scope['total_channels'] == 108 and not scope['science_acquisition_admitted']
fields = ('content-type', 'content-disposition', 'content-length', 'content-range',
          'accept-ranges', 'etag', 'last-modified', 'content-encoding', 'transfer-encoding', 'location')
result = {
    'method': 'HEAD', 'ordered_query': scope['ordered_query'], 'range': 'bytes=0-2879',
    'design_sha256': sha256((root / 'DESIGN.md').read_bytes()).hexdigest(),
    'bytes_read': 0, 'science_acquisition_admitted': False,
}
try:
    with requests.head(scope['endpoint'], params=scope['ordered_query'],
                       headers={'Range': result['range'], 'Accept-Encoding': 'identity'},
                       stream=True, allow_redirects=False, timeout=(8, 25)) as response:
        result.update(url=response.url, status=response.status_code, headers={
            name: response.headers[name] for name in fields if name in response.headers
        })
except requests.RequestException as error:
    result['error_class'] = type(error).__name__
print(json.dumps(result, indent=2))
