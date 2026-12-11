"""Explicit one-response quarantine stage. Do not run before independent review."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from urllib3.exceptions import HTTPError as RawHTTPError

import requests

root = Path(__file__).resolve().parent
scope = json.loads((root / 'preflight.json').read_text())
head = json.loads((root / 'head-receipt.json').read_text())
expected_bytes = 34934495
endpoint = 'https://dataportal.eso.org/dataPortal/soda/sync'

def require(condition, message):
    if not condition:
        raise ValueError(message)

def scope_verify():
    require(scope['endpoint'] == endpoint, 'unexpected ESO endpoint')
    archived_sha = {
        'head-receipt.json': '2756e721f5ffb3f130822e303b924c4e5aaeaf2f20f22357583ab57363ecbf78',
        'preflight.json': 'a286df0b1dae306a73b3f590ef2361b0bfc32fc63cee57d4830bf29acc2a3f3d',
    }
    require(all(hashlib.sha256((root / file).read_bytes()).hexdigest() == expected
                for file, expected in archived_sha.items()), 'archived experiment digest changed')
    require(scope['absolute_40_MiB_cap'] == 41943040 and expected_bytes < scope['absolute_40_MiB_cap'],
            'unexpected envelope cap')
    require(scope['ordered_query'] == head['ordered_query'] and head['method'] == 'HEAD'
            and head['bytes_read'] == 0 and head['status'] == 206
            and head['headers']['content-range'] == f'bytes 0-2879/{expected_bytes}'
            and head['headers']['content-disposition'] == scope['expected_zip_disposition'],
            'prior HEAD metadata mismatch')
    require(scope['total_channels'] == 108 and not scope['science_acquisition_admitted'],
            'unexpected science scope')

def now():
    return datetime.now(timezone.utc).isoformat()

def fetch(quarantine, scope_review):
    scope_verify()
    require(len(scope_review.strip()) >= 8, 'independent scope approval reference required')
    require(quarantine.parent == root.resolve(), 'quarantine must sit under the scratch experiment')
    quarantine.mkdir(mode=0o700)
    url = requests.Request('GET', endpoint, params=scope['ordered_query']).prepare().url
    require(url == head['url'], 'outbound query differs from archived exact HEAD')
    response_fields = ('content-type', 'content-disposition', 'content-length', 'content-range',
                       'content-encoding', 'transfer-encoding', 'location', 'etag', 'last-modified')
    digest = hashlib.sha256()
    receipt = {'request_utc': now(), 'review_reference': scope_review, 'method': 'GET', 'query_url': url,
               'expected_bytes': expected_bytes, 'bytes_staged': 0, 'disposition': 'awaiting_response',
               'science_samples_interpreted': 0}
    part = quarantine / 'archive.partial'
    try:
        with requests.Session() as session:
            session.trust_env = False
            with session.get(url, headers={'Accept-Encoding': 'identity'}, allow_redirects=False,
                             stream=True, timeout=(8, 30)) as response:
                receipt.update(response_url=response.url, status=response.status_code, headers={
                    field: response.headers[field] for field in response_fields if field in response.headers
                })
                parsed = urlsplit(response.url)
                fields = receipt['headers']
                require(response.status_code == 200 and response.url == url and
                        parsed._replace(query='').geturl() == endpoint and
                        [list(pair) for pair in parse_qsl(parsed.query)] == scope['ordered_query'],
                        'full response status or URL mismatch')
                require(fields.get('content-type') in ('application/zip', 'application/octet-stream')
                        and fields.get('content-disposition') == scope['expected_zip_disposition']
                        and fields.get('content-length') == str(expected_bytes)
                        and fields.get('content-encoding', 'identity') == 'identity'
                        and not any(name in fields for name in ('transfer-encoding', 'content-range', 'location')),
                        'response metadata failed exact full-object envelope')
                with part.open('xb') as output:
                    for remaining in iter(lambda: expected_bytes - receipt['bytes_staged'], 0):
                        piece = response.raw.read(min(remaining, 1024 * 1024), decode_content=False)
                        require(piece and len(piece) <= remaining, 'short or oversized response')
                        output.write(piece)
                        digest.update(piece)
                        receipt['bytes_staged'] += len(piece)
                    require(not response.raw.read(1, decode_content=False), 'unexpected bytes after exact response')
                    output.flush()
                    os.fsync(output.fileno())
        os.chmod(part, 0o400)
        part.rename(quarantine / 'archive.zip')
        receipt.update(archive_sha256=digest.hexdigest(), disposition='complete_quarantine_only')
    except (requests.RequestException, RawHTTPError, ValueError, OSError) as exc:
        if part.exists():
            os.chmod(part, 0o400)
        receipt.update(disposition='stopped_quarantine_only', error_type=type(exc).__name__, reason=str(exc))
        raise
    finally:
        receipt['stop_utc'] = now()
        (quarantine / 'staging-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-after-scope-review', required=True)
    args = parser.parse_args()
    fetch(root / 'quarantine', args.execute_after_scope_review)
