"""Explicit one-response quarantine stage. Do not run before independent review."""
import argparse
from contextlib import closing, contextmanager
import hashlib
import json
import math
import os
import sys
from subprocess import SubprocessError
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

from urllib3.exceptions import HTTPError as RawHTTPError

import requests

from deadline import DeadlineExceeded, FIRST_HEADER_SECONDS, TransportDeadline, WALL_SECONDS, supervise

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

def read_envelope_stamp(path):
    try:
        record = json.loads(path.read_text())
        stamp = record['validated_envelope_monotonic_s']
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return stamp if type(stamp) in (float, int) and math.isfinite(stamp) else None

def record_envelope_stamp(quarantine, stamp):
    staging = quarantine / 'headers-cleared.tmp'
    with staging.open('x') as output:
        json.dump({'validated_envelope_monotonic_s': stamp}, output)
    staging.rename(quarantine / 'headers-cleared.json')

@contextmanager
def open_single_response(url, first):
    # Adapter.send gives us the streamed response directly. Session.send can ask
    # its redirect resolver to pre-read a 3xx body even when redirects are off.
    prepared = requests.Request('GET', url, headers={'Accept-Encoding': 'identity'}).prepare()
    require(prepared.url == url, 'prepared URL changed')
    with closing(requests.adapters.HTTPAdapter(max_retries=0)) as adapter:
        response = adapter.send(prepared, stream=True, timeout=(8, first), verify=True, cert=None, proxies={})
        with response:
            yield response

def fetch(quarantine, scope_review, started, first=FIRST_HEADER_SECONDS, wall=WALL_SECONDS):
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
               'first_complete_headers_budget_s': first, 'hard_wall_budget_s': wall,
               'expected_bytes': expected_bytes, 'bytes_staged': 0, 'disposition': 'awaiting_response',
               'science_samples_interpreted': 0}
    part = quarantine / 'archive.partial'
    try:
        with TransportDeadline(started, first, wall) as deadline:
            with open_single_response(url, first) as response:
                receipt['complete_headers_elapsed_s'] = time.monotonic() - started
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
                validated_at = deadline.validated_envelope_time()
                receipt['validated_envelope_monotonic_s'] = validated_at
                record_envelope_stamp(quarantine, validated_at)
                deadline.begin_body()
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
            deadline.finished()
            os.chmod(part, 0o400)
            part.rename(quarantine / 'archive.pending')
            receipt.update(archive_sha256=digest.hexdigest(), disposition='complete_quarantine_only')
    except (requests.RequestException, RawHTTPError, DeadlineExceeded, ValueError, OSError) as exc:
        if part.exists():
            os.chmod(part, 0o400)
        receipt.update(disposition='stopped_quarantine_only', error_type=type(exc).__name__, reason=str(exc))
        if isinstance(exc, DeadlineExceeded):
            receipt['deadline_phase'] = exc.phase
        raise
    finally:
        receipt['stop_utc'] = now()
        receipt['ended_elapsed_s'] = time.monotonic() - started
        temporary = quarantine / 'staging-receipt.tmp'
        temporary.write_text(json.dumps(receipt, indent=2) + '\n')
        temporary.rename(quarantine / 'staging-receipt.json')

def validate_promotion(receipt, result, stamp, started, first=FIRST_HEADER_SECONDS, wall=WALL_SECONDS):
    validated = result['validated_envelope_monotonic_s']
    observed = result['supervisor_observed_envelope_monotonic_s']
    now_monotonic = time.monotonic()
    require(stamp is not None and observed is not None
            and validated == stamp == receipt.get('validated_envelope_monotonic_s')
            and started <= validated <= observed < started + first
            and 0 <= receipt['complete_headers_elapsed_s'] <= validated - started
            and validated - started <= receipt['ended_elapsed_s'] < wall
            and now_monotonic < started + wall
            and receipt['disposition'] == 'complete_quarantine_only'
            and receipt['bytes_staged'] == expected_bytes
            and result['worker_exit'] == 0 and not result['hard_deadline_reached'],
            'worker receipt and supervisor did not agree on timely envelope and object staging')

def run_once(review):
    quarantine = root / 'quarantine'
    require(not quarantine.exists(), 'an experiment quarantine already exists')
    require(len(review.strip()) >= 8, 'independent scope approval reference required')
    scope_verify()
    started = time.monotonic()
    result = {'approved_review': review, 'accepted_as_local_archive': False}
    try:
        result.update(supervise([
            sys.executable, str(Path(__file__).resolve()), '--approved-worker',
            review, '--started', str(started),
        ], started, WALL_SECONDS, first=FIRST_HEADER_SECONDS,
           read_validated_envelope=lambda: read_envelope_stamp(quarantine / 'headers-cleared.json')))
        if quarantine.exists():
            for name in ('archive.partial', 'archive.pending'):
                if (quarantine / name).exists():
                    os.chmod(quarantine / name, 0o400)
                    result['quarantined_file'] = name
                    result['quarantined_file_bytes'] = (quarantine / name).stat().st_size
        if not result['hard_deadline_reached'] and result['worker_exit'] == 0:
            receipt = json.loads((quarantine / 'staging-receipt.json').read_text())
            validate_promotion(receipt, result,
                               read_envelope_stamp(quarantine / 'headers-cleared.json'), started)
            (quarantine / 'archive.pending').rename(quarantine / 'archive.zip')
            if time.monotonic() >= started + WALL_SECONDS:
                (quarantine / 'archive.zip').rename(quarantine / 'archive.pending')
                raise DeadlineExceeded('late_archive_promotion')
            result['accepted_as_local_archive'] = True
            result['quarantined_file'] = 'archive.zip'
    except (DeadlineExceeded, ValueError, OSError, KeyError, SubprocessError) as exc:
        result.update(supervisor_rejection=type(exc).__name__, reason=str(exc))
        raise
    finally:
        result.update(total_elapsed_s=time.monotonic() - started, recorded_utc=now())
        temporary = root / 'supervisor-receipt.tmp'
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.rename(root / 'supervisor-receipt.json')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--execute-after-scope-review')
    group.add_argument('--approved-worker', help=argparse.SUPPRESS)
    parser.add_argument('--started', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.approved_worker:
        require(args.started is not None and 0 <= time.monotonic() - args.started < FIRST_HEADER_SECONDS,
                'invalid supervisor start')
        fetch(root / 'quarantine', args.approved_worker, args.started)
    else:
        result = run_once(args.execute_after_scope_review)
        print(json.dumps(result, indent=2))
        sys.exit(0 if result['accepted_as_local_archive'] else 1)
