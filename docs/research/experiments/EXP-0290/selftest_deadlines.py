"""Bounded offline tests of the actual transport via loopback trickle streams."""
from contextlib import contextmanager
import json
import fcntl
import socket
import subprocess
from threading import Thread
from pathlib import Path
import shutil
import sys
import tempfile
import time
from unittest.mock import patch

import stage_once as stage
from deadline import DeadlineExceeded, supervise

open_response = stage.open_single_response

@contextmanager
def trickle(bytes_packets, interval):
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        port = server.getsockname()[1]
        def send():
            try:
                with server.accept()[0] as peer:
                    peer.recv(8192)
                    for packet in bytes_packets:
                        peer.sendall(packet)
                        time.sleep(interval)
            except OSError:
                pass
        thread = Thread(target=send, daemon=True)
        thread.start()
        yield f'http://127.0.0.1:{port}/synthetic'

def run_real_trickle(case, packets, gap, first, wall, expected_phase, hold_validation=0):
    frozen = stage.root
    with tempfile.TemporaryDirectory() as scratch, trickle(packets, gap) as local:
        stage.root = Path(scratch).resolve()
        for name in ('head-receipt.json', 'preflight.json'):
            shutil.copy2(frozen / name, stage.root)
        @contextmanager
        def get(pinned_url, budget):
            with open_response(local, budget) as result:
                result.url = pinned_url
                if not hold_validation:
                    yield result
                    return
                class DelayedEnvelope:
                    def __getattr__(self, key):
                        if key == 'headers':
                            time.sleep(hold_validation)
                        return getattr(result, key)
                yield DelayedEnvelope()
        started = time.monotonic()
        try:
            with patch.object(stage, 'open_single_response', get):
                try:
                    stage.fetch(stage.root / 'quarantine', 'manufactured offline fixture', started, first, wall)
                except DeadlineExceeded as failure:
                    assert failure.phase == expected_phase, failure
                else:
                    raise AssertionError('trickle escaped absolute deadline')
            receipt = json.loads((stage.root / 'quarantine' / 'staging-receipt.json').read_text())
            cutoff = first if expected_phase == 'first_complete_headers' else wall
            assert cutoff - .03 <= receipt['ended_elapsed_s'] < cutoff + .20, receipt
            assert receipt['deadline_phase'] == expected_phase and receipt['disposition'] == 'stopped_quarantine_only'
            assert not (stage.root / 'quarantine' / 'archive.pending').exists()
            assert not (stage.root / 'quarantine' / 'archive.zip').exists()
            if expected_phase == 'first_complete_headers':
                assert 'validated_envelope_monotonic_s' not in receipt and receipt['bytes_staged'] == 0
                assert not (stage.root / 'quarantine' / 'headers-cleared.json').exists()
            else:
                assert receipt['status'] == 200 and receipt['complete_headers_elapsed_s'] < first
                stamp = stage.read_envelope_stamp(stage.root / 'quarantine' / 'headers-cleared.json')
                assert stamp == receipt['validated_envelope_monotonic_s'] and started <= stamp < started + first
            print(case + ': PASS')
        finally:
            stage.root = frozen

header = (
    b'HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: 34934495\r\n'
    b'Content-Disposition: attachment; filename="ADP.2017-06-13T09:14:28.967.zip"\r\n'
    b'Connection: close\r\n\r\n'
)
run_real_trickle('partial_status_never_becomes_headers', [b'H'] * 100, .025, .18, .6, 'first_complete_headers')
run_real_trickle('complete_headers_followed_by_infinite_trickle',
                 [header] + [b'A' * 32] * 100, .025, .18, .45, 'total_after_headers')

started = time.monotonic()
result = supervise([
    sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGALRM, signal.SIG_IGN); time.sleep(60)'
], started, .25)
elapsed = time.monotonic() - started
assert result['hard_deadline_reached'] and result['worker_exit'] < 0 and .22 <= elapsed < .65
print('independent_watchdog_kills_unresponsive_worker: PASS')

started = time.monotonic()
result = supervise([
    sys.executable, '-c', 'import time; time.sleep(60)'
], started, .60, first=.18, read_validated_envelope=lambda: None)
elapsed = time.monotonic() - started
assert result['hard_deadline_phase'] == 'first_complete_headers' and result['worker_exit'] < 0
assert .16 <= elapsed < .50
print('external_first_header_watchdog_kills_unresponsive_worker: PASS')

run_real_trickle('status_on_time_but_envelope_validation_late',
                 [header] + [b'A' * 32] * 100, .025, .18, .6,
                 'first_complete_headers', hold_validation=.35)

# Observer holds on a real shared lock while a child deliberately publishes just after
# the first cutoff. Even a backdated authored timestamp cannot rescue late publication.
with tempfile.TemporaryDirectory() as scratch:
    base = Path(scratch)
    marker = base / 'headers-cleared.json'
    lock = base / 'barrier'
    lock.touch()
    ready = base / 'ready'
    started = time.monotonic()
    first = .35
    wall = 1.4
    def blocked_read():
        limit = started + .2
        while not ready.exists() and time.monotonic() < limit:
            time.sleep(.005)
        assert ready.exists(), 'worker did not establish locked fixture'
        with lock.open('rb') as shared:
            fcntl.flock(shared, fcntl.LOCK_SH)
            return stage.read_envelope_stamp(marker)
    late = '''
import fcntl, json, pathlib, sys, time
base = pathlib.Path(sys.argv[1])
started = float(sys.argv[2])
first = float(sys.argv[3])
with (base / "barrier").open("rb") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (base / "ready").touch()
    time.sleep(max(0, started + first + .04 - time.monotonic()))
    tmp = base / "partial-marker"
    tmp.write_text(json.dumps({"validated_envelope_monotonic_s": started + .04}))
    tmp.rename(base / "headers-cleared.json")
time.sleep(60)
'''
    result = supervise([sys.executable, '-c', late, str(base), str(started), str(first)],
                       started, wall, first=first, read_validated_envelope=blocked_read)
    assert result['hard_deadline_phase'] == 'first_complete_headers' and result['worker_exit'] < 0
    assert result['validated_envelope_monotonic_s'] is None and stage.read_envelope_stamp(marker) < started + first
    print('locked_late_marker_with_backdated_stamp: rejected')

started = time.monotonic()
good_stamp = started
result = {
    'validated_envelope_monotonic_s': good_stamp,
    'supervisor_observed_envelope_monotonic_s': good_stamp,
    'worker_exit': 0,
    'hard_deadline_reached': False,
}
receipt = {
    'validated_envelope_monotonic_s': good_stamp,
    'complete_headers_elapsed_s': 0.,
    'ended_elapsed_s': 0.,
    'disposition': 'complete_quarantine_only',
    'bytes_staged': stage.expected_bytes,
}
stage.validate_promotion(receipt, result, good_stamp, started)
try:
    stage.validate_promotion(receipt, result, good_stamp + .001, started)
except ValueError:
    print('promotion_rechecks_envelope_marker_and_worker_receipt: PASS')
else:
    raise AssertionError('inconsistent envelope stamp was accepted')

redirect = (
    b'HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:9/forbidden\r\n'
    b'Content-Type: application/zip\r\nContent-Length: 34934495\r\nConnection: close\r\n\r\n'
)
frozen = stage.root
with tempfile.TemporaryDirectory() as scratch, trickle([redirect] + [b'opaque'] * 100, .05) as local:
    stage.root = Path(scratch).resolve()
    for name in ('head-receipt.json', 'preflight.json'):
        shutil.copy2(frozen / name, stage.root)
    @contextmanager
    def redirected(pinned_url, budget):
        with open_response(local, budget) as response:
            response.url = pinned_url
            original_read = response.raw.read
            def forbidden_read(*args, **kwargs):
                raise AssertionError('redirect body read')
            response.raw.read = forbidden_read
            try:
                yield response
            finally:
                response.raw.read = original_read
    started = time.monotonic()
    try:
        with patch.object(stage, 'open_single_response', redirected):
            stage.fetch(stage.root / 'quarantine', 'manufactured redirect fixture', started, .4, .8)
    except ValueError:
        receipt = json.loads((stage.root / 'quarantine' / 'staging-receipt.json').read_text())
        assert receipt['status'] == 302 and receipt['headers']['location'] and receipt['bytes_staged'] == 0
        assert receipt['ended_elapsed_s'] < .20 and not (stage.root / 'quarantine' / 'archive.partial').exists()
        print('redirect_with_large_trickle_body_is_rejected_without_reads: PASS')
    else:
        raise AssertionError('redirect was not rejected')
    finally:
        stage.root = frozen

# Simulate an OS worker that fails to reap after kill. The public supervisor
# should preserve failure and return without any second or implicit wait.

class Unreapable:
    command = ['mock-worker']
    returncode = None

    def __init__(self):
        self.calls = []

    def __enter__(self):
        raise AssertionError('Popen must have explicit ownership')

    def __exit__(self, *_):
        raise AssertionError('implicit unbounded wait attempted')

    def poll(self):
        return None

    def kill(self):
        self.calls.append(('kill', None))

    def wait(self, timeout=None):
        self.calls.append(('wait', timeout))
        assert timeout == 2
        raise subprocess.TimeoutExpired(self.command, timeout)

original_root = stage.root
with tempfile.TemporaryDirectory() as scratch:
    stage.root = Path(scratch).resolve()
    for name in ('head-receipt.json', 'preflight.json'):
        shutil.copy2(original_root / name, stage.root)
    worker = Unreapable()
    try:
        with patch.object(subprocess, 'Popen', return_value=worker), patch.object(stage, 'WALL_SECONDS', 0):
            stage.run_once('manufactured reap timeout fixture')
    except subprocess.TimeoutExpired:
        assert worker.calls == [('kill', None), ('wait', 2)]
        report = json.loads((stage.root / 'supervisor-receipt.json').read_text())
        assert report['supervisor_rejection'] == 'TimeoutExpired'
        assert report['accepted_as_local_archive'] is False
        assert not (stage.root / 'quarantine' / 'archive.zip').exists()
        print('unreapable_worker_has_one_bounded_cleanup_wait_and_failure_receipt: PASS')
    else:
        raise AssertionError('cleanup failure was accepted')
    finally:
        stage.root = original_root
