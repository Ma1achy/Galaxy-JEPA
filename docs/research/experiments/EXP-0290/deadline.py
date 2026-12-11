"""Monotonic transport deadlines, including a watchdog external to the HTTP worker."""
import signal
import subprocess
import time

FIRST_HEADER_SECONDS = 75
WALL_SECONDS = 120

class DeadlineExceeded(RuntimeError):
    def __init__(self, phase):
        self.phase = phase
        super().__init__(f'monotonic deadline reached in {phase}')

class TransportDeadline:
    def __init__(self, started, first, wall):
        self.first = started + first
        self.last = started + wall
        self.post_headers = False

    def __enter__(self):
        if signal.getitimer(signal.ITIMER_REAL)[0]:
            raise RuntimeError('worker already has an active alarm')
        self.previous = signal.signal(signal.SIGALRM, self.on_elapsed)
        try:
            self.arm()
        except BaseException:
            signal.signal(signal.SIGALRM, self.previous)
            raise
        return self

    def __exit__(self, *_):
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, self.previous)

    def on_elapsed(self, *_):
        raise DeadlineExceeded('total_after_headers' if self.post_headers else 'first_complete_headers')

    def arm(self):
        until = self.last if self.post_headers else min(self.first, self.last)
        remaining = until - time.monotonic()
        if remaining <= 0:
            self.on_elapsed()
        signal.setitimer(signal.ITIMER_REAL, remaining)

    def validated_envelope_time(self):
        stamp = time.monotonic()
        if stamp >= min(self.first, self.last):
            self.on_elapsed()
        return stamp

    def begin_body(self):
        self.validated_envelope_time()
        self.post_headers = True
        self.arm()

    def finished(self):
        if time.monotonic() >= self.last:
            self.on_elapsed()

def supervise(command, started, wall, first=None, read_validated_envelope=None):
    """Require an independently observed timely envelope before leaving the first phase."""
    # Popen.__exit__ performs an unbounded wait. Own the process explicitly.
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL)
    expired = None
    envelope_at = None
    envelope_observed_at = None
    try:
        while True:
            # Observe the clock after reading the atomic record, even if the read stalled.
            if first is not None and envelope_at is None:
                candidate = read_validated_envelope()
                observed = time.monotonic()
                if (candidate is not None and started <= candidate <= observed
                        and observed < started + first and observed < started + wall):
                    envelope_at = candidate
                    envelope_observed_at = observed
            now = time.monotonic()
            if now >= started + wall:
                expired = 'total_wall'
                break
            if first is not None and envelope_at is None and now >= started + first:
                expired = 'first_complete_headers'
                break
            if child.poll() is not None:
                break
            wake_at = min(started + wall, started + first) if first is not None and envelope_at is None else started + wall
            try:
                child.wait(timeout=max(0, min(.02, wake_at - now)))
            except subprocess.TimeoutExpired:
                pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
    if expired is None and time.monotonic() >= started + wall:
        expired = 'total_wall'
    return {
        'hard_deadline_reached': expired is not None,
        'hard_deadline_phase': expired,
        'worker_exit': child.returncode,
        'validated_envelope_monotonic_s': envelope_at,
        'supervisor_observed_envelope_monotonic_s': envelope_observed_at,
    }
