"""Exercise the actual watchdog against local child processes without sockets."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

from deadline import supervise

worker = """
from pathlib import Path
import sys
import time
path, mode = sys.argv[1:]
if mode != 'missing':
    marker = Path(path)
    stamp = marker.with_suffix('.tmp')
    stamp.write_text(str(time.monotonic()))
    stamp.rename(marker)
if mode != 'quick':
    time.sleep(5)
"""


def run(mode, expected):
    with TemporaryDirectory(prefix="rosse-exp0297-watchdog-") as directory:
        path = Path(directory) / "validated"
        def read_stamp():
            try:
                return float(path.read_text())
            except FileNotFoundError:
                return None
        started = time.monotonic()
        result = supervise([sys.executable, "-c", worker, str(path), mode], started, .8, first=.45,
                           read_validated_envelope=read_stamp)
        assert result["hard_deadline_phase"] == expected, result
        if expected is None:
            assert result["worker_exit"] == 0 and result["supervisor_observed_envelope_monotonic_s"] is not None
        else:
            assert result["worker_exit"] != 0 and time.monotonic() - started < 2
        print(f"{mode}: {result['hard_deadline_phase'] or 'accepted timely envelope and exit'}")


if __name__ == "__main__":
    run("missing", "first_complete_headers")
    run("slow", "total_wall")
    run("quick", None)
