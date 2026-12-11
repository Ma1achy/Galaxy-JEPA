#!/bin/sh
set -eu
if [ "$#" -ne 3 ]; then
  printf '%s\n' 'Usage: sh run.sh /path/to/EXP-0296/capture /path/to/EXP-0298/capture /path/to/EXP-0303/results.json' >&2
  exit 2
fi
LOW=$(cd "$1" && pwd)
FINE=$(cd "$2" && pwd)
REPLAY_DIR=$(cd "$(dirname "$3")" && pwd)
REPLAY=${REPLAY_DIR}/$(basename "$3")
PYTHON_BIN=${PYTHON_BIN:-python3}
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c preregistration.sha256 point-preregistration.sha256 >&2
"$PYTHON_BIN" -m unittest -v
"$PYTHON_BIN" cohort.py "$LOW" "$FINE" "$REPLAY"
