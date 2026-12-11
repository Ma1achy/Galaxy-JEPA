#!/bin/sh
set -eu
if [ "$#" -ne 1 ]; then
  printf '%s\n' 'Usage: sh run.sh /path/to/EXP-0294' >&2
  exit 2
fi
EXP0294_ROOT=$(cd "$1" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 EXP0294_ROOT
shasum -a 256 -c preregistration.sha256 >&2
(cd "$EXP0294_ROOT" && shasum -a 256 -c evidence-packet.sha256 packet.sha256) >&2
"$PYTHON_BIN" -m unittest -v
"$PYTHON_BIN" attribution.py "$EXP0294_ROOT"
