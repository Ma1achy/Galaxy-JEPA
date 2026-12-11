#!/bin/sh
set -eu
if [ "$#" -ne 5 ]; then
  printf '%s\n' 'Usage: sh run.sh LOW_CAPTURE FINE_CAPTURE LAYOUT_448 EXP0269_CAPTURE EXP0269_ORACLE' >&2
  exit 2
fi
PACKET=$(cd "$(dirname "$0")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
export PYTHONDONTWRITEBYTECODE=1
(cd "$PACKET" && shasum -a 256 -c preregister.sha256 && "$PYTHON_BIN" -m unittest -v) >&2
"$PYTHON_BIN" "$PACKET/preflight.py" "$@"
