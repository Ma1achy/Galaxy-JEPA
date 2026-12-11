#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON_BIN=${PYTHON_BIN:-/Users/malachy/Documents/Galaxy-JEPA/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c preregistration.sha256
"$PYTHON_BIN" -m unittest -v > test.log 2>&1
"$PYTHON_BIN" audit.py \
  /tmp/rosse-exp0269.eZ006p/capture \
  /tmp/rosse-exp0260.GIifRV/capture \
  /tmp/rosse-exp0284.aCgssw \
  /tmp/rosse-exp0275.VXCiCz/distributions.json > results.json
