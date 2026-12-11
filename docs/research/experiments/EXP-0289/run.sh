#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON_BIN=${PYTHON_BIN:-python3}
EVIDENCE_ROOT=${1:-../../../../datasets/splat_realism_bench/iteration16_takeover}
export PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c preregistration.sha256 >&2
"$PYTHON_BIN" -m unittest -v >&2
"$PYTHON_BIN" audit.py \
  "$EVIDENCE_ROOT/exp0269-live-no-write-collector/capture" \
  "$EVIDENCE_ROOT/exp0260-packed-survivor-observer/capture" \
  "$EVIDENCE_ROOT/EXP-0284" \
  "$EVIDENCE_ROOT/exp0275-verified-inputs/distributions.json"
