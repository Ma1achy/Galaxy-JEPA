#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=${1:?Pass Rosse worktree}
p35=${2:?Pass EXP-0235 package}
raw=${3:-}
cpu=${4:-}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256 && shasum -a 256 -c preflight.sha256)
(cd "$p35" && shasum -a 256 -c manifest.sha256)
if [ -n "$raw" ]; then
  if [ -z "$cpu" ]; then
    cpu="$raw/manufactured-inputs"
  fi
  "${PYTHON:-python3}" "$here/analyse.py" "$work" "$p35" - "$raw" "$cpu" | cmp - "$here/result.json"
fi
