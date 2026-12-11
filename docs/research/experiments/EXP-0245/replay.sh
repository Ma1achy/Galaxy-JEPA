#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ws=${1:?Pass Galaxy-JEPA root}
work=${2:?Pass Rosse worktree}
p41=${3:?Pass EXP-0241 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"$ws/.venv/bin/python" "$here/stress.py" "$work" "$p41" | cmp - "$here/report.json"
