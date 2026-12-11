#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=${1:?Pass Rosse worktree}
history=${2:?Pass EXP-0223 replay directory}
prior=${3:?Pass EXP-0231 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/transfer.py" "$work" "$history" "$prior" | cmp - "$here/report.json"
