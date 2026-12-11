#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass Galaxy-JEPA root}
work=${2:?Pass Rosse worktree}
p41=${3:?Pass EXP-0241 package}
p45=${4:?Pass EXP-0245 package}
p48=${5:?Pass EXP-0248 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"$workspace/.venv/bin/python" "$here/witness.py" "$work" "$p41" "$p45" "$p48" | cmp - "$here/report.json"
"$workspace/.venv/bin/python" "$here/summary.py" | cmp - "$here/summary.json"
node "$here/reflect.mjs" "$work" | cmp - "$here/reflect.json"
