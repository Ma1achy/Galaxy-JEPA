#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ws=${1:?Pass Galaxy-JEPA root}
work=${2:?Pass Rosse worktree}
p35=${3:?Pass EXP-0235 package}
p37=${4:?Pass EXP-0237 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"$ws/.venv/bin/python" "$here/model.py" "$work" "$p35" "$p37" | cmp - "$here/report.json"
