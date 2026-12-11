#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
work=${1:?Pass Rosse renderer worktree}
p0208=${2:?Pass EXP-0208 package}
p0224=${3:?Pass EXP-0224 package}
p0227=${4:?Pass EXP-0227 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/context.py" "$p0224" "$p0227" | cmp - "$here/context.json"
"${PYTHON:-python3}" "$here/witness.py" "$work" "$p0208" | cmp - "$here/report.json"
