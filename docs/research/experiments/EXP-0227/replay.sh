#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
p0224=${1:?Pass EXP-0224 package}
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/manufactured.py" | cmp - "$here/manufactured.json"
"${PYTHON:-python3}" "$here/context.py" "$p0224" | cmp - "$here/context.json"
