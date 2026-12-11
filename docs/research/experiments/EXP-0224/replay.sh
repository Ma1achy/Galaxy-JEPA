#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p0186=${2:?Pass the EXP-0186 directory}
p0205=${3:?Pass the EXP-0205 directory}
p0208=${4:?Pass the EXP-0208 directory}
p0214=${5:?Pass the EXP-0214 directory}
p0220=${6:?Pass the EXP-0220 directory}
raw=${7:-}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
(cd "$p0220" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/acquire.py" "$p0186" "$p0205" "$p0208" "$p0214" "$p0220" | cmp - "$here/dry-run.json"
"${PYTHON:-python3}" "$here/decision.py" | cmp - "$here/decision.json"
if [ -n "$raw" ]; then
  "${PYTHON:-python3}" "$here/measure.py" "$p0186" "$p0205" "$p0208" "$p0214" "$p0220" "$raw" \
    "$here/receipts.json" | cmp - "$here/report.json"
fi
