#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p0180=${2:?Pass the EXP-0180 directory}
p0186=${3:?Pass the EXP-0186 directory}
p0205=${4:?Pass the EXP-0205 directory}
p0208=${5:?Pass the EXP-0208 directory}
p0214=${6:?Pass the EXP-0214 directory}
raw=${7:-}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$p0214/replay.sh" "$worktree" "$p0180" "$p0186" "$p0205" "$p0208"
"${PYTHON:-python3}" "$here/acquire.py" "$p0186" "$p0205" "$p0208" "$p0214" | cmp - "$here/dry-run.json"
if [ -n "$raw" ]; then
  "${PYTHON:-python3}" "$p0214/audit_payloads.py" "$p0186" "$p0205" "$p0208" "$raw" \
    "$p0214/transfer-low-collateral.json" "$here/receipts.json" | cmp - "$here/support-report.json"
fi
