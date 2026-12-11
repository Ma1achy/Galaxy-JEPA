#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p0180=${2:?Pass the EXP-0180 directory}
p0186=${3:?Pass the EXP-0186 directory}
p0205=${4:?Pass the EXP-0205 directory}
p0208=${5:?Pass the EXP-0208 directory}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$p0208/replay.sh" "$worktree" "$p0180" "$p0186" "$p0205"
"${PYTHON:-python3}" "$here/support.py" "$p0186" "$p0205" "$p0208" | cmp - "$here/support.json"
"${PYTHON:-python3}" "$here/manufactured.py" "$p0186" "$p0205" "$p0208" | cmp - "$here/manufactured.json"
"${PYTHON:-python3}" "$here/transfer.py" "$p0186" "$p0205" "$p0208" "$worktree" "$p0180" | cmp - "$here/transfer.json"
"${PYTHON:-python3}" "$here/transfer.py" "$p0186" "$p0205" "$p0208" "$worktree" "$p0180" 768 | cmp - "$here/transfer-low-collateral.json"
"${PYTHON:-python3}" "$here/audit_payloads.py" "$p0186" "$p0205" "$p0208" | cmp - "$here/reader-tests.json"
"${PYTHON:-python3}" "$here/test_fixture.py" "$p0186" "$p0205" "$p0208" "$here/transfer-low-collateral.json" | cmp - "$here/fixture.json"
