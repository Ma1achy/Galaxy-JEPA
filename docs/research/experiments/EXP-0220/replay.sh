#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p0180=${2:?Pass the EXP-0180 directory}
p0186=${3:?Pass the EXP-0186 directory}
p0205=${4:?Pass the EXP-0205 directory}
p0208=${5:?Pass the EXP-0208 directory}
p0214=${6:?Pass the EXP-0214 directory}
p0219=${7:?Pass the EXP-0219 directory}
raw=${8:-}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$p0219/replay.sh" "$worktree" "$p0180" "$p0186" "$p0205" "$p0208" "$p0214" "$raw"
"${PYTHON:-python3}" "$here/plan.py" "$p0186" "$p0205" "$p0208" "$p0214" "$p0219" "$worktree" "$p0180" | cmp - "$here/plan.json"
