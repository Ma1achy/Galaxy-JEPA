#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p0180=${2:?Pass the EXP-0180 directory}
p0186=${3:?Pass the EXP-0186 directory}
p0205=${4:?Pass the EXP-0205 directory}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$p0205/replay.sh" "$worktree" "$p0180" "$p0186"
"${PYTHON:-python3}" "$here/plan.py" "$worktree" "$p0180" "$p0186" "$p0205" | cmp - "$here/plan.json"
"${PYTHON:-python3}" "$here/manufactured.py" | cmp - "$here/manufactured.json"
