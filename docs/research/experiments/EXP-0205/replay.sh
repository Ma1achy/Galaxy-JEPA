#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
p=${2:?Pass the EXP-0180 package}
d=${3:?Pass the EXP-0186 package}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$d/replay.sh" "$worktree" "$p"
"${PYTHON:-python3}" "$here/plan.py" "$worktree" "$p" "$d" | cmp - "$here/plan.json"
