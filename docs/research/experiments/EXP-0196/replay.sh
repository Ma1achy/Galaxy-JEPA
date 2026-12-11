#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
obs="${2:-$here/../EXP-0180}"
design="${3:-$here/../EXP-0186}"
cache=${4:?Pass the extracted EXP-0192 package}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$design/replay.sh" "$worktree" "$obs"
(cd "$cache" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/plan.py" "$worktree" "$obs" "$design" "$cache" | cmp - "$here/plan.json"
