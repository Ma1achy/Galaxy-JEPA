#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the renderer worktree root}
py="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$here/local-raw/cache"
export MPLCONFIGDIR="$here/local-raw/matplotlib"
(cd "$here" && shasum -a 256 -c manifest.sha256)
"$py" "$here/../EXP-0170/gate.py" "$worktree" | cmp - "$here/gate.json"
if [ -f "$here/local-raw/sources.csv" ]; then
    "$py" "$here/analyze.py"
    (cd "$here" && shasum -a 256 -c manifest.sha256)
fi
