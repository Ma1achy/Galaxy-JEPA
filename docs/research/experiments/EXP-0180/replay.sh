#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the renderer worktree root}
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
(cd "$here" && shasum -a 256 -c manifest.sha256)
"$py" "$here/gate.py" "$worktree" | cmp - "$here/gate.json"
"$py" "$here/footprint.py" "$here" --replay
