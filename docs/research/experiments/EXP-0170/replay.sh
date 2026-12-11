#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
export PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-python3}" "$here/gate.py" "$worktree" | cmp - "$here/gate.json"
(cd "$here" && shasum -a 256 -c manifest.sha256)
