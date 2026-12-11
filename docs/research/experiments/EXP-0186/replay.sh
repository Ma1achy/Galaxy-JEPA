#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
prior="${2:-$here/../EXP-0180}"
export PYTHONDONTWRITEBYTECODE=1
sh "$prior/replay.sh" "$worktree"
"${PYTHON:-python3}" "$here/apertures.py" "$prior" | cmp - "$here/apertures.json"
(cd "$here" && shasum -a 256 -c manifest.sha256)
