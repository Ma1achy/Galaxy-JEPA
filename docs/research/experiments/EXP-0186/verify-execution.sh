#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
prior="${2:-$here/../EXP-0180}"
export PYTHONDONTWRITEBYTECODE=1
sh "$here/replay.sh" "$worktree" "$prior"
(cd "$here" && shasum -a 256 -c execution.sha256)
"${PYTHON:-python3}" "$here/measure.py"
(cd "$here" && shasum -a 256 -c execution.sha256)
