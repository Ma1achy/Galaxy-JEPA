#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
exp0180="${2:-$here/../EXP-0180}"
exp0186="${3:-$here/../EXP-0186}"
export PYTHONDONTWRITEBYTECODE=1
sh "$exp0186/verify-execution.sh" "$worktree" "$exp0180"
(cd "$here" && shasum -a 256 -c manifest.sha256)
"${PYTHON:-python3}" "$here/summarize.py" | cmp - "$here/summary.json"
