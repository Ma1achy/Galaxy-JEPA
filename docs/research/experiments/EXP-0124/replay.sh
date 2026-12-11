#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
archive_web=${2:?Pass the archived EXP-0067 control web directory}
exp0122=${3:?Pass the verified EXP-0122 replay directory}
exp0119=${4:?Pass the verified EXP-0119 replay directory}
worktree=${5:-"$workspace/.worktrees/s0-splats"}
export MPLCONFIGDIR="$here/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
node "$here/trace.mjs" "$archive_web" \
  "$worktree/docs/research/experiments/EXP-0067/control-source.sha256" > "$here/trace.json"
"$workspace/.venv/bin/python" "$here/measure.py" "$worktree" "$exp0122" "$exp0119"
