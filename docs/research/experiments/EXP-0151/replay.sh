#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
source=${2:-${ROSSE_GZ2_PROBE_ROOT:?Pass GZ2_PROBE_ROOT or set ROSSE_GZ2_PROBE_ROOT}}
worktree="$workspace/.worktrees/s0-splats"
py="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$here/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
"$py" "$here/preflight.py" "$worktree" "$source" --permit-no-candidate > "$here/preflight.json"
"$py" "$here/exact_gate.py" "$worktree" "$source" "$here" > "$here/exact_gate.json"
"$py" "$here/stars.py" "$worktree" --object-id 1237661871875752068 > "$here/local_points.json"
"$py" "$here/stars.py" "$worktree" --object-id 1237667293192782023 > "$here/backup_points.json"
"$py" "$here/reconstruct.py" "$here"
