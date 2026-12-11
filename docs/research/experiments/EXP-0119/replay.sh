#!/bin/sh
set -eu
artifact_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
worktree=${2:-"$workspace/.worktrees/s0-splats"}
python_bin="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$artifact_dir/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
"$python_bin" "$artifact_dir/gate.py" "$worktree"
if [ ! -f "$artifact_dir/m61-nebulae-65arcsec.csv" ]; then
    "$python_bin" "$artifact_dir/acquire_catalogue.py"
fi
"$python_bin" "$artifact_dir/measure.py" "$worktree"
