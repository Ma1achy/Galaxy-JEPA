#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
archive_web=${2:?Pass the archived EXP-0067 control web directory}
observation=${3:?Pass a replay directory containing verified EXP-0119 inputs}
worktree=${4:-"$workspace/.worktrees/s0-splats"}
export MPLCONFIGDIR="$here/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
node "$here/export.mjs" "$archive_web" \
    "$worktree/docs/research/experiments/EXP-0067/control-source.sha256" \
    "$worktree/datasets/splat_realism_bench/iteration16_takeover/synthetic_m51_profiles/manifest.json" \
    > "$here/centres.json"
"$workspace/.venv/bin/python" "$here/measure.py" "$worktree" "$observation"
