#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
gas=${2:-/tmp/rosse-exp0136/gate.json}
prior=${3:-/tmp/rosse-exp0133/contrast.json}
fits=${4:-/tmp/rosse-exp0060-observation/m51_sings_dev_common.fits}
tracks=${5:-/tmp/rosse-exp0065-m51/continuum_tracks.npz}
py="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$here/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
"$py" "$here/gate.py" "$workspace/.worktrees/s0-splats" "$here" "$gas" "$prior" "$fits" "$tracks" > "$here/gate.json"
"$py" "$here/extract.py" "$here" "$prior" "$workspace/.worktrees/s0-splats"
"$py" "$here/compact.py" "$here"
