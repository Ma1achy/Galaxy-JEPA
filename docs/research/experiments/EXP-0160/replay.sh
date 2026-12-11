#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
prior=${2:-/tmp/rosse-exp0133/contrast.json}
fits=${3:-/tmp/rosse-exp0060-observation/m51_sings_dev_common.fits}
tracks=${4:-/tmp/rosse-exp0065-m51/continuum_tracks.npz}
py="$workspace/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
"$py" "$here/gate.py" "$workspace/.worktrees/s0-splats" "$here" "$prior" "$tracks" > "$here/gate.json"
"$py" "$here/measure.py" "$here" "$fits" "$tracks" "$prior"
