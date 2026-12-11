#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
prior=${2:-/tmp/rosse-exp0133/contrast.json}
fits=${3:-/tmp/rosse-exp0060-observation/m51_sings_dev_common.fits}
tracks=${4:-/tmp/rosse-exp0065-m51/continuum_tracks.npz}
co=${5:-"$here/local-raw/m51_paws_mom0.fits.gz"}
py="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$here/mpl-cache"
export PYTHONDONTWRITEBYTECODE=1
"$py" "$here/gate.py" "$workspace/.worktrees/s0-splats" "$prior" "$fits" "$tracks" --native "$here" > gate.json
"$py" "$here/measure.py" gate.json "$co" "$here/moment.header" "$prior" "$fits" "$tracks" --plot co_overlap.png > measure.json
