#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
fits=${2:?Pass the approved EXP-0060 FITS}
tracks=${3:?Pass the verified EXP-0065 tracks}
py="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$here/mpl-cache"
"$py" "$here/screen.py" "$fits" "$tracks" \
  "$workspace/.worktrees/s0-splats/docs/research/experiments/EXP-0060/sings_analysis_provenance.json" > contrast.json
"$py" "$here/plot.py" contrast.json contrast.png
