#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
obs="${2:-$here/../EXP-0180}"
design="${3:-$here/../EXP-0186}"
cache=${4:?Pass the extracted EXP-0192 package}
plan="${5:-$here/../EXP-0196}"
export PYTHONDONTWRITEBYTECODE=1
sh "$plan/replay.sh" "$worktree" "$obs" "$design" "$cache"
(cd "$here" && shasum -a 256 -c manifest.sha256)
raw="${ORION_EXP0198_RAW:-$here/local-raw}"
if [ ! -f "$raw/00-G140H-SCI.bin" ]; then
    raw="$workspace/.worktrees/s0-splats/datasets/splat_realism_bench/iteration16_takeover/exp0198-orion-ranges"
fi
if [ -f "$raw/00-G140H-SCI.bin" ]; then
    export ORION_EXP0198_RAW="$raw"
    export MPLCONFIGDIR="$here/local-raw/mpl"
    export XDG_CACHE_HOME="$here/local-raw/cache"
    "${PYTHON:-python3}" "$here/measure.py" "$design" "$cache" "$plan"
    "${PYTHON:-python3}" "$here/plot.py"
    (cd "$here" && shasum -a 256 -c manifest.sha256)
fi
