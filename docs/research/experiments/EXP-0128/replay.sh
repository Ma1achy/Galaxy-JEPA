#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
archive_web=${2:?Pass the archived EXP-0067 control web directory}
prior=${3:-$workspace/.worktrees/s0-splats/docs/research/experiments/EXP-0124/report.json}
node "$here/probe.mjs" "$archive_web" \
  "$workspace/.worktrees/s0-splats/docs/research/experiments/EXP-0067/control-source.sha256" "$prior"
