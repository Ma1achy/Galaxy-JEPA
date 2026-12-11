#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
worktree=${1:?Pass the Rosse renderer worktree root}
prior=${6:?Pass the EXP-0198 package}
export PYTHONDONTWRITEBYTECODE=1
(cd "$here" && shasum -a 256 -c manifest.sha256)
sh "$prior/replay.sh" "$worktree" "$2" "$3" "$4" "$5"
if [ -f "$prior/local-raw/aperture-spectra.json" ]; then
    export MPLCONFIGDIR="$prior/local-raw/mpl"
    export XDG_CACHE_HOME="$prior/local-raw/cache"
    "${PYTHON:-python3}" "$here/fit.py" "$prior"
    "${PYTHON:-python3}" "$here/plot.py"
    (cd "$here" && shasum -a 256 -c manifest.sha256)
fi
