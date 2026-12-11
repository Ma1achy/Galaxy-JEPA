#!/bin/sh
set -eu
artifact_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
splat_worktree=${2:-"$workspace/.worktrees/s0-splats"}
python_bin="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$artifact_dir/mpl-cache"
"$python_bin" "$artifact_dir/verify.py" "$splat_worktree" --screen-only > "$artifact_dir/split.json"
fits="$artifact_dir/m61-dr10-south-r.fits"
if [ ! -f "$fits" ]; then
    partial=$(mktemp "$artifact_dir/download.XXXXXX")
    trap 'rm -f "$partial"' EXIT
    curl -fLsS --connect-timeout 6 --max-time 35 -D "$artifact_dir/r.http" \
        -o "$partial" \
        'https://www.legacysurvey.org/viewer/fits-cutout?ra=185.4788&dec=4.4736&size=768&pixscale=0.300&layer=ls-dr10-south&bands=r&invvar=1&maskbits=1'
    mv "$partial" "$fits"
    trap - EXIT
fi
"$python_bin" "$artifact_dir/verify.py" "$splat_worktree" > "$artifact_dir/verify.stdout"
"$python_bin" "$artifact_dir/measure.py" "$splat_worktree"
