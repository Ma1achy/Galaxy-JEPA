#!/bin/sh
set -eu
artifact_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA checkout root}
splat_worktree=${2:-"$workspace/.worktrees/s0-splats"}
python_bin="$workspace/.venv/bin/python"
export MPLCONFIGDIR="$artifact_dir/mpl-cache"
"$python_bin" "$artifact_dir/verify.py" "$splat_worktree" --screen-only
fits="$artifact_dir/ngc300-dr10-south-z-fine.fits"
if [ ! -f "$fits" ]; then
    partial=$(mktemp "$artifact_dir/download.XXXXXX")
    trap 'rm -f "$partial"' EXIT
    curl -fLsS --connect-timeout 6 --max-time 40 -D "$artifact_dir/z-fine.http" \
        -o "$partial" \
        'https://www.legacysurvey.org/viewer/fits-cutout?ra=13.7228&dec=-37.6844&size=1536&pixscale=0.300&layer=ls-dr10-south&bands=z&invvar=1&maskbits=1'
    mv "$partial" "$fits"
    trap - EXIT
fi
"$python_bin" "$artifact_dir/verify.py" "$splat_worktree"
