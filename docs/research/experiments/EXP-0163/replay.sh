#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
workspace=${1:?Pass the Galaxy-JEPA workspace root}
py="$workspace/.venv/bin/python"
worktree="$workspace/.worktrees/s0-splats"
export PYTHONDONTWRITEBYTECODE=1
tmp=$(mktemp -d)
trap 'rm -f "$tmp"/partition.json "$tmp"/alternate_partition.json "$tmp"/alternate1672_partition.json; rmdir "$tmp"' EXIT
"$py" "$here/partition.py" "$worktree" --target 'NGC 1566' > "$tmp/partition.json"
"$py" "$here/partition.py" "$worktree" --target 'NGC 3627' > "$tmp/alternate_partition.json"
"$py" "$here/partition.py" "$worktree" --target 'NGC 1672' > "$tmp/alternate1672_partition.json"
for name in partition.json alternate_partition.json alternate1672_partition.json; do
    cmp "$here/$name" "$tmp/$name"
done
cd "$here"
shasum -a 256 -c manifest.sha256
