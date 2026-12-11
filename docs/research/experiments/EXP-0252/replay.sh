#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "${1:?Pass the source worktree}" && pwd)
(cd "$repo" && shasum -a 256 -c "$here/source.sha256")
replay_dir=$(mktemp -d "${TMPDIR:-/tmp}/rosse-exp0252-replay.XXXXXX")
trap 'rm -rf "$replay_dir"' EXIT
cp "$here/stage.py" "$here/measure.ts" "$here/independent.ts" "$replay_dir/"
for arm in stock candidate gate-only; do
    mkdir "$replay_dir/$arm"
    cp -R "$repo/web/src" "$replay_dir/$arm/src"
done
python3 "$replay_dir/stage.py"
"$repo/web/node_modules/.bin/esbuild" "$replay_dir/measure.ts" --bundle --platform=node --outfile="$replay_dir/measure.cjs"
node "$replay_dir/measure.cjs" | cmp - "$here/report.json"
"$repo/web/node_modules/.bin/esbuild" "$replay_dir/independent.ts" --bundle --platform=node --outfile="$replay_dir/independent.cjs"
node "$replay_dir/independent.cjs" | cmp - "$here/independent.jsonl"
