#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo=$(CDPATH='' cd -- "${1:?Pass the source worktree}" && pwd)
(cd "$repo" && shasum -a 256 -c "$here/source.sha256")
replay_dir=$(mktemp -d "${TMPDIR:-/tmp}/rosse-exp0273-replay.XXXXXX")
trap 'rm -rf "$replay_dir"' EXIT
cp -R "$repo/web/src" "$replay_dir/src"
cp "$here/capture.ts" "$here/evaluate.py" "$replay_dir/"
printf '\nexport { buildMergerSim as privateFixture };\n' >> "$replay_dir/src/photometric/sim/merger-sim.ts"
"$repo/web/node_modules/.bin/esbuild" "$replay_dir/capture.ts" --bundle --platform=node --outfile="$replay_dir/capture.cjs"
node "$replay_dir/capture.cjs" > "$replay_dir/states.json"
python3 "$replay_dir/evaluate.py" | cmp - "$here/report.json"
