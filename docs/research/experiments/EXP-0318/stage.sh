#!/bin/sh
set -eu
if [ "$#" -ne 2 ]; then
  printf '%s\n' 'Usage: sh stage.sh /path/to/galaxy-worktree /new/scratch/baseline' >&2
  exit 2
fi
repo=$(cd "$1" && pwd)
commit=37d8abbf4a1469e869b31002a9cc1ce6476d3344
PYTHON_BIN=${PYTHON_BIN:-python3}
[ "$(git -C "$repo" rev-parse "$commit^{commit}")" = "$commit" ]
mkdir "$2"
dst=$(cd "$2" && pwd)
mkdir "$dst/checkout"
git -C "$repo" archive --format=tar --output="$dst/accepted-source.tar" "$commit" --   web configs/realism_checkpoints_s1_s6.json tools/realism_loop/perf_benchmark.mjs   tools/realism_loop/validate_perf_monitor_devtools.mjs tools/realism_loop/checkpoints.py
tar -xf "$dst/accepted-source.tar" -C "$dst/checkout"
printf '%s\n' "$commit" > "$dst/commit.txt"
cmp "$repo/web/package-lock.json" "$dst/checkout/web/package-lock.json"
cp -R "$repo/web/node_modules" "$dst/checkout/web/node_modules"
node --version > "$dst/node-version.txt"
npm --version > "$dst/npm-version.txt"
"$PYTHON_BIN" "$dst/checkout/tools/realism_loop/checkpoints.py" --verify-only > "$dst/camera-verification.json"
node --check "$dst/checkout/tools/realism_loop/perf_benchmark.mjs"
(
  cd "$dst/checkout/web"
  npm ls --all --json > "$dst/dependencies.json"
  npm run validate:wgsl > "$dst/wgsl.log"
  npm run build > "$dst/build.log"
)
shasum -a 256 "$dst/accepted-source.tar" "$dst/checkout/configs/realism_checkpoints_s1_s6.json" \
  "$dst/checkout/web/package-lock.json" "$dst/checkout/tools/realism_loop/perf_benchmark.mjs" \
  "$dst/checkout/web/src/photometric/renderer.ts" "$dst/checkout/web/src/main.ts" > "$dst/source.sha256"
