#!/bin/sh
set -eu
cd "$(dirname "$0")"
repository="$1"
shasum -a 256 -c packet.sha256 >/dev/null
shasum -a 256 -c postrun.sha256 >/dev/null
shasum -a 256 -c replay-source.sha256 >/dev/null
actual_verifier=$(shasum -a 256 "$repository/tools/realism_loop/verify_native_capture.py" | awk '{print $1}')
test "$actual_verifier" = "$(cat canonical-verifier.sha256)"
artifact=$(mktemp -d)
trap 'rm -rf "$artifact"' EXIT INT TERM
web/node_modules/.bin/esbuild lod-replay.ts --bundle --platform=node --format=cjs --outfile="$artifact/lod-replay.cjs"
node "$artifact/lod-replay.cjs" | cmp - lod-replay.json
PYTHONPATH="$repository" python3 partial-audit.py | cmp - partial-audit.json
