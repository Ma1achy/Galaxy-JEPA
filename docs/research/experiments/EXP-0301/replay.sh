#!/bin/sh
set -eu
# Start with the exact copied EXP-0296 web source and compatible node_modules.
cd "$(dirname "$0")"
shasum -a 256 -c preregister.sha256 >/dev/null
shasum -a 256 -c analysis-definition.sha256 >/dev/null
if shasum -a 256 -c observed-producer.sha256 >/dev/null 2>&1; then
    : # Observer already applied.
else
    shasum -a 256 -c producer.sha256 >/dev/null
    patch -p1 < observer.patch
    shasum -a 256 -c observed-producer.sha256 >/dev/null
fi
web/node_modules/.bin/esbuild capture.ts --bundle --platform=node --format=cjs --outfile=capture.cjs
node capture.cjs > states-packed.jsonl
python3 analyse.py states-packed.jsonl measurements.json
shasum -a 256 -c output.sha256
