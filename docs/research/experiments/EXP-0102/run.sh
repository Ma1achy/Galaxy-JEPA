#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
(cd control/web && exec ./node_modules/.bin/vite --host 127.0.0.1 --port 5302 --strictPort) >control-vite.log 2>&1 &
control=$!
(cd candidate/web && exec ./node_modules/.bin/vite --host 127.0.0.1 --port 5303 --strictPort) >candidate-vite.log 2>&1 &
candidate=$!
trap 'kill "$control" "$candidate" 2>/dev/null || true' EXIT
for port in 5302 5303; do
  for i in {1..100}; do
    if curl --fail --silent "http://127.0.0.1:$port/" >/dev/null; then break; fi
    sleep 0.1
  done
done
node capture.mjs
