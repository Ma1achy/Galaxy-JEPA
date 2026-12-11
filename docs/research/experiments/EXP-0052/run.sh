#!/bin/bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
port="${1:-5226}"
(cd "$base/control/web" && exec ./node_modules/.bin/vite --host 127.0.0.1 --port "$port" --strictPort) > "$base/vite.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..100}; do
  if curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; then break; fi
  if ! kill -0 "$pid" 2>/dev/null; then cat "$base/vite.log"; exit 1; fi
  sleep .12
done
node "$base/runner.mjs" "http://127.0.0.1:$port"
