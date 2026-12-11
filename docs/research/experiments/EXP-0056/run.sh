#!/bin/bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
launch() {
  local variant="$1" port="$2"
  (cd "$base/$variant/web" && exec ./node_modules/.bin/vite --host 127.0.0.1 --port "$port" --strictPort) > "$base/$variant/vite.log" 2>&1 &
  launch_pid=$!
}
launch control 5254
pid1=$launch_pid
launch candidate 5255
pid2=$launch_pid
trap 'kill "$pid1" "$pid2" 2>/dev/null || true' EXIT
for port in 5254 5255; do
  for i in {1..100}; do
    if curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; then break; fi
    sleep .12
  done
done
node "$base/runner.mjs" control candidate
