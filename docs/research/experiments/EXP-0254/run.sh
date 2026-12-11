#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
ports=(5431 5432)
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
for variant in control candidate; do
  port="${ports[${#pids[@]}]}"
  (cd "$variant/web" && exec ./node_modules/.bin/vite --host 127.0.0.1 --port "$port" --strictPort) > "$variant-vite.log" 2>&1 &
  pids+=("$!")
done
for port in "${ports[@]}"; do
  ok=false
  for i in {1..100}; do
    if curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; then ok=true; break; fi
    sleep .12
  done
  "$ok"
done
node run.mjs "${ports[@]}"
