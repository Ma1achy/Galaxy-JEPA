#!/bin/bash
set -euo pipefail
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ports=("${1:-5328}" "${2:-5329}")
pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
for variant in stock candidate; do
  port="${ports[${#pids[@]}]}"
  (cd "$base/$variant/web" && exec ./node_modules/.bin/vite preview --host 127.0.0.1 --port "$port" --strictPort) > "$base/$variant-vite.log" 2>&1 &
  pids+=("$!")
done
for port in "${ports[@]}"; do
  for i in {1..100}; do
    if curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; then break; fi
    sleep .12
  done
done
node "$base/capture.mjs" "${ports[@]}"
