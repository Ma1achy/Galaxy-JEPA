#!/bin/sh
set -eu
cd "$(dirname "$0")"
test -f candidate/web/dist/index.html
python3 -m http.server 5851 --bind 127.0.0.1 --directory candidate/web/dist > server.log 2>&1 &
pid=$!
trap 'kill "$pid" >/dev/null 2>&1 || true' EXIT INT TERM
attempts=0
while ! curl -fsS http://127.0.0.1:5851/ >/dev/null 2>&1; do
  attempts=$((attempts + 1))
  test "$attempts" -lt 20
  sleep 0.25
done
node runner.mjs http://127.0.0.1:5851/ "${1:-capture}"
