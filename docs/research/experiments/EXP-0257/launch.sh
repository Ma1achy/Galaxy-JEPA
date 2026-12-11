#!/bin/sh
set -eu
cd "$(dirname "$0")"
for path in stock/web/dist candidate/web/dist; do test -f "$path/index.html"; done
python3 -m http.server 5831 --bind 127.0.0.1 --directory stock/web/dist > stock-server.log 2>&1 &
stock_pid=$!
python3 -m http.server 5832 --bind 127.0.0.1 --directory candidate/web/dist > candidate-server.log 2>&1 &
candidate_pid=$!
trap 'kill "$stock_pid" "$candidate_pid" >/dev/null 2>&1 || true' EXIT INT TERM
for port in 5831 5832; do
  attempts=0
  while ! curl -fsS "http://127.0.0.1:$port/" >/dev/null 2>&1; do
    attempts=$((attempts + 1))
    test "$attempts" -lt 20
    sleep 0.25
  done
done
node runner.mjs http://127.0.0.1:5831/ http://127.0.0.1:5832/ "${1:-capture}"
