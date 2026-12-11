#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 0 ]]; then
    "$1" capture.ts --bundle --platform=node --format=esm --outfile=capture.mjs
fi
capture_file="$(mktemp /tmp/rosse-exp0078-capture.XXXXXX)"
trap 'rm -f "$capture_file"' EXIT
node capture.mjs > "$capture_file"
cmp "$capture_file" capture.json
PYTHONDONTWRITEBYTECODE=1 python3 analyse.py --capture "$capture_file" --exp0072 exp0072.json
