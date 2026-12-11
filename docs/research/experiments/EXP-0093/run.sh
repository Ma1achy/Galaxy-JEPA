#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 0 ]]; then
  "$1" witness.ts lookup.ts --bundle --platform=node --format=esm --out-extension:.js=.mjs --outdir=.
fi
exec node witness.mjs
