#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 0 ]]; then
    "$1" witness.ts --bundle --platform=node --format=esm --outfile=witness.bundle.mjs
fi
exec node witness.bundle.mjs
