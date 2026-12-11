#!/bin/bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
    printf 'Usage: %s PRIOR_REPORT PACKED_SEED_BANK TURBULENCE_NPY\n' "$0" >&2
    exit 2
fi
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OPENBLAS_NUM_THREADS=1 python "$base/replicate.py" "$1" "$2" "$3"
