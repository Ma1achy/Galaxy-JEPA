#!/bin/sh
set -eu
if [ "$#" -ne 6 ]; then
  printf '%s\n' 'Usage: sh run.sh PINNED_SHADER_DIR EXP0308_PREFLIGHT LOW_CAPTURE FINE_CAPTURE WGSL_REFLECT_MODULE SCRATCH_OUTPUT' >&2
  exit 2
fi
PACKET=$(cd "$(dirname "$0")" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
NAGA_BIN=${NAGA_BIN:-naga}
OUT=$6
mkdir -p "$OUT"
export EXP0312_SOURCE="$1" PYTHONDONTWRITEBYTECODE=1
(cd "$PACKET" && shasum -a 256 -c preregister.sha256)
"$PYTHON_BIN" "$PACKET/generate.py" "$EXP0312_SOURCE" "$OUT/detached.resolved.wgsl"
"$NAGA_BIN" --version > "$OUT/validation.log"
"$NAGA_BIN" "$OUT/detached.resolved.wgsl" >> "$OUT/validation.log" 2>&1
node "$PACKET/reflect.mjs" "$OUT/detached.resolved.wgsl" "$5" > "$OUT/reflection.json"
(cd "$PACKET" && "$PYTHON_BIN" -m unittest -v) > "$OUT/tests.log" 2>&1
"$PYTHON_BIN" "$PACKET/abi.py" "$2" "$3" 448 "$OUT/plans"
"$PYTHON_BIN" "$PACKET/abi.py" "$2" "$4" 1344 "$OUT/plans"
