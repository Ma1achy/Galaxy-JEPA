#!/bin/sh
set -eu
if [ "$#" -ne 4 ]; then
  printf '%s\n' 'Usage: sh regenerate-point.sh /path/to/exact-EXP-0296-source /path/to/EXP-0296/capture /path/to/EXP-0298/capture /existing/scratch/output' >&2
  exit 2
fi
SRC=$(cd "$1" && pwd)
LOW=$(cd "$2" && pwd)
FINE=$(cd "$3" && pwd)
OUT=$(cd "$4" && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
(cd "$SRC" && shasum -a 256 -c native-shaders.sha256 candidate-sources.sha256) >&2
"$SRC/web/node_modules/.bin/esbuild" point-source.ts --bundle --platform=node \
  --alias:pinned-procedural="$SRC/web/src/photometric/procedural.ts" \
  --alias:pinned-starfield="$SRC/web/src/photometric/subsystems/camera-starfield.ts" \
  --alias:pinned-camera="$SRC/web/src/rosse-core/camera.ts" \
  --alias:pinned-spectra="$SRC/web/src/photometric/spectra.ts" --outfile="$OUT/point-source.cjs"
node "$OUT/point-source.cjs" "$SRC/fixture.json" "$LOW/result.json" "$FINE/result.json" "$OUT" > "$OUT/manifest.json"
"$PYTHON_BIN" point-census.py "$OUT"
