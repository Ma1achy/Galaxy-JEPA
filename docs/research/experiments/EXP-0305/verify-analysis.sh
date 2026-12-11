#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ "$#" -ne 2 ]; then
  echo "Usage: verify-analysis.sh CANONICAL_REPO CAPTURE" >&2
  exit 2
fi
repository="$1"
capture_dir="$2"
verifier_sha=$(shasum -a 256 "$repository/tools/realism_loop/verify_native_capture.py" | awk '{print $1}')
test "$verifier_sha" = "$(cat canonical-verifier.sha256)"
PYTHONPATH="$repository" python3 analyse.py "$capture_dir"
