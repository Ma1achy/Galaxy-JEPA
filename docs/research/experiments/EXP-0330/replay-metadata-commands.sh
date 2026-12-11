#!/bin/sh
# Catalogue metadata only. Product URIs written in result rows are never fetched.
set -eu
packet=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=$(mktemp -d /tmp/rosse-ngc1365-metadata.XXXXXX)
eso=https://archive.eso.org/tap_cat/sync
cadc=https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync
curl -q --fail --silent --show-error --proto '=https' --max-time 10 --max-filesize 80000 \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode 'FORMAT=votable' --data-urlencode 'MAXREC=60' \
  --data-urlencode "QUERY@$packet/eso-schema-exact.adql" "$eso" -o "$out/eso-schema.xml"
for query in cadc-observations cadc-artifacts; do
  curl -q --fail --silent --show-error --proto '=https' --max-time 12 --max-filesize 140000 \
    --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
    --data-urlencode 'FORMAT=votable' --data-urlencode 'MAXREC=32' \
    --data-urlencode "QUERY@$packet/$query.adql" "$cadc" \
    -D "$out/$query.headers" -o "$out/$query.initial"
  job=$(python3 - "$out/$query.headers" <<'PY'
from pathlib import Path
import re
import sys
lines = Path(sys.argv[1]).read_text().splitlines()
locations = [line.split(':', 1)[1].strip() for line in lines if line.lower().startswith('location:')]
assert len(locations) == 1 and any(line.startswith('HTTP/') and ' 303 ' in line for line in lines)
assert re.fullmatch(r'https://ws\.cadc-ccda\.hia-iha\.nrc-cnrc\.gc\.ca/argus/sync/[a-z0-9]+/run', locations[0])
print(locations[0])
PY
)
  curl -q --fail --silent --show-error --proto '=https' --max-time 12 --max-filesize 140000 \
    -H 'Accept: application/x-votable+xml' "$job" -o "$out/$query.xml"
done
printf '%s\n' "$out"
