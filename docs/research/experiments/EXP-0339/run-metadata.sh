#!/bin/sh
set -eu
cd "$(dirname "$0")"
slot=$1
case "$slot" in hst|cfht|hst-companion);; *) exit 9;; esac
base='https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync'
curl -q -sS --proto '=https' --max-time 12 --max-filesize 40000 \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode 'FORMAT=votable' --data-urlencode 'MAXREC=16' \
  --data-urlencode "QUERY@$slot.adql" "$base" \
  -D "$slot.meta.headers.local.txt" -o "$slot.meta.initial.local.xml"
job=$(python3 - "$slot.meta.headers.local.txt" <<'PY'
from pathlib import Path
import re,sys
lines=Path(sys.argv[1]).read_text().splitlines()
assert any(line.startswith("HTTP/") and " 303 " in line for line in lines)
ls=[x.split(":",1)[1].strip() for x in lines if x.lower().startswith("location:")]
assert len(ls) == 1 and re.fullmatch(r"https://ws\.cadc-ccda\.hia-iha\.nrc-cnrc\.gc\.ca/argus/sync/[a-z0-9]+/run",ls[0])
print(ls[0])
PY
)
curl -q -sS --proto '=https' --max-time 12 --max-filesize 40000 \
  -H 'Accept: application/x-votable+xml' "$job" -o "$slot.meta.local.xml" \
  -w "CADC $slot metadata HTTP %{http_code}, %{size_download} bytes\n"
