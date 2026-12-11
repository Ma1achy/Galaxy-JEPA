#!/bin/sh
# Read-only catalogue metadata. Run at most once; never follow links or redirects.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
(stamp="$here/query-attempt.lock"; set -C; : > "$stamp")
curl -q --silent --show-error --connect-timeout 6 --max-time 15 --max-filesize 230000 \
    --proto '=https' --retry 0 \
    --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
    --data-urlencode 'FORMAT=votable' --data-urlencode 'MAXREC=100' \
    --data-urlencode "QUERY@$here/ngc1097-query.adql" \
    'https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync' \
    --output "$here/tap-response.local.xml" --write-out 'HTTP %{http_code} bytes %{size_download} time %{time_total}\n'
