#!/bin/sh
set -eu
# Run only after the l030 gate has replayed successfully. Each response contains one count.
box='ra BETWEEN 281.502142 AND 281.541142 AND dec BETWEEN -2.628642 AND -2.589642'
photometry='japermag3 > 0 AND hapermag3 > 0 AND kapermag3 > 0 AND japermag3err > 0 AND japermag3err < 0.15 AND hapermag3err > 0 AND hapermag3err < 0.15 AND kapermag3err > 0 AND kapermag3err < 0.15'
case "${1:-all}" in
  all) where="$box" ;;
  three_band) where="$box AND $photometry" ;;
  conservative) where="$box AND $photometry AND priorsec = 0 AND ABS(mergedclassstat) <= 3" ;;
  *) exit 2 ;;
esac
response=$(curl --get --max-time 20 --silent --show-error --fail \
  'https://datalab.noirlab.edu/tap/sync' \
  --data-urlencode 'REQUEST=doQuery' --data-urlencode 'LANG=ADQL' \
  --data-urlencode 'FORMAT=csv' --data-urlencode 'MAXREC=1' \
  --data-urlencode "QUERY=SELECT COUNT(*) AS n FROM ukidss_dr11plus.gpssource WHERE $where")
printf '%s\n' "$response" | awk 'NR==1 && tolower($0)!="n"{exit 1} NR==2 && $0!~/^[0-9]+$/{exit 1} NR>2{exit 1} {print} END{if(NR!=2) exit 1}'
