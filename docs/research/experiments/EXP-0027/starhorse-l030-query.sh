#!/bin/sh
# Same 100 arcsec sub-footprint as the verified GLIMPSE l030 catalogue test.
curl --fail --silent --show-error --max-time 60 --get \
  'https://vizier.cfa.harvard.edu/viz-bin/asu-tsv' \
  --data-urlencode '-source=I/354/starhorse2021' \
  --data-urlencode '-c=281.521642 -2.609142' \
  --data-urlencode '-c.rs=100' \
  --data-urlencode '-out=Source,RA_ICRS,DE_ICRS,dist16,dist50,dist84,AV16,AV50,AV84,FlagOut,FlagPhoto,fidelity' \
  --data-urlencode '-out.max=unlimited'
