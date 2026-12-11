"""Discover archive metadata links for positively screened NGC 1672 only."""
import json
from pathlib import Path
import re
import sys
from urllib.parse import urljoin

from bs4 import BeautifulSoup
import requests

p=Path(sys.argv[1]);g=json.loads((p/'alternate1672_partition.json').read_text())
assert g['positive_DEV_identity'] and not g['protected_identity_or_core_geometry']
urls={'hst_overview':'https://archive.stsci.edu/hlsp/phangs',
      'phangs_cat':'https://archive.stsci.edu/hlsp/phangs/phangs-cat'}
result={'links':{}}
for n,u in urls.items():
    r=requests.get(u,timeout=12);r.raise_for_status();s=BeautifulSoup(r.text,'html.parser')
    found=[]
    for a in s.find_all('a',href=True):
        href=urljoin(u,a['href']);title=a.get_text(' ',strip=True)
        if re.search(r'1672',href) or (n=='phangs_cat' and re.search(r'dr5|readme',href,re.I)):
            if ('/images/' in href or 'thumbnail' in href or title=='Expand Image'):continue
            found.append({'link':href,'label':title})
    result['links'][n]=found
(p/'alternate_archive.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
