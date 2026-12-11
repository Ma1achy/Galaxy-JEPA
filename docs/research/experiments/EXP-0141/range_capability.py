"""Test bounded range semantics using two disjoint FITS header cards only."""
import json
from pathlib import Path
import sys
import requests

package=Path(sys.argv[1])
product=json.loads((package/'headers.json').read_text())['F187N']['url']
records={}
for shape in ('bytes=0-79','bytes=0-79,2880-2959'):
    with requests.get(product,headers={'Range':shape,'Accept-Encoding':'identity'},stream=True,timeout=12) as r:
        records[shape]={'code':r.status_code,'type':r.headers.get('Content-Type'),
                        'content_range':r.headers.get('Content-Range'),'length':r.headers.get('Content-Length'),
                        'materialized_response_body':False}
        if r.status_code==206 and r.headers.get('Content-Range','').startswith('bytes 0-79/'):
            assert len(r.raw.read(80))==80
            records[shape]['materialized_response_body']=True
(package/'range_capability.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(records,indent=2))
