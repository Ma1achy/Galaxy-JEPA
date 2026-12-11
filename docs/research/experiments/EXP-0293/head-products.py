"""Targeted HEAD metadata. Never reads a FITS response body."""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import requests

ids=("ALMA00000004","ALMA00000009","ALMA00000053","ALMA00000057")
bases=("https://jvo.nao.ac.jp/skynode/do/download/alma/public/cube_primary/",
       "https://jvo.nao.ac.jp/portal/alma/sv/download.do?action=download.fits&dataId=")
def probe(item):
    label,url=item
    try:
        with requests.head(url,stream=True,allow_redirects=False,timeout=(6,12),headers={"Accept-Encoding":"identity"}) as r:
            fields=("content-type","content-length","content-disposition","accept-ranges","etag","last-modified")
            return {"product":label,"url":url,"status":r.status_code,
                    "headers":{k:r.headers.get(k) for k in fields}}
    except requests.RequestException as e:
        return {"product":label,"url":url,"error":type(e).__name__}
with ThreadPoolExecutor(max_workers=4) as pool:
    print(json.dumps(list(pool.map(probe,((v,b+v+"_00_00_00") for v in ids for b in bases))),indent=2))
