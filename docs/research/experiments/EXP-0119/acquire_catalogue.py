"""Fetch only ESO M61 DR1.1 catalogue centroids strictly within 65 arcsec."""
from csv import DictReader
import hashlib
from io import StringIO
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

from astropy.coordinates import SkyCoord

ROOT=Path(__file__).resolve().parent
g=json.loads((ROOT/"gate.json").read_text())
endpoint=g["tap_endpoint"]
adql=g["exact_bounded_adql"]
assert endpoint=="https://archive.eso.org/tap_cat/sync"
assert "GAL_NAME='NGC4303'" in adql and "CIRCLE('ICRS',185.4788,4.4736,0.01805555555)" in adql
assert min(v['edge_clearance_arcsec'] for v in g['frozen_safety'])>120
url=endpoint+"?"+urlencode({"REQUEST":"doQuery","LANG":"ADQL","FORMAT":"csv","MAXREC":"3500","QUERY":adql})
with urlopen(url,timeout=14) as apparent:
    raw=apparent.read(2*1024*1024+1)
    assert len(raw)<=2*1024*1024
    headers={k:apparent.headers.get(k) for k in ('Date','Content-Type','ETag','Last-Modified')}
    final_url=apparent.geturl()
assert final_url.startswith(endpoint+"?")
cat=DictReader(StringIO(raw.decode()))
rows=list(cat)
assert 0<len(rows)<3500
assert len({r['SOURCE_ID'] for r in rows})==len(rows)
assert all(r['GAL_NAME']=='NGC4303' for r in rows)
sky=SkyCoord([float(r['RAJ2000']) for r in rows],[float(r['DECJ2000']) for r in rows],unit='deg')
centre=SkyCoord(*g['centre_icrs_deg'],unit='deg')
last=float(centre.separation(sky).arcsec.max())
assert last<=65.00001
(ROOT/"m61-nebulae-65arcsec.csv").write_bytes(raw)
artifact={"request_url":url,"response_headers":headers,"csv_sha256":hashlib.sha256(raw).hexdigest(),
          "bytes":len(raw),"rows":len(rows),"max_centroid_radius_arcsec":last,
          "gate_sha256":hashlib.sha256((ROOT/"gate.json").read_bytes()).hexdigest()}
(ROOT/"catalogue_provenance.json").write_text(json.dumps(artifact,indent=2)+"\n")
print(json.dumps(artifact,indent=2))
