"""Fetch only three identity- and full-footprint-screened public SINGS FITS files."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import requests

base=Path(__file__).parent
meta=json.loads((base/'m51_candidate_manifest.json').read_text())
headers=json.loads((base/'header_probe.json').read_text())
raw=base/'sings-originals'
raw.mkdir(exist_ok=True)
screened = meta['split_checks']
if meta['full_sings_envelope_radius_arcsec'] >= 574 or not screened or any(
    item['protected_alias_matches'] != 0
    or item['positive_dev_object_or_alias_rows'] <= 0
    or item['min_angular_bounding_footprint_margin_arcsec'] <= 120
    for item in screened.values()
):
    raise RuntimeError('M51 footprint and DEV eligibility must be verified before downloading')
for name,record in meta['split_checks'].items():
 manifest=Path('datasets/splat_realism_bench')/name
 if sha256(manifest.read_bytes()).hexdigest() != record['sha256']:
  raise RuntimeError(f'Re-run the footprint and alias screen for updated manifest {name}')

def acquire(product):
 h=headers[product]
 proof=meta['products'][product]
 expected=(base/f'{product}.header').read_bytes()
 if sha256(expected).hexdigest() != h['header_sha256'] or h['header_sha256'] != proof['header_sha256']:
  raise RuntimeError(f'Re-run the header and footprint screen for {product}')
 final=raw/f'{product}.fits'
 temp=final.with_suffix('.partial')
 if not final.exists():
  with requests.get(h['url'],stream=True,timeout=25) as response:
   response.raise_for_status()
   if 'Content-Length' in response.headers: assert int(response.headers['Content-Length'])==h['total_bytes']
   with temp.open('wb') as out:
    beginning=response.raw.read(len(expected))
    if beginning != expected:
     raise RuntimeError(f'Archive header changed for {product} before download')
    out.write(beginning)
    for chunk in response.raw.stream(1048576,decode_content=False):
     out.write(chunk)
     assert out.tell()<=h['total_bytes']
  assert temp.stat().st_size==h['total_bytes']
  temp.rename(final)
 assert final.stat().st_size==h['total_bytes']
 with final.open('rb') as checked:
  assert checked.read(len(expected))==expected
 return product,{'path':str(final),'url':h['url'],'size_bytes':final.stat().st_size,'sha256':sha256(final.read_bytes()).hexdigest(),'primary_header_verified':True}

with ThreadPoolExecutor(3) as executor:
 provenance=dict(executor.map(acquire,('sings_HA_SUB','sings_R','sings_I')))
(base/'sings_downloads.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(provenance,indent=2))
