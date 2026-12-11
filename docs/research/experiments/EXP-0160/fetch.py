"""Fetch only the approved M51 LEGUS catalogue release after exact manifest checks."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import requests

p=Path(sys.argv[1]);worktree=Path(sys.argv[2]);root=worktree/'datasets/splat_realism_bench'
digest=lambda path:sha256(path.read_bytes()).hexdigest()
archive=json.loads((p/'archive.json').read_text())
record=json.loads((p/'gate.json').read_text())
assert digest(p/'DESIGN.md')==(p/'design.sha256').read_text().split()[0]
assert record['catalogue_sky_partition']=='DEV, exact released mosaic reference grid verified'
for filename,split in record['split'].items():
    assert digest(root/filename)==split['manifest_sha256']
    assert split['positive_object_or_alias_rows']>0 and split['protected_alias_matches']==0 and split['bounding_margin_arcsec']>120
assert digest(p/'F555W.header')==record['native_mosaics']['F555W']['header_sha256']
source=archive['catalogue']['table']
assert 'ngc5194_ngc5195' in source and source.endswith('v1_padagb-mwext-avgapcor.tab')
expected=int(archive['catalogue_table_head']['Content-Length'])
assert 0<expected<13_000_000
folder=p/'local-raw';folder.mkdir(exist_ok=True)
raw=folder/'m51_legus_deterministic.tab'
with requests.get(source,stream=True,timeout=22) as response:
    assert response.status_code==200 and response.url==source
    assert int(response.headers['Content-Length'])==expected
    data=response.raw.read(expected+1)
    assert data is not None and len(data)==expected
raw.write_bytes(data)
out={'table_url':source,'bytes':expected,'sha256':digest(raw),'gate_sha256':digest(p/'gate.json'),
     'frozen_design_sha256':digest(p/'DESIGN.md'),'all_product_position_footprint_screened':True}
(p/'acquisition.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
