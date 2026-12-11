"""Fetch exactly six frozen admitted native image spans; payload custody is local."""
import hashlib
import json
import sys
from header_gate import IDENTITIES, PACKET, RAW, transport

PLAN = (
    ("SCI", 77760,1209071),
    ("WHT",1215360,2346671),
    ("CTX",2352960,3484271),
)
EXPECTED_TOTAL=6_787_872
layout_path=PACKET/"native-header-result.json"
layout=json.loads(layout_path.read_text())
assert set(layout)==set(IDENTITIES)
planned=[]
for root,(band,tag) in IDENTITIES.items():
    assert layout[root]["etag"]==tag
    assert layout[root]["sky_parent_max_envelope_radius_arcsec"]+2<252
    assert layout[root]["target_min_edge_arcsec"]>2.5
    science=[r for r in layout[root]["hdu_layout"] if r["name"] in {p[0] for p in PLAN}]
    actual=tuple((r["name"],r["data_offset"],r["data_offset"]+r["native_payload_bytes"]-1) for r in science)
    assert PLAN==actual
    planned.extend((root,tag,name,start,end) for name,start,end in actual)
assert len(planned)==6 and sum(end-start+1 for _,_,_,start,end in planned)==EXPECTED_TOTAL
result=[]
for root,tag,name,start,end in planned:
    payload=transport(root,tag,start,end-start+1,allow_fetch="--fetch" in sys.argv)
    result.append({"root":root,"plane":name,"inclusive_range":[start,end],"etag":tag,
                   "payload_sha256":hashlib.sha256(payload).hexdigest(),"bytes":len(payload)})
assert sum(r["bytes"] for r in result)==EXPECTED_TOTAL
(PACKET/"science-receipts.json").write_text(json.dumps(result,indent=2)+"\n")
