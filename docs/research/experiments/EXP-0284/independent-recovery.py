"""Independent CPU reading of replay raster bytes and compact browser gate evidence."""
from array import array
from hashlib import sha256
import json
from pathlib import Path

root=Path(__file__).parent/"capture-recovery"
table=json.loads((root/"result.json").read_text())
assert table["repeatExact"] and not table["errors"]
rows={r["stage"]:r for r in table["stages"]}
readback={}
for stage,row in rows.items():
    blob=(root/row["file"]).read_bytes()
    assert sha256(blob).hexdigest()==row["rasterSha256"]
    readback[stage]=blob
assert readback["selected"]==readback["selected-repeat"]
assert {rows[s]["witness"]["gate"][0] for s in ("selected","selected-repeat")}=={0}
assert len({rows[s]["witness"]["fullHashes"][1] for s in ("selected","selected-repeat")})==1
for key in ["selected","selected-repeat","observation-mismatch"]:
    g=rows[key]["witness"]
    assert g["scope"]["fullWords"]==33554432 and g["scope"]["passed"]
    assert g["scope"]["outsideDifferences"]==g["scope"]["wrongSelected"]==g["scope"]["revertedDifferences"]==0
    assert g["fullHashes"][0]==g["fullHashes"][2]
assert rows["observation-mismatch"]["witness"]["gate"]==[64,11393]
assert len(set(rows["observation-mismatch"]["witness"]["fullHashes"]))==1
base=array('f')
after=array('f')
base.frombytes(readback["ordinary-before"])
after.frombytes(readback["selected"])
n=rows["selected"]["shape"][1]
values=[]
for c in range(3):
    a=base[c*n*n:(c+1)*n*n]
    b=after[c*n*n:(c+1)*n*n]
    delta=[y-x for x,y in zip(a,b)]
    d=(sum(map(abs,a))+sum(map(abs,b)))/2
    tiles=sorted({(i//n//16)*(n//16)+i%n//16 for i,v in enumerate(delta) if v})
    assert tiles==[41,71,713]
    values.append({"relative_l1":sum(map(abs,delta))/d,
        "relative_flux":sum(delta)/d,"changed_pixels":sum(x!=0 for x in delta),"changed_tiles":tiles})
print(json.dumps({"independent_raster_sha256":rows["selected"]["rasterSha256"],
    "same_command_full_selected_sha256":rows["selected"]["witness"]["fullHashes"][1],
    "ordinary_before_vs_selected_per_band":values},indent=2))
