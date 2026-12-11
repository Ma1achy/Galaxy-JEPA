"""Verify exact raster reproduction and inspect changed raster tiles independently."""
from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys

root=Path(__file__).parent
archive_dir=root/"archive"
capture=root/"capture"
archive=json.loads((archive_dir/"fixture.json").read_text())
run=json.loads((capture/"result.json").read_text())
n=archive["size"]
assert sys.byteorder=="little"
assert run["exact"] is True and not run["errors"]
assert [r["token"] for r in run["captures"]]==[
    "ordinary-before","held-A","repeat-A","held-B","repeat-B","restore-A","ordinary-after"]
actual={}
for row in run["captures"]:
    b=(capture/row["file"]).read_bytes()
    assert sha256(b).hexdigest()==row["sha256"] and len(b)==12*n*n
    if row["selection"]:
        a=archive["samples"][row["selection"]]
        parent=(archive_dir/a["file"]).read_bytes()
        assert b==parent
        assert row["membershipHash"]==a["membership"]["sha256"]
    actual[row["token"]]=b

def membership(row):
    p=(archive_dir/row["membership"]["file"]).read_bytes()
    assert sha256(p).hexdigest()==row["membership"]["sha256"]
    words=array('I')
    words.frombytes(p)
    tiles=(n//16)**2
    return [words[s:s+k] for s,k in zip(words[:2*tiles:2],words[1:2*tiles:2])]

def raster_pair(a,b):
    aa=array('f'); bb=array('f')
    aa.frombytes(a); bb.frombytes(b)
    count=n*n
    metric={}
    for band in range(3):
        v=aa[band*count:(band+1)*count]
        w=bb[band*count:(band+1)*count]
        dif=[x-y for x,y in zip(v,w)]
        total=sum(abs(x) for x in v)+sum(abs(x) for x in w)
        metric[band]={"relative_l1":2*sum(abs(d) for d in dif)/total,
            "changed_pixels":sum(d!=0 for d in dif),
            "tiles":sorted({(i//n//16)*(n//16)+(i%n//16) for i,d in enumerate(dif) if d!=0})}
    return metric

a,b=map(membership,archive["samples"].values())
mtiles=[i for i,(s,t) in enumerate(zip(a,b)) if s!=t]
assert mtiles==[41,713]
ab=raster_pair(actual['held-A'],actual['held-B'])
assert all(row["tiles"]==mtiles for row in ab.values())
uniforms=("metadataHash","macroHash","residualHash","obsHash","lutHash","weightsHash")
assert all(len({r[f] for r in run["captures"]})==1 for f in uniforms)
assert run["captures"][0]["membershipHash"]!=run["captures"][-1]["membershipHash"]
print(json.dumps({"captures":len(run["captures"]),"exact_held_rasters":5,
    "stable_hashes":{f:run["captures"][0][f] for f in uniforms},
    "archived_ab":{"membership_tiles":mtiles,"bands":ab},
    "ordinary_before_after":raster_pair(actual['ordinary-before'],actual['ordinary-after'])},indent=2))
