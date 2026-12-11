from hashlib import sha256
import json
from pathlib import Path

root=Path(__file__).resolve().parent
def load(file):
    return json.loads((root/file).read_text())

lock={
    "exp0238.patch":"00a3980a6f84e92d8626f008cd9e11ae2bc9877140b589e9fe00b3a3c250edb6",
    "exp0249.patch":"31f9c860878fb8acc7b23d3811fff69ffb25ca781d609dae232c1fc023aa0146",
}
for name,expected in lock.items():
    assert sha256((root/name).read_bytes()).hexdigest()==expected
r=load("native.json")
assert r["exact"] and not r["errors"]
rows=r["rows"]
none=load("native-plan.json")["native"]["none"]["rawOrdinaryHash"]
assert all(row["imageHashes"]["raster2"]==none for row in rows.values())
new=rows["status-requests"]; raw=rows["opt-no-request"]
assert raw["imageHashes"]["scene2"]==new["imageHashes"]["scene2"]==load("expected.json")["rows"]["packed-live"]["pressure"]["planar"]
def assert_orig(name):
    assert rows[name]["counts"]["statusCopies"]==0
for key in ("stock","default-off","opt-no-request"):assert_orig(key)
assert rows["default-off"]["statuses"]==dict(cold={"kind":"unavailable","reason":"disabled"},
                                           after={"kind":"unavailable","reason":"disabled"})
assert new["statuses"]["cold"]=={"kind":"unavailable","reason":"not-rendered"}
assert new["statuses"]["raster2"]=={"kind":"no-pressure"}
def demand(named,no):
    status,independent=named
    assert status["demand"]=={k:independent[k] for k in
        ("pressureTiles","eligibleRecords","stagedWords")} | dict(countsClipped=False)
    if status["kind"]=="applied":assert status["committedTiles"]==no==independent["pressureTiles"]
for i,k in ((1,"scene1"),(31,"scene2")):
    assert new["statuses"][k]["kind"]=="applied"
    demand((new["statuses"][k],new["metadata"][k]),i)
assert [(e["kind"],e["label"]) for e in new["stamp"] if e["label"] in ("raster2","scene1","scene2")]==[
    x for k in ("raster2","scene1","scene2") for x in (("frame",k),("read-status",k))]
assert new["statuses"]["capacity"]["kind"]=="cap-ineligible" and new["statuses"]["capacity"]["reason"]=="planner"
demand((new["statuses"]["capacity"],new["metadata"]["small-logical-cap"]),0)
assert new["statuses"]["viewport"]=={"kind":"cap-ineligible","reason":"viewport"}
assert not any(e["label"]=="viewport" for e in new["stamp"])
fault=rows["fault-control"]
assert fault["statuses"]["rankFault"]["kind"]=="gate-invalid"
demand((fault["statuses"]["rankFault"],fault["metadata"]["rank-fault"]),0)
print(json.dumps(dict(patchSha=lock,status=new["statuses"],deliberateRankFault=fault["statuses"]["rankFault"],
                      trace=new["stamp"],nativeStageSha=dict(noPressure=none,pressure=raw["imageHashes"]["scene2"])),indent=2))
