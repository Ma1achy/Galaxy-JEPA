"""Verify the complete observed native eligible sets and deterministic cutoff independently."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
root = Path(__file__).resolve().parent
plan_bytes=(root/"plan.json").read_bytes()
plan=json.loads(plan_bytes)
native=json.loads((root/"manifest.json").read_text())
assert native["exact"] and not native["errors"]
assert sha256(plan_bytes).hexdigest() == native["planSha256"]
assert native["originalSceneAAMatched"] is False

def read(artifact):
    raw=(root/artifact["path"]).read_bytes()
    assert sha256(raw).hexdigest()==artifact["sha256"]
    return raw

def rank(slot):
    h=(slot*747796405+2891336453)%2**32
    m=((h>>((h>>28)+4))^h)*277803737%2**32
    return (m^(m>>22))%65536

def word(x):
    return x[:,0].astype(np.uint32)*np.uint32(524288)+x[:,1].astype(np.uint32)

comparisons={}
scene_frames=[]
for side,row in native["cases"].items():
    footprints=[]
    for stage,image in row["original"].items():
        a=np.frombuffer(read(image),"<f4").reshape(3,plan["camera"]["height"],plan["camera"]["width"])
        assert np.isfinite(a).all()
        if stage=="scene":scene_frames.append(a)
    assert row["original"]["raster"]["sha256"]==plan["earlierRasterSha256"]
    assert row["stockHashes"]==row["restoreHashes"]
    assert row["delta"]["outside"]==0 and row["delta"]["tiles"]==plan["pressure"]
    native_inputs=np.frombuffer(read(row["eligible"]),"<u4").reshape(-1,4)
    actual=np.frombuffer(read(row["repairedLists"]),"<u4").reshape(-1,2)
    original=np.frombuffer(read(row["stockLists"]),"<u4").reshape(-1,2)
    p=q=0
    for t,n in zip(plan["target"],row["tiles"]):
        assert t=={k:n[k] for k in t}
        cap,depth=t["cap"],t["cursor"]
        allowed=native_inputs[p:p+depth]
        old=original[q:q+t["retained"]]
        got=actual[q:q+t["retained"]]
        assert len(allowed)==depth and np.all(allowed[:,3]==0) and t["counts"][1]==0
        assert np.array_equal(allowed[:,2],np.array([rank(int(s)) for s in allowed[:,1]],dtype=np.uint32))
        assert len(np.unique(allowed[:,1]))==len(allowed)
        assert len(old)==len(got)==t["retained"] and np.isin(word(old),word(allowed)).all()
        assert np.all(np.diff(word(old).astype(np.int64))>0)
        if t["pressure"]:
            by_rank=np.lexsort((allowed[:,1],allowed[:,2]))
            chosen=allowed[by_rank[:cap]]
            expected=np.sort(word(chosen))
            assert np.array_equal(word(got),expected)
            assert n["selectorTelemetry"][:2] == [1,cap] and n["selectorTelemetry"][3]==0
            cutoff=int(chosen[:,2].max())
        else:
            assert np.array_equal(old,got) and n["selectorTelemetry"]==[0,0,0,0]
            cutoff=None
        replacements=int((~np.isin(word(got),word(old))).sum())
        footprints.append({"id":t["id"],"cursor":depth,"capacity":cap,"physicalStockReplacements":replacements,
                           "quotaRankCutoff":cutoff,"selectorRadixScans":n["selectorTelemetry"][2]})
        p+=len(allowed)
        q+=len(got)
    assert p==plan["selectedPhysicalCount"]==len(native_inputs)
    assert q==len(actual)==len(original)
    comparisons[side]={"metrics":footprints,"replacementTotal":sum(x["physicalStockReplacements"] for x in footprints)}
a,b=scene_frames
d=b.astype(float)-a
m=np.any(d!=0,axis=0)
y,x=np.nonzero(m); tile=(y//16)*(plan["camera"]["width"]//16)+x//16
assert all(int(i) in plan["pressure"] for i in np.unique(tile))
print(json.dumps({"selectedEligible":plan["selectedPhysicalCount"],
    "overflowEligible":sum(x["cursor"] for x in plan["target"] if x["pressure"]),
    "overflowRetained":sum(x["cap"] for x in plan["target"] if x["pressure"]),
    "stockAATileDifferences":np.unique(tile).tolist(),
    "stockAANormalizedL1":(np.sum(abs(d),axis=(1,2))/np.sum(abs(a),axis=(1,2),dtype=float)).tolist(),
    "foreAndComposedRepairAAMatch":native["cases"]["a"]["repairHashes"]==native["cases"]["b"]["repairHashes"],
    "exactControlsVerified":True, "comparisons":comparisons},indent=2))
