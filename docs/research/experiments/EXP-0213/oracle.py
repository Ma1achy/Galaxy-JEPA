from hashlib import sha256
import json
from pathlib import Path

import numpy as np
root=Path(__file__).resolve().parent
fixed=json.loads((root/"natural-manifest.json").read_text())
inject=json.loads((root/"sensitivity-manifest.json").read_text())
assert fixed["exact"] and inject["exact"] and not fixed["errors"] and not inject["errors"]
for j,path in [(fixed,"natural-plan.json"),(inject,"plan.json")]:
    assert sha256((root/path).read_bytes()).hexdigest()==j["planSha256"]
def read(record,natural=True):
    where=Path(record["path"])
    if natural:
        where=Path("natural-output")/where.name
    buf=(root/where).read_bytes()
    assert sha256(buf).hexdigest()==record["sha256"]
    return buf
def as_image(buf):
    return np.frombuffer(buf,"<f4").reshape(640,640,4)
summary={}
for state in ["nominal","no-godray"]:
    a,b,back=(fixed["cases"][state+"-"+arm] for arm in ["stock","paired","restoration"])
    assert a["noOverflowHash"]==b["noOverflowHash"]==back["noOverflowHash"]
    assert a["state"]==b["state"]==back["state"]
    assert a["history"]==b["history"]==back["history"]
    for field in ["eligible","activeLod","repairedLists","repairedEmission","repairedTrans","repairedScene"]:
        assert read(a[field])==read(b[field])==read(back[field])
    x=np.frombuffer(read(a["activeLod"]),"<u4").reshape(-1,7)
    f=x[:,4:7].view("<f4")
    vals=x[:,2].view("<f4")
    scene=as_image(read(a["repairedScene"]))[:,:,:3]
    assert np.isfinite(scene).all() and np.any(scene>0)
    assert np.all(f.max(axis=1)>0) and vals.min()>-2.48
    ids=inject["cases"][state+"-stock"]
    assert a["noOverflowHash"]==ids["noOverflowHash"]
    assert a["repairHashes"]==ids["repairHashes"]
    assert read(a["activeLod"])==read(ids["activeLod"],False)
    s=ids["sensitivityReadback"]
    assert s["slot"]==6872 and s["projectedOriginal"][2]>0 and s["projectedLegacy"][2]>0
    assert s["projectedPaired"]==[0,0,0]
    assert s["opticalDepthExact"] and s["transmittanceExact"] and s["effect"]["outside"]==0
    summary[state]={"naturalRetainedLOD":len(x),"minLogAmp":float(vals.min()),
                    "nativeBandEmissionSums":np.sum(scene,axis=(0,1),dtype=float).tolist(),
                    "allNaturalProductsExactlyEqual":True,
                    "shotSensitivity":s["stats"], "nativeRetainedTilesForShot":len(s["nativeTiles"])}
print(json.dumps(summary,indent=2,allow_nan=False))
