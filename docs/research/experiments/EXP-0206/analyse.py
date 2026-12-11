"""Find the earliest differing artifact and compare retained per-tile membership."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
plan=json.loads((root/"plan.json").read_text())
capture=json.loads((root/"manifest.json").read_text())
assert sha256((root/"plan.json").read_bytes()).hexdigest()==capture["planSha256"]
assert not capture["errors"]
w,h=plan["camera"]["width"],plan["camera"]["height"]
tx=(w+15)//16

def load(a,key,dtype,shape):
    r=a["data"][key]
    path=root/r["path"]
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==r["sha256"]
    return np.frombuffer(raw,dtype).reshape(shape)

def fdelta(r,s,key,shape,planar):
    a=load(r,key,"<f4",shape)
    b=load(s,key,"<f4",shape)
    if not planar:
        a=a.transpose(2,0,1)
        b=b.transpose(2,0,1)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    d=b.astype(float)-a
    ys,xs=np.where(np.any(d!=0,axis=0))
    tiles,counts=np.unique((ys//16)*tx+xs//16,return_counts=True)
    return {"pixelsByChannel":np.count_nonzero(d,axis=(1,2)).tolist(),
            "differingPixelTileCounts":dict(zip(map(str,tiles),map(int,counts))),
            "L1Change":np.sum(abs(d),axis=(1,2)).tolist()}

summary={}
groups={label:[case for case in capture["cases"] if case.startswith(label+'-')]
        for label in ["untouched","fixed","no-godray","rewarm"]}
for label, group in groups.items():
    for u,v in combinations(group,2):
        entry={}
        m,n=capture["cases"][u],capture["cases"][v]
        assert m["state"]==n["state"] and m["history"]==n["history"] and m["passes"]==n["passes"]
        for stage in ["raster","scene"]:
            a,b=m["images"][stage],n["images"][stage]
            diff={k:a["data"][k]["sha256"]!=b["data"][k]["sha256"] for k in set(a["data"])&set(b["data"]) if not k.startswith('list')}
            row={"differences":diff}
            if diff.get("linear"):
                row["linearDelta"]=fdelta(a,b,"linear",(3,h,w),True)
            if diff.get("emission"):
                row["foregroundDelta"]=fdelta(a,b,"emission",(h,w,4),False)
            if diff.get("trans"):
                row["transDelta"]=fdelta(a,b,"trans",(h,w,4),False)
            if "tileDigests" in a:
                tiles=[i for i,(x,y) in enumerate(zip(a["tileDigests"],b["tileDigests"])) if x!=y]
                row["tileMemberHashDifferences"]=tiles
                row["overflowTileCount"]=[len(q["overflowTiles"]) for q in [a,b]]
                cols=["counts","caps","offsets","cursors"]
                arrays={q:{k:load(c,k,"<u4",(-1,2) if k=="counts" else (-1,)) for k in cols}
                        for q,c in [("a",a),("b",b)]}
                for k in cols:
                    x,y=arrays["a"][k],arrays["b"][k]
                    mask=x!=y
                    if x.ndim==2:mask=mask.any(axis=1)
                    row[k+"ChangedTiles"]=np.flatnonzero(mask).tolist()
                row["memberChanges"]={}
                for i in tiles:
                    key="list"+str(i)
                    desc={q:{"counts":d["counts"][i].tolist(),"cap":int(d["caps"][i]),
                            "offset":int(d["offsets"][i]),"cursor":int(d["cursors"][i])} for q,d in arrays.items()}
                    if key in a["data"] and key in b["data"]:
                        xa,xb=load(a,key,"<u4",(-1,2)),load(b,key,"<u4",(-1,2))
                        ua,ub={tuple(map(int,l)) for l in xa},{tuple(map(int,l)) for l in xb}
                        desc["aOnly"]=sorted(ua-ub)
                        desc["bOnly"]=sorted(ub-ua)
                    row["memberChanges"][str(i)]=desc
            entry[stage]=row
        summary[u+"__"+v]=entry
print(json.dumps({"summary":summary,"caseHistoryTail":{k:v["history"][-3:] for k,v in capture["cases"].items()},
                  "lastPipelinePasses":{k:v["passes"][-1] for k,v in capture["cases"].items()}},indent=2))
