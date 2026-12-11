"""Replay sparse descriptor allocation and clean quota semantics on native records."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

p=Path(sys.argv[1])
archive=json.loads((p/"manifest.json").read_text())

def load(meta,key):
    item=meta["data"][key]
    b=(p/item["path"]).read_bytes()
    assert sha256(b).hexdigest()==item["sha256"]
    return np.frombuffer(b,"<u4").astype(np.int64)

def stock_quota(cap,raw_m,raw_s):
    reserve=min(raw_s,640,cap//4)
    m=min(raw_m,cap-reserve)
    return m,min(raw_s,cap-m,640)

def feasible_quota(cap,raw_m,raw_s,accepted_m,accepted_s):
    assert accepted_m<=raw_m and accepted_s<=raw_s and accepted_m+accepted_s>=cap
    _,s0=stock_quota(cap,raw_m,raw_s)
    s=max(cap-min(cap,accepted_m),min(s0,cap,accepted_s))
    return cap-s,s

quota_cases=[
    ("both-oversubscribed",4096,5920,1900,3650,800,(3456,640)),
    ("effective-cap-uses-quarter",1800,3290,680,1530,515,(1350,450)),
    ("sparse-single-donates-unused-allowance",4096,6300,1500,3900,565,(3531,565)),
    ("sparse-multi-donates-unused-allowance",4096,6300,1500,3420,750,(3420,676)),
]
quotas={}
for name,c,m,s,em,es,expected in quota_cases:
    plan=feasible_quota(c,m,s,em,es)
    assert plan==expected,(name,plan)
    quotas[name]={"raw":[m,s],"eligible":[em,es],"retained":plan}

def planner(tiles,limits,active,native_pairs):
    # Model precise worklist rows and fail-closed guard. Nothing owns a
    # native destination until the complete resource plan fits.
    desc=[]
    start=word_start=0
    bad=False
    for tile_id,cap,dst,cursor,m,s in tiles:
        if cursor<=cap:
            continue
        bad |= cap<=0 or cap>4096 or cursor>active or dst+cap>native_pairs
        desc.append((tile_id,start,cursor,cursor,cap,m,s,word_start,dst))
        start+=cursor
        word_start+=cap
    fits=bool(len(desc)<=limits[0] and start<=limits[1] and word_start<=limits[2] and
              (not desc or active<=524288) and not bad)
    return (desc if fits else []),fits,(len(desc),start,word_start)

rows=[]
cases=[("fixed-a","raster"),("fixed-a","scene"),("rewarm-a","raster"),("rewarm-a","scene")]
for name,stage in cases:
    frame=archive["cases"][name]
    act=frame["passes"][1 if stage=="raster" and name=="fixed-a" else
        9 if stage=="raster" else -1]["activeSlots"]
    meta=frame["images"][stage]
    caps,offsets,cursors=[load(meta,k) for k in ["caps","offsets","cursors"]]
    counts=load(meta,"counts").reshape(-1,2)
    assert act==33428
    n=len(caps)
    ds=np.where(cursors>caps)[0]
    assert list(ds)==meta["overflowTiles"]
    assert all(offsets[i+1]-offsets[i]==caps[i] for i in ds if i+1<n)
    # For overflow, sort posts min(cursor, cap), so retained is original cap.
    # Non-overflow is excluded even if the post-sort retained count is lower.
    packed=[(i,int(caps[i]),int(offsets[i]),int(cursors[i]),*map(int,counts[i])) for i in range(n)]
    budget=[len(ds),int(cursors[ds].sum()),int(caps[ds].sum())]
    end=int(offsets[-1]+caps[-1])
    work,safe,total=planner(packed,budget,act,end)
    assert safe and list(total)==budget and [x[0] for x in work]==list(ds)
    assert all(x[-1]+x[4]<=y[-1] for x,y in zip(work,work[1:]))
    if work:
        for j in range(3):
            smaller=budget.copy()
            smaller[j]-=1
            aborted,ok,_=planner(packed,smaller,act,end)
            assert aborted==[] and not ok
        assert not planner(packed,budget,524289,end)[1]
        corrupted=list(packed)
        i=int(ds[0])
        row=corrupted[i]
        corrupted[i]=(row[0],row[1],end,row[3],row[4],row[5])
        assert not planner(corrupted,budget,act,end)[1]
    record_bytes=budget[1]*20
    staged_bytes=budget[2]*4
    metadata_bytes=budget[0]*(32+4+4+16+4)+48
    rows.append({"case":name,"stage":stage,"activeSlots":act,"visibleTiles":n,"pressureTiles":len(work),
        "eligibleRecords":budget[1],"reservedWords":budget[2],
        "maxPerTileCursor":int(cursors[ds].max()) if len(ds) else 0,
        "maxCapExcess":int((cursors[ds]-caps[ds]).max()) if len(ds) else 0,
        "inverseSlotTileTests":act*len(work),"stockTraversalCandidateVisits":int(counts.sum()),
        "rankRecordBytes":record_bytes,"stagedPackedBytes":staged_bytes,
        "descriptorCountersArgsTelemetryBytes":metadata_bytes,
        "sparseScratchBytes":record_bytes+staged_bytes+metadata_bytes,
        "nativeStockListUsedBytes":end*8,
        "collectorDispatch":[(act+63)//64,len(work),1],"selectorDispatch":[len(work),1,1]})
assert rows[0]["pressureTiles"]==0 and rows[1]["pressureTiles"]==31
assert rows[2]["pressureTiles"]==rows[3]["pressureTiles"]==210
print(json.dumps({"nativeData":str(p),"quotaFixtures":quotas,"workload":rows},indent=2))
