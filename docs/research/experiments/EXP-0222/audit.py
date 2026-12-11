"""Compare direct and forward collection work and force global fallback cases."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

archive=Path(sys.argv[1])
data=json.loads((archive/"manifest.json").read_text())

def read(fields,name):
    record=fields["data"][name]
    raw=(archive/record["path"]).read_bytes()
    assert sha256(raw).hexdigest()==record["sha256"]
    return np.frombuffer(raw,"<u4").astype(np.int64)

def sparse_map(cursors,caps,capacity):
    chosen=np.flatnonzero(cursors>caps)
    out=np.zeros(len(caps),dtype=np.int64)
    if len(chosen)>capacity[0] or int(cursors[chosen].sum())>capacity[1] or int(caps[chosen].sum())>capacity[2]:
        return out, []
    out[chosen]=np.arange(1,len(chosen)+1)
    return out,chosen.tolist()

def commit_gate(planned,ready,stock,staged):
    result=stock.copy()
    if len(ready)!=len(planned) or any(x!=5 for x in ready):
        return result
    for key in planned:
        result[key]=staged[key]
    return result

results=[]
for fixture,stage,access in [("fixed-a","raster",1),("fixed-a","scene",-1),
        ("rewarm-a","raster",9),("rewarm-a","scene",-1)]:
    current=data["cases"][fixture]
    active=current["passes"][access]["activeSlots"]
    slot=current["images"][stage]
    counts=read(slot,"counts").reshape(-1,2)
    caps,offsets,cursors=(read(slot,k) for k in ("caps","offsets","cursors"))
    ys=np.flatnonzero(cursors>caps)
    assert ys.tolist()==slot["overflowTiles"]
    do=[len(ys),int(cursors[ys].sum()),int(caps[ys].sum())]
    mapping,all_need=sparse_map(cursors,caps,do)
    assert all_need==ys.tolist()
    assert np.count_nonzero(mapping)==len(ys)
    assert np.array_equal(mapping[ys],np.arange(1,len(ys)+1))
    pressure_set=set(all_need)
    untouched=set(range(len(caps)))-pressure_set
    # A stock allocated underfill has retained==cursor and remains outside.
    offsets_delta=np.diff(offsets)
    no_pressure_underfills=[k for k in untouched if k<len(caps)-1 and cursors[k]<offsets_delta[k]]
    assert all(mapping[k]==0 for k in no_pressure_underfills)
    # No variant can change stock markers if any expected tile is rejected.
    stock={i:("stock",i) for i in range(len(caps))}
    staged={i:("selected",i) for i in all_need}
    success=commit_gate(all_need,[5]*len(all_need),stock,staged)
    assert {i for i,u in success.items() if u!=stock[i]}==pressure_set
    if all_need:
        for too_small in [0,1,2]:
            budget=do.copy()
            budget[too_small]-=1
            m,failed=sparse_map(cursors,caps,budget)
            assert not any(m) and failed==[]
        stages=[5]*len(all_need)
        for j in range(len(stages)):
            for rejected in [2,4]:
                stages[j]=rejected
                assert commit_gate(all_need,stages,stock,staged)==stock
            stages[j]=5
        assert commit_gate(all_need,stages[:-1],stock,staged)==stock
    total_trials=int(counts.sum())
    pressure_trials=int(counts[ys].sum())
    footprint=do[1]*20+do[2]*4+len(ys)*60
    results.append({"case":fixture,"stage":stage,"activeSubmittedSlots":active,"pressureTiles":len(ys),
        "activeEligibilityReadsInverse":active*len(ys),
        "forwardTraversedTileVisits":total_trials if len(ys) else 0,
        "forwardPerPoolRankGateVisits":pressure_trials,"forwardNativeWrites":0,
        "exactEligibleRecords":do[1],"allocatedMembershipWords":do[2],"noOverflowAllocatedUnderfillTiles":len(no_pressure_underfills),
        "inverseScratchBytes":footprint+48,
        "forwardScratchBytesWithGlobalGate":footprint+64+len(caps)*4,
        "forwardCollectorDispatch":[(active+63)//64 if len(ys) else 0,1,1],
        "indirectSelectionValidateAndCommit":[len(ys),1,1],
        "singleTileValidationFailureKeepsAllNativeWritesDisabled":True})
print(json.dumps({"scope":"CPU work model over exact EXP-0206 cursor/cap/count observations", "cases":results},indent=2))
