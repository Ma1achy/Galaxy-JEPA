from hashlib import sha256
from pathlib import Path
import json
import sys
from collections import Counter

import numpy as np

fixture_dir,archive,baselines=map(Path,sys.argv[1:4])
f=json.loads((archive/"manifest.json").read_text())["captures"][0]
stock=json.loads((baselines/"capture.json").read_text())["captures"]
old=json.loads((fixture_dir/"distributions.json").read_text())
def load(path,doc):
    data=(path/doc["file"]).read_bytes()
    assert sha256(data).hexdigest()==doc["sha256"]
    return np.frombuffer(data,dtype="<u4")

def pin_priority(slot):
    # Independent scalar modulo arithmetic and sorting.
    v=slot^4038^0x9e3779b9
    h=(v*747796405+2891336453)%(1<<32)
    w=(((h>>(4+(h>>28)))^h)*277803737)%(1<<32)
    return w^(w>>22)

target=load(archive,f["records"]).reshape(-1,2)
bounds=load(archive,f["bounds"]).reshape(-1,4)
meta=load(archive,f["metadata"])
baseline_native=load(archive,f["survivors"])
size=f["layout"]["width"]*f["layout"]["height"]
dc,capcur,offset=meta[2*size:3*size],meta[3*size:4*size],meta[4*size:5*size]
cap=dc&8191
kept=dc>>13
assert np.all(kept==np.minimum(cap,capcur))
assert np.all(offset[:-1]+cap[:-1]<=offset[1:])
assert offset[-1]+cap[-1]<=f["layout"]["nativePairs"]
pressure=np.flatnonzero(capcur>cap)
assert pressure.tolist()==[41,71,713]
captures={}
for c in stock:
    if c["scene"]!="antennae_merger":
        continue
    for row in c["samples"]:
        if row["time"]!=0:continue
        assert row["macroHash"]==f["macroHash"] and row["residualHash"]==f["residualHash"]
        assert row["pressure"]["metadataHash"]==f["metadata"]["sha256"]
        captures[c["variant"]+"/"+row["id"]]=load(baselines,row["membership"])
captures["EXP-0269/ordinary"]=baseline_native
assert len(captures)==11

source_bytes=(fixture_dir/"evidence/held-4038.patch.u32").read_bytes()
actual=np.frombuffer(source_bytes,dtype="<u4").reshape(-1,3)
recover=[]
summary={}
omissions={}
pins={}
salt_rng=np.random.default_rng(27501)
salts=salt_rng.integers(0,1<<32,8192,dtype=np.uint32)
assert len(np.unique(salts))==len(salts)
draws={}
for d in f["descriptors"]:
    t,n,k,start=(d[name] for name in ("tile","cursor","capacity","first"))
    assert t in pressure and n==capcur[t] and k==cap[t]
    records=target[start:start+n]
    by_native={int(w):int(rank_pool) for w,rank_pool in records}
    assert len(by_native)==n
    # Validate the exact archive's non-geometric quantile/class qualification
    # again, independently of Node and the pinned Python planner.
    m,s=map(int,meta[2*t:2*t+2])
    reserve=min(s,1024,k//2)
    km=min(m,k-reserve)
    ks=min(s,1024,k-km)
    for entry,pool in by_native.items():
        slot=entry&0x7ffff
        p=pool>>16
        val=pool&65535
        bound=list(map(int,bounds[slot]))
        assert p in (0,1) and (bound[3]&3)==p+1
        assert val==((bound[2]>>13)&65535)
        assert entry>>19==min(bound[2]&8191,8190)
        c,b=(m,km) if p==0 else (s,ks)
        assert c<=b or val*min(c,65535)<min(b,65535)*65536
    sorted_rank=sorted(by_native,key=lambda word:pin_priority(word&0x7ffff))
    pins[t]=set(x&0x7ffff for x in sorted_rank[k:])
    selected=sorted(sorted_rank[:k])
    recover.extend((t,i,w) for i,w in enumerate(selected))
    stock_omitted=[]
    for name,w in captures.items():
        at,length=map(int,w[2*t:2*t+2])
        archive_kept=set(map(int,w[at:at+length]))
        assert length==len(archive_kept)==k
        assert archive_kept<=by_native.keys()
        stock_omitted.append(set(by_native)-archive_kept)
    classes=sum(v>=65536 for v in by_native.values())
    single_omit=sum(sum(by_native[v]>=65536 for v in s) for s in stock_omitted)/len(stock_omitted)
    stock_q16=sum(sum(by_native[v]&65535 for v in s) for s in stock_omitted)/(len(stock_omitted)*(n-k))
    omissions[t]=[{v&0x7ffff for v in a} for a in stock_omitted]
    nums=records[:,0]&0x7ffff
    pool=records[:,1]>>16
    all_worst=[]
    for seed in np.array_split(salts,128):
        # Stable full sort, rather than the draft's argpartition.
        h=(nums[None,:]^seed[:,None]^np.uint32(0x9e3779b9))*np.uint32(747796405)+np.uint32(2891336453)
        h2=((h>>((h>>np.uint32(28))+np.uint32(4)))^h)*np.uint32(277803737)
        scores=h2^(h2>>np.uint32(22))
        all_worst.append(np.argsort(scores,axis=1,kind="stable")[:,k:])
    draw=np.vstack(all_worst)
    draws[t]=nums[draw]
    pcg_class=float(pool[draw].sum(axis=1).mean())
    same=next(x for x in old["tiles"] if x["tile"]==t)
    assert pcg_class==same["candidate_salts"]["native_single"]["mean_count"]
    assert single_omit==same["stock"]["native_single"]["mean_count"]
    assert abs(stock_q16-same["stock"]["q16"]["mean"])<1e-9
    summary[t]={"native_destinations_half_open":[int(offset[t]),int(offset[t])+k],
                "eligible":n,"stock_kept":k,"eligible_singles":classes,
                "archived_unique_omission_sets":len({tuple(sorted(a)) for a in stock_omitted}),
                "stock_mean_omitted_singles":single_omit,"pcg_mean_omitted_singles":pcg_class,
                "uniform_exact_omitted_singles":(n-k)*classes/n,
                "stock_mean_omitted_q16":stock_q16}
assert np.array_equal(actual,np.array(recover,dtype=np.uint32))
pairs={}
for a,b in ((41,71),(41,713),(71,713)):
    both=[len(set(u)&set(v)) for u,v in zip(draws[a],draws[b])]
    pair=f"{a}/{b}"
    pairs[pair]={"common_pinned_omissions":len(pins[a]&pins[b]),
                 "common_salted_omissions_mean":float(np.mean(both)),
                 "common_archived_omissions_mean":float(np.mean([len(u&v) for u,v in zip(omissions[a],omissions[b])]))}
out={"all_read_archived_data_are_existing_synthetic":True,"active_slot_count":len(bounds),
     "archived_common_capacity_exact":True,"native_spans_do_not_overlap":True,
     "pinned_patch_sha256":sha256(source_bytes).hexdigest(),"pinned_patch_words":len(actual),
     "fixture_source_hashes":[f[k]["sha256"] for k in ("metadata","bounds","records","survivors")],
     "stock_capture_count":len(captures),"unique_full_stock_membership_buffers":len({sha256(v.tobytes()).hexdigest() for v in captures.values()}),
     "independent_preregistered_salt_count":len(salts),"subsets":summary,"pair_sharing":pairs}
print(json.dumps(out,indent=2))
