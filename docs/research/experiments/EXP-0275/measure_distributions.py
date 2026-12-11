"""Held eligibility diagnostic for single common-cursor oversubscription."""
from collections import Counter
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

DRAW_COUNT=8192
PRIORITY_SEED=27501
UNIFORM_SEED=27502
ROOT=Path(__file__).parent

def pcg32(x):
    x=np.asarray(x,dtype=np.uint32)
    h=x*np.uint32(747796405)+np.uint32(2891336453)
    w=((h >> ((h >> np.uint32(28))+np.uint32(4)))^h)*np.uint32(277803737)
    return w^(w>>np.uint32(22))

def payload(root,spec,cols=None):
    p=root/spec["file"]
    b=p.read_bytes()
    assert sha256(b).hexdigest()==spec["sha256"],p
    data=np.frombuffer(b,dtype="<u4")
    return data.reshape((-1,cols)) if cols else data

def slice_tile(words,t):
    pos,count=map(int,words[2*t:2*t+2])
    return words[pos:pos+count]

def conditional_pmf(N,M,d):
    den=math.comb(N,d)
    return [(math.comb(M,k)*math.comb(N-M,d-k)/den if k<=M and d-k<=N-M else 0.)
            for k in range(d+1)]

def summary(removed, masks, covariates, reference_means):
    result={}
    for name,mask in masks.items():
        counts=mask[removed].sum(axis=1)
        freq=np.bincount(counts,minlength=removed.shape[1]+1)
        result[name]={"mean_count":float(counts.mean()),"counts":freq.tolist(),
            "stderr":float(np.std(counts,ddof=1)/np.sqrt(len(counts))) if len(counts)>1 else None}
    for name,values in covariates.items():
        means=values[removed].mean(axis=1)
        result[name]={"mean":float(means.mean()),"eligible_mean":reference_means[name],
            "stderr":float(np.std(means,ddof=1)/np.sqrt(len(means))) if len(means)>1 else None}
    counts=np.bincount(removed.ravel(),minlength=len(next(iter(masks.values()))))
    result["identity_counts"]={"ever_omitted":int((counts>0).sum()),"max_omissions":int(counts.max()),
        "observations":len(removed),"mean":float(counts.mean()),"histogram":np.bincount(counts).tolist()}
    return result

def run(eligible_dir,stock_dir):
    source=json.loads((eligible_dir/"manifest.json").read_text())
    fixture,=source["captures"]
    obs=payload(eligible_dir,fixture["records"],2)
    bounds=payload(eligible_dir,fixture["bounds"],4)
    reference_tiles=fixture["descriptors"]
    baseline=json.loads((stock_dir/"capture.json").read_text())
    stock=[]
    for group in baseline["captures"]:
        if group["scene"]!="antennae_merger":
            continue
        for sample in group["samples"]:
            if sample["time"]!=0:
                continue
            assert sample["macroHash"]==fixture["macroHash"] and sample["residualHash"]==fixture["residualHash"]
            assert sample["pressure"]["metadataHash"]==fixture["metadata"]["sha256"]
            stock.append((group["variant"]+"/"+sample["id"], payload(stock_dir,sample["membership"])))
    stock.append(("EXP-0269/ordinary",payload(eligible_dir,fixture["survivors"])))
    assert len(stock)==11
    width,height=(fixture["layout"][k] for k in ("width","height"))
    salt_rng=np.random.default_rng(PRIORITY_SEED)
    uniform_rng=np.random.default_rng(UNIFORM_SEED)
    salts=salt_rng.integers(0,1<<32,DRAW_COUNT,dtype=np.uint32)
    report={"stock_captures":[s[0] for s in stock],"tiles":[],"pair_sharing":[]}
    omissions={}
    for descriptor in reference_tiles:
        t,n,k,offset=[descriptor[field] for field in ("tile","cursor","capacity","first")]
        d=n-k
        eligible=obs[offset:offset+n]
        words,rank_pool=eligible[:,0],eligible[:,1]
        slots=words&np.uint32(0x7ffff)
        assert len(set(slots))==n
        eligibility_w={int(word):i for i,word in enumerate(words)}
        native_n=fixture["layout"]["activeSlots"]
        native_b=bounds[slots]
        xl=np.maximum(((native_b[:,0]&65535).astype(int)-32768),0)
        yl=np.maximum(((native_b[:,0]>>16).astype(int)-32768),0)
        xh=np.minimum(((native_b[:,1]&65535).astype(int)-32768),width-1)
        yh=np.minimum(((native_b[:,1]>>16).astype(int)-32768),height-1)
        assert max(slots)<native_n
        area=(xh-xl+1)*(yh-yl+1)
        masks={"native_single":rank_pool>=65536,"camera_star":slots>=46331,"footprint_ge_16":area>=16}
        covariates={"depth":words>>19,"q16":rank_pool&65535,"bbox_area":area}
        means={name:float(arr.mean()) for name,arr in covariates.items()}
        empirical=[]
        for _label,archive in stock:
            survived=slice_tile(archive,t)
            assert len(survived)==k
            kept={eligibility_w[int(w)] for w in survived}
            assert len(kept)==k
            empirical.append(sorted(set(range(n))-kept))
        empirical=np.array(empirical)
        candidate=np.vstack([
            np.argpartition(pcg32(slots[None,:]^s[:,None]^np.uint32(0x9e3779b9)),n-d,axis=1)[:,n-d:]
            for s in np.array_split(salts,DRAW_COUNT//128)
        ])
        rng=np.array([uniform_rng.choice(n,d,replace=False) for _ in range(DRAW_COUNT)])
        pinned=np.argpartition(pcg32(slots^np.uint32(4038)^np.uint32(0x9e3779b9)),n-d)[None,n-d:]
        hypothesis={}
        for name,mask in masks.items():
            m=int(mask.sum())
            hypothesis[name]={"eligible_count":m,"mean_count":d*m/n,"hypergeometric_pmf":conditional_pmf(n,m,d)}
        report["tiles"].append({"tile":t,"eligible":n,"retained":k,"omitted":d,"hypergeometric":hypothesis,
            "stock":summary(empirical,masks,covariates,means),
            "uniform":summary(rng,masks,covariates,means),
            "candidate_salts":summary(candidate,masks,covariates,means),
            "candidate4038":summary(pinned,masks,covariates,means),
            "candidate4038_omitted":[[int(words[i]),int(rank_pool[i])] for i in pinned[0]],
        })
        omissions[t]={"slots":set(slots),"candidate4038":slots[pinned],"candidate":slots[candidate],
                      "uniform":slots[rng],"stock":slots[empirical]}
    for a,b in itertools.combinations(omissions,2):
        overlap={"tiles":[a,b],"common_eligible":len(omissions[a]["slots"] & omissions[b]["slots"])}
        for id in ("candidate4038","candidate","uniform","stock"):
            shared=[len(set(x)&set(y)) for x,y in zip(omissions[a][id],omissions[b][id])]
            overlap[id]={"mean":float(np.mean(shared)),"nonzero":sum(k>0 for k in shared),"runs":len(shared)}
        report["pair_sharing"].append(overlap)
    report["config"]={"draws":DRAW_COUNT,"salt_rng":PRIORITY_SEED,"uniform_rng":UNIFORM_SEED}
    return report

if __name__=="__main__":
    result=run(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(result,indent=2,allow_nan=False))
