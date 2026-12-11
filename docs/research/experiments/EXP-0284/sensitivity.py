"""Measure held raster sensitivity against all pinned ordinary A/A image pairs."""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

import numpy as np

def image(root, spec, shape, hash_field="sha256"):
    data=(root/spec["file"]).read_bytes()
    assert sha256(data).hexdigest()==spec[hash_field]
    a=np.frombuffer(data,dtype="<f4").reshape(shape).astype(np.float64)
    assert np.isfinite(a).all()
    return a

def measure(a,b):
    diff=b-a
    axes=(1,2)
    flux_a=a.sum(axis=axes)
    flux_b=b.sum(axis=axes)
    den=(np.abs(a)+np.abs(b)).sum(axis=axes)/2
    positive=lambda x: np.maximum(x,0)
    ap,bp=positive(a),positive(b)
    an,bn=ap/ap.sum(axis=axes)[:,None,None],bp/bp.sum(axis=axes)[:,None,None]
    n=a.shape[1]
    tiles=np.any((a!=b).reshape(3,n//16,16,n//16,16),axis=(0,2,4)).ravel()
    return {"relative_l1":(np.abs(diff).sum(axis=axes)/den).tolist(),
            "relative_flux":((flux_b-flux_a)/den).tolist(),
            "positive_unit_flux_l1":np.abs(an-bn).sum(axis=axes).tolist(),
            "peak_absolute":np.abs(diff).max(axis=axes).tolist(),
            "changed_tiles":np.flatnonzero(tiles).tolist()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    ap.add_argument("archive0260",type=Path)
    ap.add_argument("archive0269",type=Path)
    args=ap.parse_args()
    fresh=json.loads((args.capture/"result.json").read_text())
    stock=json.loads((args.archive0260/"capture.json").read_text())
    control=json.loads((args.archive0269/"manifest.json").read_text())["captures"][0]
    n=stock["size"]
    images={}
    for c in stock["captures"]:
        if c["scene"]!="antennae_merger":
            continue
        for s in c["samples"]:
            if s["time"]!=0:
                continue
            assert s["macroHash"]==control["macroHash"]
            assert s["residualHash"]==control["residualHash"]
            assert s["pressure"]["metadataHash"]==control["metadata"]["sha256"]
            images[c["variant"]+"/"+s["id"]]=image(args.archive0260,s,(3,n,n))
    images["EXP-0269/ordinary"]=image(args.archive0269,control["raster"],(3,n,n))
    assert len(images)==11
    pairs=[measure(a,b) for a,b in itertools.combinations(images.values(),2)]
    aa={}
    for key in ["relative_l1","relative_flux","positive_unit_flux_l1","peak_absolute"]:
        vals=np.array([p[key] for p in pairs])
        aa[key]={"min":vals.min(axis=0).tolist(),"max":vals.max(axis=0).tolist(),
            "median":np.median(vals,axis=0).tolist()}
    current={s["stage"]:image(args.capture,s,(3,n,n),"rasterSha256") for s in fresh["stages"]}
    result={"bands":stock["bands"],"ordinary_stock_pair_count":len(pairs),"reference_a_a":aa,"gates":fresh.get("repeatExact")}
    if "selected" in current:
        selected=current["selected"]
        result["candidate_vs_frozen_stock"]={k:measure(a,selected) for k,a in images.items()}
        result["candidate_vs_current_ordinary"]={k:measure(a,selected) for k,a in current.items()
            if k in ("ordinary-before","ordinary-after","observation-mismatch")}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
