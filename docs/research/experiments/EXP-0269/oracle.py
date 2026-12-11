"""Independent CPU walk of inherited native bounds and quantile candidates."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

F = np.float32

def clamp(value, lower, upper):
    return min(upper,max(lower,value))

def bbox(word):
    return (word & 65535)-32768,((word >> 16) & 65535)-32768

def row_span(x0,y0,x1,y1,y,width,flags):
    lo=max(x0,0)
    hi=min(x1,width-1)
    if lo>hi or not (flags & 4) or x1-x0<4 or y1-y0<4:
        return lo,hi
    rho=clamp(F(((flags>>8)&4095)-2048)/F(2048),F(-.992),F(.992))
    cy=F(y0+y1+1)*F(.5)
    ey=F(y1-y0+1)*F(.5)
    cx=F(x0+x1+1)*F(.5)
    ex=F(x1-x0+1)*F(.5)
    left_y=clamp((F(y)-F(.42)-cy)/ey,F(-1),F(1))
    right_y=clamp((F(y+1)+F(.42)-cy)/ey,F(-1),F(1))
    low_y=clamp(-rho,left_y,right_y)
    high_y=clamp(rho,left_y,right_y)
    one=F(1)
    om=max(one-rho*rho,F(0))
    left_norm=rho*low_y-np.sqrt(max(om*(one-low_y*low_y),F(0)))
    right_norm=rho*high_y+np.sqrt(max(om*(one-high_y*high_y),F(0)))
    left=math.floor(cx+left_norm*ex-F(.85))
    right=math.floor(cx+right_norm*ex+F(.85))
    return max(left,lo),min(max(right,left),hi)

def walk_pressure(bounds, metadata, width, height, target_tiles):
    n=width*height
    raw=metadata[:2*n].reshape(n,2)
    cap=metadata[2*n:3*n]&0x1fff
    targets=set(target_tiles)
    rows={tile:tile//width for tile in targets}
    byrow={}
    for i,y in rows.items():
        byrow.setdefault(y,[]).append(i)
    coverage={tile:[0,0] for tile in targets}
    eligible={tile:[] for tile in targets}
    for slot,row in enumerate(bounds):
        lo,hi,depth_rank,flags=map(int,row)
        priority=flags&3
        if not priority:
            continue
        if priority>2 or depth_rank>>29:
            raise ValueError(f"Invalid live bound at slot {slot}")
        x0,y0=bbox(lo)
        x1,y1=bbox(hi)
        depth=depth_rank&8191
        rank=(depth_rank>>13)&65535
        pool=priority-1
        for y in byrow:
            if y<max(y0,0) or y>min(y1,height-1):
                continue
            left,right=row_span(x0,y0,x1,y1,y,width,flags)
            for tile in byrow[y]:
                if not left<=tile%width<=right:
                    continue
                coverage[tile][pool]+=1
                nm,ns = map(int,raw[tile])
                limit=int(cap[tile])
                reserved=min(ns,1024,limit//2)
                km=min(nm,limit-reserved)
                ks=min(ns,limit-km,1024)
                denominator,quota=(nm,km) if not pool else (ns,ks)
                if denominator>quota:
                    d=min(denominator,65535)
                    keep=min(quota,d)
                    if keep==0 or rank*d>=keep*65536:
                        continue
                eligible[tile].append([(min(depth,8190)<<19)|slot,rank|(pool<<16)])
    return coverage,eligible

def load(path, spec, shape):
    bytes=(path/spec["file"]).read_bytes()
    if hashlib.sha256(bytes).hexdigest()!=spec["sha256"]:
        raise ValueError("Digest mismatch "+spec["file"])
    return np.frombuffer(bytes,dtype="<u4").reshape(shape)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    args=ap.parse_args()
    source=json.loads((args.capture/"manifest.json").read_text())
    results=[]
    for sample in source["captures"]:
        if sample["kind"]!="observed":
            continue
        width,height,slots=(sample["layout"][k] for k in ("width","height","activeSlots"))
        count=width*height
        bounds=load(args.capture,sample["bounds"],(slots,4))
        metadata=load(args.capture,sample["metadata"],(5*count,))
        survivors=load(args.capture,sample["survivors"],(-1,))
        observed={item["tile"]:item["records"] for item in sample["tiles"]}
        cov,eligible=walk_pressure(bounds,metadata,width,height,observed)
        for t,records in observed.items():
            start,size=map(int,survivors[2*t:2*t+2])
            held=set(map(int,survivors[start:start+size]))
            expected=set(map(tuple,eligible[t]))
            found=set(map(tuple,records))
            cpu_only=expected-found
            gpu_only=found-expected
            results.append({
                "sample":sample["tag"],"tile":t,
                "counts_expected":cov[t],"counts_observed":metadata[2*t:2*t+2].tolist(),
                "eligible_expected":len(expected),"eligible_native":len(found),
                "cursor":int(metadata[3*count+t]),"retained":size,
                "cpu_only":[list(row) for row in sorted(cpu_only)],
                "gpu_only":[list(row) for row in sorted(gpu_only)],
                "missing_survivors":sorted(held-{row[0] for row in found}),
            })
    if not results:
        raise ValueError("No pressure tiles observed")
    exact=all(r["counts_expected"]==r["counts_observed"] and
        r["eligible_expected"]==r["eligible_native"]==r["cursor"] and
        not (r["cpu_only"] or r["gpu_only"] or r["missing_survivors"]) for r in results)
    print(json.dumps({"exact":exact,"tiles":results},indent=2))
    if not exact:
        raise SystemExit(2)

if __name__=="__main__":
    main()
