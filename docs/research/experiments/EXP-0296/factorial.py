"""Exact controlled 2×2 diagnosis of the spatial carrier and output transport."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from annular import geometry, prevent, contrast

ROOT=Path(__file__).parent
MODES=("off","dust-only","emitters","combined")
PAIR={"off":"restore","dust-only":"dust-only-repeat","emitters":"emitters-repeat","combined":"combined-repeat"}
BANDS=("F814W","F657N","F555W")
MEMBERS={"raster":("file","rasterSha256"),"emission":("emissionFile","emissionHash"),
    "transmission":("transmissionFile","transmissionHash")}

def records(root):
    source=json.loads((root/"result.json").read_text())
    if not source.get("runnerComplete") or source.get("fatal") or source["errors"]:
        raise ValueError("Incomplete or failed native run")
    return source,{s["tag"]:s for s in source["frames"]}

def read(root,sample,kind,size):
    file,digest=MEMBERS[kind]
    original=(root/sample[file]).read_bytes()
    if sha256(original).hexdigest()!=sample[digest]:
        raise ValueError("Byte hash mismatch "+sample[file])
    a=np.frombuffer(original,dtype="<f4")
    view=a.reshape(3,size,size) if kind=="raster" else a.reshape(size,size,4).transpose(2,0,1)
    if not np.isfinite(view).all():
        raise ValueError("Nonfinite native raster/readback "+sample[file])
    return view

def contrast_windows(profile, r, collar, centers, mid, outer):
    q=lambda z:np.interp(np.asarray(z),r,profile)
    central=q(collar+np.array([-1,0,1])).mean()-.5*(q([4,5,6]).mean()+q([11,12,13]).mean())
    return {"central_collar":float(central),"first_midpoint":contrast(profile,mid,r),
            "outer_179p72":contrast(profile,outer,r),
            "rings":[contrast(profile,x,r) for x in centers]}

def effects(arms):
    if set(arms)!=set(MODES): raise ValueError("Expected four factorial states")
    values={k:np.asarray(v,dtype=float) for k,v in arms.items()}
    a,d,e,b=(values[k] for k in MODES)
    return {"legacy":a.tolist(),"dust_only":d.tolist(),"emitters_only":e.tolist(),"combined":b.tolist(),
            "dust_at_legacy_emitters":(d-a).tolist(),"emitters_at_legacy_dust":(e-a).tolist(),
            "emitters_at_relocated_dust":(b-d).tolist(),"dust_at_relocated_emitters":(b-e).tolist(),
            "interaction":(b-d-e+a).tolist()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    ap.add_argument("prior0294",type=Path)
    args=ap.parse_args()
    src,shots=records(args.capture)
    old_src,prior=records(args.prior0294)
    n=src["size"]
    assert n==old_src["size"]==448 and src["bands"]==old_src["bands"]
    assert set(shots)==set(MODES)|set(PAIR.values()) and len(src["frames"])==8
    g=json.loads((ROOT/"evidence/annular-layout.json").read_text())
    prior_anal=json.loads((ROOT/"evidence/annular-results.json").read_text())
    masks={a:sorted(set(shots[a]["pressure"])|set(shots[b]["pressure"])) for a,b in PAIR.items()}
    excludes=sorted(set(prior_anal["excluded_pressure_union"]).union(*(set(v) for v in masks.values())))
    common=np.full((n,n),True)
    prevent(common,excludes)
    arrays={mode:{kind:read(args.capture,shots[mode],kind,n) for kind in MEMBERS} for mode in MODES}
    checks={}
    for a,b in PAIR.items():
        m=np.full((n,n),True)
        prevent(m,masks[a])
        checks[a]={"pressure_union":masks[a],
            "census_exact":shots[a]["metaHash"]==shots[b]["metaHash"],
            "weights_exact":shots[a]["weightsHash"]==shots[b]["weightsHash"],
            "exact_outside_union":{kind:bool(np.array_equal(arrays[a][kind][:,m],read(args.capture,shots[b],kind,n)[:,m]))
                                   for kind in MEMBERS}}
    old_match={}
    for a in ("off","dust-only","combined"):
        old=prior[a]
        assert all(shots[a][k]==old[k] for k in ("macroHash","residualHash","baseHash","obsHash","lutHash","metaHash"))
        old_match[a]=bool(np.array_equal(arrays[a]["raster"][:,common],read(args.prior0294,old,"raster",n)[:,common]))
    r0,theta,_,keep=geometry(g,common)
    original=np.full((n,n),True)
    prevent(original,[41,71,713])
    _,_,_,old_keep=geometry(g,original)
    assert not np.any(keep & ~old_keep)
    sectors={i:np.flatnonzero((theta*8/(2*np.pi)).astype(int)==i) for i in range(8)}
    sectors={i:ix for i,ix in sectors.items() if len(ix)>=12}
    if len(theta)<230 or len(sectors)<5:
        raise ValueError("Frozen support is absent")
    r=np.arange(4.,225)
    rotation=np.array(g["rotation"]).reshape(3,3)[:2]
    axes=np.array([g["gals"][0]["e1"],g["gals"][0]["e2"]]).T
    direction=np.column_stack([np.cos(theta),np.sin(theta)])@(rotation@axes).T
    p=np.array(g["screen_core"])[None,None,:]+r[:,None,None]*direction[None,:,:]
    valid=map_coordinates(common.astype(float),[p[:,:,1],p[:,:,0]],order=1,cval=0.)>.99999
    collar_valid=bool(np.all(valid[:12]))
    assert np.all(valid[12:])
    centers=np.array(g["radii_eq_px"])[1:9]
    collar=g["radii_eq_px"][0]
    mid=float((centers[0]+centers[1])*.5)
    outer=centers[6]
    spread={"raster":list(BANDS),"emission":list(BANDS)+["accumulated_tau_V"],
            "transmission":list(BANDS)+["overdraw"]}
    report={}
    for kind,channels in spread.items():
        report[kind]={}
        for idx,band in enumerate(channels):
            all_profiles={}
            use_raw=idx==3
            legacy=arrays["off"][kind][idx]
            pos=legacy[legacy>0]
            floor=max(np.median(pos)*1e-6,1e-30) if len(pos) else 1e-30
            for arm in MODES:
                sample=map_coordinates(arrays[arm][kind][idx],[p[:,:,1],p[:,:,0]],order=1,cval=0.).astype(float)
                data=sample if use_raw else np.log(np.maximum(sample,floor))
                all_profiles[arm]={}
                for key,j in [("all",np.arange(len(theta))),*((str(i),ix) for i,ix in sectors.items())]:
                    all_profiles[arm][key]=contrast_windows(np.median(data[:,j],axis=1),r,collar,centers,mid,outer)
            cells={}
            for key in all_profiles["off"]:
                cells[key]={w:effects({arm:metrics[key][w] for arm,metrics in all_profiles.items()})
                            for w in all_profiles["off"][key] if collar_valid or w!="central_collar"}
            report[kind][band]=cells
    signatures={
        "emitter_tau_exact_to_off":np.array_equal(arrays["emitters"]["emission"][3,common],
                     arrays["off"]["emission"][3,common]),
        "emitter_T_exact_to_off":np.array_equal(arrays["emitters"]["transmission"][:3,common],
                     arrays["off"]["transmission"][:3,common]),
        "combined_tau_exact_to_dust":np.array_equal(arrays["combined"]["emission"][3,common],
                     arrays["dust-only"]["emission"][3,common]),
        "combined_T_exact_to_dust":np.array_equal(arrays["combined"]["transmission"][:3,common],
                     arrays["dust-only"]["transmission"][:3,common]),
    }
    flux={arm:arrays[arm]["raster"][:,common].sum(axis=1,dtype=float) for arm in MODES}
    flux_relative_to_off=effects({arm:value/flux["off"] for arm,value in flux.items()})
    exact=all(row["census_exact"] and row["weights_exact"] and all(row["exact_outside_union"].values())
              for row in checks.values()) and all(old_match.values())
    print(json.dumps({"exact_repeat_and_archive_controls":exact,"repeats":checks,"archived_native_controls":old_match,
          "angular_support":int(len(theta)),"archive_angular_support":int(old_keep.sum()),"collar_support":collar_valid,
          "pressure_union":excludes,"windows_eq_px":{"collar":collar,"first_midpoint":mid,"outer":outer,"rings":centers.tolist()},
          "signatures":signatures,"flux_relative_to_off":flux_relative_to_off,"factorial":report},indent=2,allow_nan=False))

if __name__=="__main__":
    main()
