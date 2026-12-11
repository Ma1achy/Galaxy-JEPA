"""Exact controlled 2×2 diagnosis of the spatial carrier and output transport."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import map_coordinates

from annular import geometry, prevent, contrast

ROOT=Path(__file__).parent
MODES=("off","macro-only","camera-only","emitters")
PAIR={"off":"restore","macro-only":"macro-only-repeat","camera-only":"camera-only-repeat","emitters":"emitters-repeat"}
BANDS=("F814W","F657N","F555W")
MEMBERS={"raster":("file","rasterSha256"),"emission":("emissionFile","emissionHash"),
    "transmission":("transmissionFile","transmissionHash")}

def records(root):
    source=json.loads((root/"result.json").read_text())
    if not source.get("runnerComplete") or source.get("fatal") or source["errors"]:
        raise ValueError("Incomplete or failed native run")
    return source,{s["tag"]:s for s in source["frames"]}

def read_verified(root, sample, file, digest):
    original=(root/sample[file]).read_bytes()
    if sha256(original).hexdigest()!=sample[digest]:
        raise ValueError("Byte hash mismatch "+sample[file])
    return original


def census(root, sample, size):
    if size<16 or size%16:
        raise ValueError("Invalid 16-pixel census viewport")
    tiles=(size//16)**2
    words=np.frombuffer(read_verified(root,sample,"censusFile","metaHash"),dtype="<u4")
    if len(words)!=5*tiles:
        raise ValueError("Unexpected census length "+sample["censusFile"])
    packed=words[2*tiles:3*tiles]
    cursors=words[3*tiles:4*tiles]
    capacity=packed&0x1fff
    if not np.array_equal(packed>>13,np.minimum(capacity,cursors)):
        raise ValueError("Unexpected packed cursor count "+sample["censusFile"])
    pressure=np.flatnonzero(cursors>capacity).tolist()
    if pressure!=sample["pressure"]:
        raise ValueError("Pressure mismatch against native census "+sample["censusFile"])
    return words,pressure


def exact_words(a, b, mask):
    return bool(np.array_equal(a.view("<u4")[:,mask],b.view("<u4")[:,mask]))


def read(root,sample,kind,size):
    file,digest=MEMBERS[kind]
    original=read_verified(root,sample,file,digest)
    a=np.frombuffer(original,dtype="<f4")
    view=a.reshape(3,size,size) if kind=="raster" else a.reshape(size,size,4).transpose(2,0,1)
    if not np.isfinite(view).all():
        raise ValueError("Nonfinite native raster/readback "+sample[file])
    return view

def contrast_windows(profile, r, centers, mid, outer):
    def outer_level(shifts):
        return float(np.interp(outer + np.asarray(shifts), r, profile).mean())
    return {"first_midpoint":contrast(profile,mid,r),
            "outer_179p72":contrast(profile,outer,r),
            "outer_center_level":outer_level([-1,0,1]),
            "outer_shoulder_level":outer_level([-9,-8,-7,-6,-5,5,6,7,8,9]),
            "rings":[contrast(profile,x,r) for x in centers]}

def effects(arms):
    if set(arms)!=set(MODES): raise ValueError("Expected four factorial states")
    a,m,c,b=(np.asarray(arms[k],dtype=float) for k in MODES)
    return {"legacy":a.tolist(),"macro_only":m.tolist(),"camera_only":c.tolist(),"together":b.tolist(),
            "macro_at_legacy_camera":(m-a).tolist(),"camera_at_legacy_macro":(c-a).tolist(),
            "macro_at_relocated_camera":(b-c).tolist(),"camera_at_relocated_macro":(b-m).tolist(),
            "interaction":(b-m-c+a).tolist()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    ap.add_argument("prior0296",type=Path)
    args=ap.parse_args()
    src,shots=records(args.capture)
    prior_receipt=(args.prior0296/"result.json").read_bytes()
    if prior_receipt!=(ROOT/"evidence/exp0296-native-result.json").read_bytes():
        raise ValueError("Prior native receipt differs from pinned EXP-0296")
    old_src,prior=records(args.prior0296)
    n=src["size"]
    assert n==old_src["size"]==448 and src["bands"]==old_src["bands"]
    assert set(shots)==set(MODES)|set(PAIR.values()) and len(src["frames"])==8
    g=json.loads((ROOT/"evidence/annular-layout.json").read_text())
    prior_anal=json.loads((ROOT/"evidence/factorial-results.json").read_text())
    native={tag:census(args.capture,frame,n) for tag,frame in shots.items()}
    historical={tag:census(args.prior0296,frame,n) for tag,frame in prior.items()}
    masks={a:sorted(set(native[a][1])|set(native[b][1])) for a,b in PAIR.items()}
    historical_union=sorted({41,71,713}.union(*(set(p) for _,p in historical.values())))
    if historical_union!=prior_anal["pressure_union"]:
        raise ValueError("Rebuilt pressure mask disagrees with pinned EXP-0296 analysis")
    excludes=sorted(set(historical_union).union(*(set(v) for v in masks.values())))
    common=np.full((n,n),True)
    prevent(common,excludes)
    arrays={mode:{kind:read(args.capture,shots[mode],kind,n) for kind in MEMBERS} for mode in MODES}
    checks={}
    for a,b in PAIR.items():
        m=np.full((n,n),True)
        prevent(m,masks[a])
        checks[a]={"pressure_union":masks[a],
            "census_exact":bool(np.array_equal(native[a][0],native[b][0])),
            "weights_exact":shots[a]["weightsHash"]==shots[b]["weightsHash"],
            "exact_outside_union":{kind:exact_words(arrays[a][kind],read(args.capture,shots[b],kind,n),m)
                                   for kind in MEMBERS}}
    old_match={}
    for a in ("off","emitters"):
        old=prior[a]
        assert all(shots[a][k]==old[k] for k in
            ("macroHash","residualHash","baseHash","obsHash","lutHash","metaHash","weightsHash"))
        if not np.array_equal(native[a][0],historical[a][0]):
            raise ValueError("Current census differs from pinned EXP-0296 "+a)
        old_match[a]={kind:exact_words(arrays[a][kind],read(args.prior0296,old,kind,n),common)
                      for kind in MEMBERS}
    r,theta,p,keep=geometry(g,common)
    original=np.full((n,n),True)
    prevent(original,[41,71,713])
    _,_,_,old_keep=geometry(g,original)
    assert not np.any(keep & ~old_keep)
    sectors={i:np.flatnonzero((theta*8/(2*np.pi)).astype(int)==i) for i in range(8)}
    sectors={i:ix for i,ix in sectors.items() if len(ix)>=12}
    if len(theta)<230 or len(sectors)<5:
        raise ValueError("Frozen support is absent")
    centers=np.array(g["radii_eq_px"])[1:9]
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
                    all_profiles[arm][key]=contrast_windows(np.median(data[:,j],axis=1),r,centers,mid,outer)
            cells={}
            for key in all_profiles["off"]:
                cells[key]={w:effects({arm:metrics[key][w] for arm,metrics in all_profiles.items()})
                            for w in all_profiles["off"][key] }
            report[kind][band]=cells
    signatures={}
    for a,b in (("off","macro-only"),("off","camera-only"),("camera-only","emitters"),("macro-only","emitters")):
        signatures[a+"__"+b]={}
        for field,kind,idx in (("tau_V","emission",[3]),("T_rgb","transmission",[0,1,2])):
            delta=arrays[b][kind][idx]-arrays[a][kind][idx]
            fixed=np.stack([map_coordinates(row,[p[:,:,1],p[:,:,0]],order=1,cval=0.) for row in delta])
            signatures[a+"__"+b][field]={
                "changed_pixels_outside_pressure":int(np.count_nonzero(np.any(delta[:,common]!=0,axis=0))),
                "annular_sample_nonzero_counts":np.count_nonzero(fixed,axis=(1,2)).tolist(),
                "annular_max_abs":np.max(np.abs(fixed),axis=(1,2)).tolist()}
    area_scale=(256/n)**2
    reconstructed={}
    for arm in MODES:
        observed=arrays[arm]["raster"][:,common].astype(float)
        expected=np.maximum(arrays[arm]["emission"][:3,common].astype(float),0)*area_scale
        reconstructed[arm]=(np.abs(observed-expected).sum(axis=1)/
                            np.maximum(np.abs(observed).sum(axis=1),1e-30)).tolist()
    flux={arm:arrays[arm]["raster"][:,common].sum(axis=1,dtype=float) for arm in MODES}
    flux_relative_to_off=effects({arm:value/flux["off"] for arm,value in flux.items()})
    exact=all(row["census_exact"] and row["weights_exact"] and all(row["exact_outside_union"].values())
              for row in checks.values()) and all(all(row.values()) for row in old_match.values())
    print(json.dumps({"exact_repeat_and_archive_controls":exact,"repeats":checks,"archived_native_controls":old_match,
          "angular_support":int(len(theta)),"archive_angular_support":int(old_keep.sum()),"sector_support":{i:len(ix) for i,ix in sectors.items()},
          "pressure_union":excludes,"archived_pressure_union":historical_union,"windows_eq_px":{"first_midpoint":mid,"outer":outer,"rings":centers.tolist()},
          "signatures":signatures,"raster_from_foreground_relative_l1":reconstructed,
          "flux_relative_to_off":flux_relative_to_off,"factorial":report},indent=2,allow_nan=False))
    return 0 if exact else 1

if __name__=="__main__":
    sys.exit(main())
