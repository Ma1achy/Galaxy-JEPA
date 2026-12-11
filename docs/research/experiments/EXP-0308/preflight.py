"""Size the EXP-0308 detached contribution witness using existing native data."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy

import numpy as np

PAIRS = {"off": "restore", "dust-only": "dust-only-repeat",
         "emitters": "emitters-repeat", "combined": "combined-repeat"}
STATE = ("time","macroHash","residualHash","baseHash","lutHash","weightsHash","obs",
         "params","budget","macroCount","baseCount","activeSlots")
ARENA_WORDS = 33554432
BANDS = ["hst.acs.f814w","hst.wfc3.f657n","hst.wfc3.f555w"]


def require(test,message):
    if not test:
        raise ValueError(message)


def read(root, name, digest, shape=None):
    if Path(name).name != name:
        raise ValueError("Artifact name must be a local filename")
    raw = (root/name).read_bytes()
    require(sha256(raw).hexdigest()==digest, f"Digest differs: {root/name}")
    a = np.frombuffer(raw,dtype="<u4")
    return a.reshape(shape) if shape else a


def census(w,size,slots):
    n = (size//16)**2
    multi,single = w[:2*n].reshape(n,2).T.astype(np.uint64)
    cap,kept = (w[2*n:3*n]&8191).astype(np.uint64),w[2*n:3*n]>>13
    cursor,offset = w[3*n:4*n],w[4*n:].astype(np.uint64)
    require(np.array_equal(kept,np.minimum(cap,cursor)), "Packed retained counts disagree")
    require(bool(np.all((cursor<=multi+single)&(multi+single<=slots)&(cap<=4096))), "Census exceeds bounds")
    require(bool(np.all((cap!=0)|(cursor==0))), "Zero-cap tile has visits")
    require(bool(offset[0]==0 and np.all(offset[:-1]+cap[:-1]<=offset[1:]) and
                 offset[-1]+cap[-1]<=ARENA_WORDS), "Packed arena range exceeds allocation")
    reserve = np.minimum(single,np.minimum(np.right_shift(cap,1),1024))
    kept_multi = np.minimum(multi,cap-reserve)
    kept_single = np.minimum(single,np.minimum(cap-kept_multi,1024))
    return {"length":n,"multi":multi,"single":single,"cap":cap,"kept":kept,"cursor":cursor,
            "offset":offset,"pressure":np.flatnonzero(cursor>cap).tolist(),
            "thinning":np.flatnonzero((kept_multi<multi)|(kept_single<single)).tolist()}


def archive(root,size):
    manifest = json.loads((root/"result.json").read_text())
    require(manifest["runnerComplete"] and not manifest["errors"] and manifest["size"]==size, "Invalid native capture")
    require(manifest["bands"]==BANDS, "Unexpected spectral band order")
    frames = {f["tag"]:f for f in manifest["frames"]}
    require(set(frames)==set(PAIRS)|set(PAIRS.values()) and len(manifest["frames"])==8,"Unexpected native frame inventory")
    bins={}
    for tag,f in frames.items():
        slots=f["activeSlots"]
        require(slots==72331,"Active slot layout changed")
        t = read(root,f["censusFile"],f["metaHash"],(5*(size//16)**2,))
        c = census(t,size,slots)
        require(c["pressure"]==f["pressure"],f"Declared pressure differs for {tag} at {size}")
        bins[tag]=(t,c)
    for arm,repeat in PAIRS.items():
        a,b=frames[arm],frames[repeat]
        require(all(a[k]==b[k] for k in (*STATE, "obsHash","camera")),
                f"Repeat state differs for {arm} at {size}")
        require(np.array_equal(bins[arm][0],bins[repeat][0]), f"Repeat census differs for {arm} at {size}")
    return frames,bins


def selected_rays(layout):
    core = np.asarray(layout["screen_core"])
    m = np.asarray(layout["rotation"]).reshape(3,3)[:2]
    a = np.array([layout["gals"][0]["e1"],layout["gals"][0]["e2"]]).T
    theta_i = (408,509,609)
    theta = 2*np.pi*np.asarray(theta_i)/720
    direction = np.column_stack([np.cos(theta),np.sin(theta)]) @ (m@a).T
    raw = layout["radii_eq_px"]
    labels = ("first_ring", "first_midpoint", "seventh_ring")
    radii = [raw[1],.5*(raw[1]+raw[2]),raw[7]]
    output=[]
    for label,r in zip(labels,radii):
        for angle,p in zip(theta_i, np.rint(core+r*direction).astype(int)):
            output.append({"region":label,"theta_index":angle,"radius_eq_coarse_px":r,"low_xy":p.tolist()})
    x,y=np.rint(core).astype(int)
    for dx in (-4,0,4):
        output.append({"region":"collar_side","core_column_offset":dx,"low_xy":[int(x+dx),int(y+12)]})
    require(len({tuple(t["low_xy"]) for t in output})==12,"Duplicate coarse ray")
    return output


def resolve_ray(x,y,size,c):
    require(0<=x<size and 0<=y<size,"Ray lies outside its fixed viewport")
    t=(y//16)*(size//16)+x//16
    return {"xy":[x,y],"tile":t, **{k:int(c[k][t]) for k in ("offset","kept","cursor","cap","multi","single")}}


def size_entries(rays):
    tiles={}
    offset=0
    for r in rays:
        r["trace_row_first"]=offset
        offset += r["kept"]
        tiles.setdefault(r["tile"],r)
    total_tile_slots = sum(r["kept"] for r in tiles.values())
    spans=[{"tile":t,"start_word":r["offset"],"retained_words":r["kept"]} for t,r in sorted(tiles.items())]
    return {"rays":len(rays),"tiles":len(tiles),"spans":spans,
            "largest_ray_retained":max([r["kept"] for r in rays],default=0),
            "trace_rows":offset,"trace_bytes_64":offset*64,
            "fully_executed_workgroup_entry_lane_upper_bound":total_tile_slots*256,
            "sorted_retained_word_copy_bytes":total_tile_slots*4,
            "pair_of_terminal_vec4s_bytes":len(rays)*32,
            "worst_projected_copies_by_unique_slot_upper_bound_bytes":total_tile_slots*80,
            "worst_packed_geometry_copies_by_unique_slot_upper_bound_bytes":total_tile_slots*16}


def archive_0269(observer_path, existing_census, off, tiles, oracle):
    table=json.loads((observer_path/"manifest.json").read_text())["captures"]
    require(len(table)==1,"Unknown EXP-0269 archive")
    f=table[0]
    require(f["exactNoWrite"] and f["nativeBefore"]==f["nativeAfter"],"EXP-0269 no-write gate failed")
    require(all(f[k]==off[k] for k in ("macroHash","residualHash")),"EXP-0269 source hashes differ")
    layout=f["layout"]
    require((layout["width"],layout["height"],layout["activeSlots"],layout["nativePairs"])==
            (28,28,72331,ARENA_WORDS),"EXP-0269 layout differs")
    def load(field,*shape):
        spec=f[field]
        a=read(observer_path,spec["file"],spec["sha256"],shape)
        require(a.nbytes==spec["bytes"],f"Size differs in EXP-0269 {field}")
        return a
    t=load("metadata",5*28*28)
    require(np.array_equal(t,existing_census),"Archived coarse census differs")
    packed=load("survivors",-1)
    bounds=load("bounds",72331,4)
    prerequisite=runpy.run_path(str(oracle))["walk_pressure"]
    covered,eligible=prerequisite(bounds,t,28,28,tiles)
    result={}
    unique=set()
    for tile in tiles:
        first,count=map(int,packed[2*tile:2*tile+2])
        w=packed[first:first+count]
        expect=sorted(item[0] for item in eligible[tile])
        require(covered[tile]==t[2*tile:2*tile+2].tolist() and count==len(expect),"EXP-0269 CPU census differs")
        require(np.array_equal(w,expect) and len(w)==len(set(w)),"EXP-0269 selected ordered words differ")
        unique.update(int(word&0x7ffff) for word in w)
        result[tile]={"retained":len(w),"sorted_u32_sha256":sha256(w.tobytes()).hexdigest()}
    return {"archived_preflight_census_sha256":f["metadata"]["sha256"],
            "native_bounds_sha256":f["bounds"]["sha256"],"archived_selected_tiles":result,
            "distinct_slots":len(unique),"unverified_cross_experiment_base_hash":"EXP-0269 manifest does not directly record baseHash"}


def archived_sidebands(root,f,size):
    crop=f.get("crop",{"x":0,"y":0,"width":size,"height":size})
    pair=[]
    for stem in ("emission","transmission"):
        a=read(root,f[stem+"File"],f[stem+"Hash"],(crop["height"],crop["width"],4))
        require(bool(np.all(np.isfinite(a.view("<f4")))),"Invalid archived transport values")
        pair.append(a)
    return crop,pair


def sideband(cached,r):
    x,y=r["xy"]
    crop,pair=cached
    i,j=x-crop["x"],y-crop["y"]
    if 0<=i<crop["width"] and 0<=j<crop["height"]:
        return {"emission_tau_u32":pair[0][j,i].tolist(),"transmission_overdraw_u32":pair[1][j,i].tolist()}
    return None


def run(args):
    frames, bins = {}, {}
    for size, root in ((448,args.low),(1344,args.fine)):
        frames[size],bins[size]=archive(root,size)
    for arm in PAIRS:
        a,b=frames[448][arm],frames[1344][arm]
        require(all(a[k]==b[k] for k in STATE), f"{arm} cross-scale producer differs")
        require({**a["camera"],"width":1344,"height":1344}==b["camera"],f"{arm} camera pose differs")
    thinning={size:sorted({tile for _,c in group.values() for key in ["pressure","thinning"] for tile in c[key]})
              for size,group in bins.items()}
    support={}
    exports={}
    for size,root in ((448,args.low),(1344,args.fine)):
        frame=frames[size]["off"]
        support[size]=archived_sidebands(root,frame,size)
        exports[size]=read(root,frame["file"],frame["rasterSha256"],(3,size,size))
    rays=selected_rays(json.loads(args.layout.read_text()))
    for r in rays:
        x,y=r["low_xy"]
        low=resolve_ray(x,y,448,bins[448]["off"][1])
        fine=[resolve_ray(3*x+i,3*y+j,1344,bins[1344]["off"][1]) for j in range(3) for i in range(3)]
        r["low"],r["fine"]=low,fine
        r["strict_common_supported"]=low["tile"] not in thinning[448] and all(f["tile"] not in thinning[1344] for f in fine)
        for size,block in ((448,[low]),(1344,fine)):
            for ray in block:
                ray["archive_raw_terminal"]=sideband(support[size],ray)
                px,py=ray["xy"]
                rgba=ray["archive_raw_terminal"]
                words=exports[size][:,py,px]
                ray["archive_linear_export_u32"]=words.tolist()
                if rgba is not None:
                    stock=np.asarray(rgba["emission_tau_u32"],dtype="<u4")[:3].view("<f4")
                    s=np.float32(256./size)
                    out=np.maximum(stock,np.float32(0))*(s*s)
                    require(np.array_equal(out.view("<u4"),words),"Archived export differs from its native terminal")
    trace={size:[p for q in rays if q["strict_common_supported"] for p in ([q["low"]] if size==448 else q["fine"])]
           for size in (448,1344)}
    report={size:size_entries(tr) for size,tr in trace.items()}
    assigned={}
    for q in rays:
        if q["strict_common_supported"]:
            assigned.setdefault(q["region"],[]).append(q)
    totals={}
    for key, subset in assigned.items():
        def rgb(rays):
            vals=[x["archive_linear_export_u32"] for x in rays]
            return np.array(vals,dtype="<u4").view("<f4").sum(axis=0,dtype=np.float64)
        low=rgb([x["low"] for x in subset])
        fine=rgb([r for x in subset for r in x["fine"]])
        totals[key]={"coarse":low.tolist(),"fine":fine.tolist(),"fine_vs_coarse":((fine-low)/low).tolist()}
    old=archive_0269(args.observer,bins[448]["off"][0],frames[448]["off"],
                     [span["tile"] for span in report[448]["spans"]],args.oracle)
    labels={
        size:{key:frames[size]["off"][key] for key in ("macroHash","residualHash","baseHash","weightsHash",
                                                       "lutHash","obsHash","metaHash","rasterSha256")}
        for size in (448,1344)}
    return {"cohort":rays,"off_manifests":labels,"strict_tile_exclusions_by_resolution":thinning,
            "bounds_by_resolution":report,"archived_off_low_selected_words":old,
            "cohort_only_archived_summed_export":totals,
            "guard_scope":"Sizes derived from exact archived census. Fine retained word identity requires native observation."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("low","fine","layout","observer","oracle"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    r=run(a)
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
