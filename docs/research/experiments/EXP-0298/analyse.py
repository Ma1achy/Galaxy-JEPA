"""Fixed 404-azimuth 3× collar and annular controls, plus exact native repeats."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from texel import scale_texel_coordinate

ROOT=Path(__file__).parent
MODES=("off","dust-only","emitters","combined")
PAIRS={"off":"restore","dust-only":"dust-only-repeat","emitters":"emitters-repeat","combined":"combined-repeat"}
BANDS=("F814W","F657N","F555W")
MEMBERS={"raster":("file","rasterSha256"),"emission":("emissionFile","emissionHash"),
         "transmission":("transmissionFile","transmissionHash")}

def pressure_mask(n,tiles):
    result=np.ones((n,n),bool)
    for t in tiles:
        if not isinstance(t,int) or not 0<=t<(n//16)**2:
            raise ValueError("Invalid native pressure tile")
        y,x=divmod(t,n//16)
        result[y*16:(y+1)*16,x*16:(x+1)*16]=False
    return result

def strict_footprint(m,p):
    """Require every interpolation neighbor with nonzero weight to be valid."""
    lo=np.floor(p).astype(int)
    hi=np.ceil(p).astype(int)
    safe=(lo>=0).all(axis=-1)&(hi<np.array([m.shape[1],m.shape[0]])).all(axis=-1)
    out=np.zeros(safe.shape,dtype=bool)
    x0,y0=lo[safe].T
    x1,y1=hi[safe].T
    out[safe]=m[y0,x0]&m[y0,x1]&m[y1,x0]&m[y1,x1]
    return out

def frozen_geometry(base,plan):
    basis=np.array(base["rotation"]).reshape(3,3)[:2] @ np.array([base["gals"][0]["e1"],base["gals"][0]["e2"]]).T
    angles=np.linspace(0,2*np.pi,720,endpoint=False)
    ray=np.column_stack([np.cos(angles),np.sin(angles)])@basis.T
    center=np.array(base["screen_core"])
    r=np.arange(16.,225)
    original=center+r[:,None,None]*ray[None,:,:]
    old_mask=pressure_mask(448,[41,69,71,713])
    old=map_coordinates(old_mask.astype(float),[original[:,:,1],original[:,:,0]],order=1,cval=0.)>.99999
    old_cutoff=original[:,:,1]>=plan["y_cutoff_reference_texel_index"]
    used=(old&old_cutoff).all(axis=0)
    assert int(used.sum())==404
    K=plan["selection"]["subsampling_factor"]
    scaled=scale_texel_coordinate(original,K)
    assert np.array_equal(scaled[:,:,1]>=plan["y_cutoff_scaled_texel_index"],old_cutoff)
    theta=angles[used]
    groups={i:np.flatnonzero((theta*8/(2*np.pi)).astype(int)==i) for i in range(8)}
    sectors={str(k):indices for k,indices in groups.items() if len(indices)>=12}
    assert list(sectors)==["3","4","5","6","7"]
    c2=np.array(plan["projected_core_new"])
    collar=np.r_[plan["windows"]["collar_crest_px"],plan["windows"]["collar_shoulders_px"]]
    collar_points=c2+collar[:,None,None]*ray[None,used,:]
    return r,theta,sectors,scaled[:,used,:],collar_points

def symmetric_window(center):
    return center+np.r_[[-1.,0.,1.],np.arange(-9.,-4.),np.arange(5.,10.)]

def needed_rows(ref_r,at):
    splats=np.r_[np.floor(at), np.ceil(at)]
    bins=np.unique((splats-ref_r[0]).astype(int))
    if bins[0]<0 or bins[-1]>=len(ref_r):
        raise ValueError("Window beyond frozen radial grid")
    return bins

def sample(field,p):
    return map_coordinates(field,[p[:,:,1],p[:,:,0]],order=1,cval=np.nan).astype(float)

def contrast(values):
    middle=len(values[3:])//2
    return float(values[:3].mean()-.5*(values[3:3+middle].mean()+values[3+middle:].mean()))

def effects(arms):
    a,d,e,b=(arms[k] for k in MODES)
    return {"legacy":a,"dust_only":d,"emitters_only":e,"combined":b,
            "dust_at_legacy_emitters":d-a,"emitters_at_legacy_dust":e-a,
            "emitters_at_relocated_dust":b-d,"dust_at_relocated_emitters":b-e,
            "interaction":b-d-e+a}

def read_verified(root, record, file, digest):
    blob=(root/record[file]).read_bytes()
    if sha256(blob).hexdigest()!=record[digest]:
        raise ValueError("Byte hash mismatch "+record[file])
    return blob

def read_census(root, record, n, native_pairs):
    if n<16 or n%16:
        raise ValueError("Invalid 16-pixel census viewport")
    tiles=(n//16)**2
    words=np.frombuffer(read_verified(root,record,"censusFile","metaHash"),dtype="<u4")
    if len(words)!=5*tiles:
        raise ValueError("Unexpected census length "+record["censusFile"])
    raw=words[:2*tiles].reshape(-1,2).sum(axis=1,dtype=np.uint64)
    packed=words[2*tiles:3*tiles]
    cursors=words[3*tiles:4*tiles]
    offsets=words[4*tiles:].astype(np.uint64)
    capacity=packed&0x1fff
    if not np.array_equal(packed>>13,np.minimum(capacity,cursors)):
        raise ValueError("Unexpected packed cursor count "+record["censusFile"])
    if (np.any(raw>record["activeSlots"]) or np.any(cursors>raw) or
        np.any(capacity>4096) or np.any((capacity==0)&(cursors!=0)) or
        np.any(offsets+capacity>native_pairs) or np.any((offsets+capacity)[:-1]>offsets[1:])):
        raise ValueError("Invalid native census bounds "+record["censusFile"])
    pressure=np.flatnonzero(cursors>capacity).tolist()
    declared=record["pressure"]
    if (not isinstance(declared,list) or any(type(tile) is not int for tile in declared)
        or pressure!=declared):
        raise ValueError("Pressure mismatch against native census "+record["censusFile"])
    return words,pressure

def exact_words(a,b,mask):
    return bool(np.array_equal(a.view("<u4")[:,mask],b.view("<u4")[:,mask]))

def read(root,record,kind,n,crop):
    name,digest=MEMBERS[kind]
    a=np.frombuffer(read_verified(root,record,name,digest),dtype="<f4")
    if kind=="raster":
        view=a.reshape(3,n,n)
    else:
        if record["crop"]!=crop:
            raise ValueError("Unexpected fixed sideband crop "+record[name])
        view=a.reshape(crop["height"],crop["width"],4).transpose(2,0,1)
    if not np.isfinite(view).all(): raise ValueError("Nonfinite artifact "+record[name])
    return view

def gates(root,frames,n,crop,native_pairs):
    census={tag:read_census(root,row,n,native_pairs) for tag,row in frames.items()}
    mask_crop=np.s_[crop["y"]:crop["y"]+crop["height"],crop["x"]:crop["x"]+crop["width"]]
    checks={}
    for a,b in PAIRS.items():
        words_a,pressure_a=census[a]
        words_b,pressure_b=census[b]
        excluded=sorted(set(pressure_a)|set(pressure_b))
        mask=pressure_mask(n,excluded)
        row={"pressure_union":excluded,
             "producer_exact":all(frames[a][k]==frames[b][k] for k in
                                 ("macroHash","baseHash","residualHash","weightsHash","obsHash","lutHash")),
             "census_exact":bool(np.array_equal(words_a,words_b)),
             "exact_outside_pressure":{}}
        for kind in MEMBERS:
            m=mask if kind=="raster" else mask[mask_crop]
            row["exact_outside_pressure"][kind]=exact_words(
                read(root,frames[a],kind,n,crop),read(root,frames[b],kind,n,crop),m)
        checks[a]=row
    passed=all(row["producer_exact"] and row["census_exact"] and all(row["exact_outside_pressure"].values())
               for row in checks.values())
    return checks,passed

def window_metrics(fields,coords,sectors,band_count, radial=None, ref_window=None):
    pixels={}
    for arm in MODES:
        pixels[arm]=[sample(fields[arm][i],coords) for i in range(band_count)]
        if not np.isfinite(pixels[arm]).all(): raise ValueError("Invalid fixed sample in native readback")
    floors=[]
    for i in range(band_count):
        pos=pixels["off"][i][pixels["off"][i]>0]
        floors.append(float(max(np.median(pos)*1e-6,1e-30)) if len(pos) else 1e-30)
    out=[]
    for b,floor in enumerate(floors):
        by_sector={}
        for key,ids in {"all":np.arange(404),**sectors}.items():
            arms={}
            for arm in MODES:
                values=pixels[arm][b][:,ids]
                if b<3: values=np.log(np.maximum(values,floor))
                med=np.median(values,axis=1)
                if radial is not None: med=np.interp(ref_window,radial,med)
                arms[arm]=contrast(med)
            by_sector[key]=effects(arms)
        out.append({"quantity":"median_log_contrast" if b<3 else "median_linear_contrast",
                    "floor":floor,"sectors":by_sector})
    return out

def measurement_status(repeat_exact, collar_supported):
    if not repeat_exact:
        return "blocked",2
    if not collar_supported:
        return "collar_unsupported",3
    return "measured",0

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    args=ap.parse_args()
    src=json.loads((args.capture/"result.json").read_text())
    base=json.loads((ROOT/"layout-448.json").read_text())
    plan=json.loads((ROOT/"prospective.json").read_text())
    if not src.get("runnerComplete") or src.get("fatal") or src.get("errors"):
        print(json.dumps({"status":"blocked","fatal":src.get("fatal"),"errors":src.get("errors",[])}))
        return 2
    if not src.get("adapterCaps",{}).get("supported"):
        raise ValueError("Missing actual native device preflight")
    n=src["size"]
    assert n==plan["selection"]["detector_size"]
    assert len(src["frames"])==8
    frames={s["tag"]:s for s in src["frames"]}
    assert set(frames)==set(MODES)|set(PAIRS.values())
    crop=plan["fixed_crop_for_collar_sidebands"]
    checks,valid=gates(args.capture,frames,n,crop,src["adapterCaps"]["nativePairs"])
    tiles=sorted(set().union(*(set(row["pressure_union"]) for row in checks.values())))
    all_mask=pressure_mask(n,tiles)
    r,theta,sectors,p,collar=frozen_geometry(base,plan)
    collar_valid=strict_footprint(all_mask,collar)
    plane_valid=strict_footprint(all_mask,p)
    status,exit_code=measurement_status(valid,bool(collar_valid.all()))
    atlas={"status":status,"exact_repeat_controls":valid,
        "fixed_rays":len(theta),"sectors":{k:len(v) for k,v in sectors.items()},
        "same_mask_pressure_tiles":tiles,"pairs":checks,"windows":{}}
    # Record coverage before evaluating any photometry, with no fitted substitution.
    windows=[("first_midpoint",(base["radii_eq_px"][1]+base["radii_eq_px"][2])*.5),
             ("outer_179p72",base["radii_eq_px"][7])]
    windows += [(f"ring_{i+1}",c) for i,c in enumerate(base["radii_eq_px"][1:9])]
    requested={}
    for name,center in windows:
        sample_grid=symmetric_window(center)
        i=needed_rows(r,sample_grid)
        safe=plane_valid[i]
        atlas["windows"][name]={"covered":bool(safe.all()),"unsupported_samples":int((~safe).sum())}
        requested[name]=(sample_grid,i)
    atlas["windows"]["central_collar"]={"covered":bool(collar_valid.all()),
        "unsupported_samples":int((~collar_valid).sum()),"supported_full_collars":int(collar_valid.all(axis=0).sum())}
    if valid:
        raster={a:read(args.capture,frames[a],"raster",n,crop) for a in MODES}
        for name,(window,i) in requested.items():
            if atlas["windows"][name]["covered"]:
                atlas["windows"][name]["raster"]=window_metrics(raster,p[i],sectors,len(BANDS),r[i],window)
        if collar_valid.all():
            m=atlas["windows"]["central_collar"]
            m["raster"]=window_metrics(raster,collar,sectors,3)
            local=collar-np.array([crop["x"],crop["y"]])
            assert strict_footprint(np.ones((crop["height"],crop["width"]),bool),local).all()
            for kind in ("emission","transmission"):
                target={a:read(args.capture,frames[a],kind,n,crop) for a in MODES}
                m[kind]=window_metrics(target,local,sectors,4)
    print(json.dumps(atlas,indent=2,allow_nan=False))
    return exit_code

if __name__=="__main__":
    raise SystemExit(main())
