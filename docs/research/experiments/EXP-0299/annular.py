"""Fixed EXP-0291 geometry and repeated native A/A for the gas sheet replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d,map_coordinates

ROOT=Path(__file__).parent
NAMES=["F814W","F657N","F555W"]
PAIRS=[("off","restore"),("combined","combined-repeat"),("dust-only","dust-only-repeat"),("active-off","active-on")]

def prevent(mask,tiles):
    size=mask.shape[0]
    for t in tiles:
        x,y=(t%(size//16))*16,(t//(size//16))*16
        mask[y:y+16,x:x+16]=False

def full_bilinear_support(mask, pixels):
    height,width=mask.shape
    xy=np.floor(pixels).astype(np.intp)
    x,y=xy[...,0],xy[...,1]
    bounded=(x>=0)&(x+1<width)&(y>=0)&(y+1<height)
    x=np.clip(x,0,width-2)
    y=np.clip(y,0,height-2)
    return bounded & mask[y,x] & mask[y,x+1] & mask[y+1,x] & mask[y+1,x+1]


def geometry(g,mask):
    r=np.arange(16.,225)
    theta=np.linspace(0,2*np.pi,720,endpoint=False)
    R=np.array(g["rotation"]).reshape(3,3)[:2]
    axes=np.array([g["gals"][0]["e1"],g["gals"][0]["e2"]]).T
    offsets=(np.column_stack([np.cos(theta),np.sin(theta)])@(R@axes).T)
    pixels=np.array(g["screen_core"])[None,None,:]+r[:,None,None]*offsets[None,:,:]
    use=full_bilinear_support(mask,pixels)
    use &= (pixels[:,:,1]>=164)
    keep=use.all(axis=0)
    return r,theta[keep],pixels[:,keep,:],keep

def contrast(curve,loc,r):
    v=lambda x:np.interp(loc+np.array(x),r,curve)
    return float(v([-1,0,1]).mean()-.5*(v(range(-9,-4)).mean()+v(range(5,10)).mean()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("capture",type=Path)
    args=ap.parse_args()
    meta=json.loads((args.capture/"result.json").read_text())
    g=json.loads((ROOT/"evidence/annular-layout.json").read_text())
    size=meta["size"]
    frames={f["tag"]:f for f in meta["frames"]}
    images={}
    for name,f in frames.items():
        raw=(args.capture/f["file"]).read_bytes()
        assert sha256(raw).hexdigest()==f["rasterSha256"]
        a=np.frombuffer(raw,dtype="<f4").reshape(3,size,size)
        assert np.isfinite(a).all() and (a>0).any()
        images[name]=a
    checks={}
    for a,b in PAIRS:
        if not {a,b}<=images.keys(): continue
        mask=np.ones((size,size),bool)
        excluded=sorted(set(frames[a]["pressure"])|set(frames[b]["pressure"]))
        prevent(mask,excluded)
        checks[a+"__"+b]={"exact_outside_union":np.array_equal(images[a][:,mask],images[b][:,mask]),
            "excluded_tiles":excluded,"same_meta":frames[a]["metaHash"]==frames[b]["metaHash"],
            "same_weights":frames[a]["weightsHash"]==frames[b]["weightsHash"],
            "whole_raster_exact":frames[a]["rasterSha256"]==frames[b]["rasterSha256"]}
    modes=["off","combined","dust-only","dust-only-repeat","combined-repeat","restore"]
    if not set(modes)<=images.keys() or meta.get("runnerComplete") is not True or meta.get("fatal"):
        print(json.dumps({"pairs":checks,"state":"incomplete","native_errors":meta["errors"],
            "runnerComplete":meta.get("runnerComplete"),"fatal":meta.get("fatal")},indent=2))
        return
    mask=np.ones((size,size),bool)
    old_mask=mask.copy()
    original={41,71,713}
    prevent(old_mask,original)
    exclude=sorted(original.union(*(set(frames[m]["pressure"]) for m in modes)))
    prevent(mask,exclude)
    r,theta,p,keep=geometry(g,mask)
    _,_,_,old_keep=geometry(g,old_mask)
    assert not np.any(keep & ~old_keep)
    if len(theta)<230:
        raise ValueError("Frozen annular support is too small")
    sectors={i:np.flatnonzero((theta*8/(2*np.pi)).astype(int)==i) for i in range(8)}
    sectors={i:indices for i,indices in sectors.items() if len(indices)>=12}
    if len(sectors)<5:
        raise ValueError("Fewer than five fixed angular sectors remain")
    ring=np.array(g["radii_eq_px"])[1:9]
    fields={}
    saved={"radius_eq_px":r}
    floors=[max(float(np.quantile(b[b>0],.5))*1e-6,1e-30) for b in images["off"]]
    for m in modes:
        for i,band in enumerate(NAMES):
            raw=map_coordinates(images[m][i],[p[:,:,1],p[:,:,0]],order=1,cval=0.).astype(float)
            log=np.log(np.maximum(raw,floors[i]))
            prof=np.median(log,axis=1)
            key=m+"_"+band
            contrasts=[contrast(prof,x,r) for x in ring]
            sectors_c={str(s):[contrast(np.median(log[:,j],axis=1),x,r) for x in ring] for s,j in sectors.items()}
            fields[key]={"ring_contrasts":contrasts,
                "off_ring_contrasts":[contrast(prof,x,r) for x in (ring[:-1]+ring[1:])/2],
                "ring_rms":float(np.sqrt(np.mean(np.square(contrasts)))),
                "negative_sector_counts":(np.array(list(sectors_c.values()))<0).sum(axis=0).tolist(),
                "per_sector":sectors_c}
            saved[key+"_profile"]=prof
            saved[key+"_highpassed"]=prof-gaussian_filter1d(prof,8.,mode="reflect")
    diffs={}
    for m in ("combined","dust-only"):
        diffs[m]={}
        for i,band in enumerate(NAMES):
            off=fields["off_"+band]
            on=fields[m+"_"+band]
            a=images["off"][i][mask].astype(float)
            b=images[m][i][mask].astype(float)
            den=(np.abs(b).sum()+np.abs(a).sum())*.5
            diffs[m][band]={"delta_rms":on["ring_rms"]-off["ring_rms"],
                "radial_contrast_change":(np.array(on["ring_contrasts"])-off["ring_contrasts"]).tolist(),
                "unmasked_raster_l1":float(np.abs(b-a).sum()/den),
                "unmasked_relative_flux":float(np.sum(b-a)/den)}
    result={"pairs":checks,"comparison_valid":all(c["exact_outside_union"] and c["same_meta"] and
         c["same_weights"] for c in checks.values()) and len(checks)==4 and not meta["errors"],
         "angular_support":{"archive":int(old_keep.sum()),"retained":int(keep.sum()),
         "identical_to_archive":np.array_equal(keep,old_keep),"sectors":{str(i):len(s) for i,s in sectors.items()}},
         "excluded_pressure_union":exclude,
         "pressure_by_arm":{
             "off":checks["off__restore"]["excluded_tiles"],
             "combined":checks["combined__combined-repeat"]["excluded_tiles"],
             "dust-only":checks["dust-only__dust-only-repeat"]["excluded_tiles"],
         },"ring_centres_eq_px":ring.tolist(),
         "profile_floors":floors,"profiles":fields,"treatment_deltas":diffs}
    np.savez(args.capture/"annular-profiles.npz",**saved)
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
