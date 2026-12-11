"""Independently decode native S6 buffers and find stable geometric ray candidates."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

root=Path(sys.argv[1])
source=json.loads((root/"result.json").read_bytes())
assert source["source"]=="37d8abbf4a1469e869b31002a9cc1ce6476d3344"
assert source["runnerComplete"] and not source.get("fatal") and not source["errors"]
shots={(x["lane"],x["index"]):x for x in source["frames"]}
assert len(shots)==36
indices=[33,34,35,36,37,38,51,52,53,54,55,56]
w,h=256,144
tiles=(w//16)*(h//16)
layouts={"splats":16,"residuals":16,"weights":1,"bounds":4,"projected":20}
CLASS={0:"diffuse_stellar",1:"fractal_dust",2:"hii_nebula",3:"cluster",4:"point",5:"agn_outflow"}

def read(f,k):
    r=f["payload"][k]
    data=(root/r["file"]).read_bytes()
    assert len(data)==r["bytes"] and sha256(data).hexdigest()==r["sha256"]
    return np.frombuffer(data,"<u4")

def frame(lane,i):
    f=shots[lane,i]
    # Raw wide buffer from this accepted source. Post-sort cap is not packed.
    counts=read(f,"counts").reshape(tiles,2)
    m,s=counts.T
    reserved=np.minimum(s,640)
    mkeep=np.minimum(m,4096-reserved)
    allocated=mkeep+np.minimum(s,np.minimum(4096-mkeep,640))
    caps,cursor,offsets=[read(f,k) for k in ("retained","cursors","offsets")]
    np.testing.assert_array_equal(offsets,np.r_[0,np.cumsum(allocated)[:-1]])
    np.testing.assert_array_equal(caps,np.minimum(allocated,cursor))
    pressure=np.flatnonzero(cursor>allocated)
    np.testing.assert_equal(pressure.tolist(),f["pressure"])
    no_quota=(counts.sum(axis=1)==caps)&(caps==cursor)
    ids=read(f,"slot-ids")
    data={k:read(f,k).reshape(len(ids),n) for k,n in layouts.items()}
    words=read(f,"sorted").reshape(-1,2)
    assert len(words)==int(caps.sum())
    starts=np.r_[0,np.cumsum(caps)]
    lists=[words[a:b] for a,b in zip(starts[:-1],starts[1:])]
    depths=np.full(f["activeSlots"],-1,dtype=int)
    depths[words[:,1]]=words[:,0]
    assert np.all(words[:,0]==depths[words[:,1]])  # same primitive has one encoded depth across tiles
    gpu=read(f,"gpu-obs")
    lut=read(f,"gpu-lut")
    np.testing.assert_array_equal(gpu,read(f,"host-obs"))
    np.testing.assert_array_equal(lut,read(f,"host-lut"))
    u=gpu.view("<f4")
    assert u[48]>0.5 and gpu[62]==2
    projection=data["projected"].view("<f4")
    kappa=(data["projected"][:,7]&65535).astype("<u2").view("<f2").astype(float)
    detail=(data["projected"][:,7]>>16).astype("<u2").view("<f2").astype(float)
    arch=(data["projected"][:,19]&7)
    np.testing.assert_array_equal(arch,(data["splats"][:,3]>>20)&7)
    opacity=(kappa>0)&np.isfinite(kappa)&np.isin(arch,[0,1,2,5])
    pure=opacity&np.all(projection[:,16:19]==0,axis=1)
    point=(arch==4)&(data["projected"][:,11]==0)&np.any(projection[:,16:19]>0,axis=1)
    smooth=pure&(arch==0)&(detail<=1.2)
    return dict(f=f,counts=counts,caps=caps,cursor=cursor,offsets=offsets,pressure=pressure,no_quota=no_quota,
       ids=ids,data=data,lists=lists,depths=depths,gpu=gpu,lut=lut,p=projection,k=kappa,d=detail,arch=arch,
       opacity=opacity,point=point,pure=pure,smooth=smooth,u=u,
       transmission=read(f,"transmission").reshape(h,w,4),foreground=read(f,"foreground").reshape(h,w,4),
       scene=read(f,"scene").reshape(3,h,w))

def verify_matching(a,b):
    for k in ("gpu","lut","counts","caps","cursor","offsets"):
        np.testing.assert_array_equal(a[k],b[k])
    keep=np.full(tiles,True)
    keep[np.union1d(a["pressure"],b["pressure"])]=False
    pixels=keep.reshape(h//16,w//16).repeat(16,axis=0).repeat(16,axis=1)
    for k in ("foreground","transmission"):
        np.testing.assert_array_equal(a[k][pixels],b[k][pixels])
    np.testing.assert_array_equal(a["scene"][:,pixels],b["scene"][:,pixels])
    ids=set()
    for t in np.flatnonzero(keep):
        np.testing.assert_array_equal(a["lists"][t],b["lists"][t])
        ids.update(a["lists"][t][:,1].tolist())
    lookup=[np.searchsorted(arm["ids"],sorted(ids)) for arm in (a,b)]
    for k in layouts:
        np.testing.assert_array_equal(a["data"][k][lookup[0]],b["data"][k][lookup[1]])
    return {"unmasked_pixels":int(pixels.sum()),"unmasked_tiles":int(keep.sum()),
            "stable_slots":len(ids),"pressure":np.flatnonzero(~keep).tolist(),
            "quota_clean_tiles":int((a["no_quota"]&b["no_quota"]&keep).sum())}

f={}
mirrors={}
classification={}
for i in indices[:6]:
    j=89-i
    f[i]=frame("observer",i)
    mirror=frame("observer",j)
    original_repeat=frame("observer-repeat",i)
    mirror_repeat=frame("observer-repeat",j)
    mirrors[f"{i}/{j}"]={"mirror":verify_matching(f[i],mirror),
        "repeat":verify_matching(f[i],original_repeat),"mirror_repeat":verify_matching(mirror,mirror_repeat)}
    stays=set()
    for t,rows in enumerate(f[i]["lists"]):
        if f[i]["no_quota"][t]:
            stays.update(rows[:,1].tolist())
    q=np.searchsorted(f[i]["ids"],sorted(stays))
    selection=f[i]
    def by_type(mask,slots=q):
        a,c=np.unique(selection["arch"][slots][mask[slots]],return_counts=True)
        return {CLASS.get(int(k),str(k)):int(n) for k,n in zip(a,c)}
    classification[str(i)]={"unique_quota_clean_slots":len(q),"shade_capable_opacity":by_type(selection["opacity"]),
       "nonemitting_opacity":by_type(selection["pure"]),"smooth_nonemitting_opacity":by_type(selection["smooth"])}
    nonpressured=set(range(tiles))-set(selection["pressure"].tolist())
    co_point=set()
    co_cloud=set()
    co_count=0
    for t in sorted(nonpressured):
        members=selection["lists"][t][:,1]
        k=np.searchsorted(selection["ids"],members)
        if selection["point"][k].any() and selection["opacity"][k].any():
            co_count+=1
            co_point.update(members[selection["point"][k]].tolist())
            co_cloud.update(members[selection["opacity"][k]].tolist())
    cq=np.searchsorted(selection["ids"],sorted(co_cloud))
    classification[str(i)]["corrected_original_co_residency_scope"]={
        "tiles":co_count,"point_slots":len(co_point),"opacity_slots":len(co_cloud),
        "all_types":by_type(selection["opacity"],cq),"nonemitting_types":by_type(selection["pure"],cq),
        "smooth_nonemitting_types":by_type(selection["smooth"],cq)}

def observations(frame,point_index):
    loc=frame["p"][point_index]
    px,py=np.floor(loc[:2]).astype(int)
    if not (0<=px<w and 0<=py<h):return None
    tile=(py//16)*(w//16)+px//16
    if not frame["no_quota"][tile]:return None
    rows=frame["lists"][tile]
    pslot=frame["ids"][point_index]
    if pslot not in rows[:,1]:return None
    q2d=(((px+.5-loc[0])**2+(py+.5-loc[1])**2)*loc[2]).item()
    if not q2d<min(1.0,loc[3]-.2):return None
    T=frame["transmission"][py,px,:3].view("<f4").astype(float)
    if not max(T)>.002: return None  # Stock monotone path cannot have hit 0.0015 early stop.
    rotation=frame["u"][[0,1,2,4,5,6,8,9,10]].reshape(3,3).astype(float)
    ref=frame["u"][[15,19,23]].astype(float)
    p=frame["data"]["splats"][point_index,:3].view("<f4").astype(float)
    off=frame["data"]["residuals"][point_index,:3].view("<f4").astype(float)
    p_depth=-(rotation@(p+off-ref))[2]
    d=np.array([(px+.5-frame["u"][3])/frame["u"][49],(py+.5-frame["u"][7])/frame["u"][49],-1.])
    ci=np.searchsorted(frame["ids"],rows[:,1])
    ci=ci[frame["pure"][ci]]
    proj=frame["p"][ci]
    projector=proj[:,[4,5,6,8,9,10,12,13,14]].astype(float).reshape(-1,3,3)
    xo=-np.einsum("nij,nj->ni",projector,proj[:,:3])
    dd=projector@d
    D=np.linalg.norm(dd,axis=1)
    t=-np.sum(xo*dd,axis=1)/D**2
    q=np.sum((xo+t[:,None]*dd)**2,axis=1)
    z=(p_depth-t)*D
    near=max(.001,frame["u"][50])
    front=ndtr((t-near)*D)
    bits=frame["data"]["projected"][ci]
    left=(bits[:,11]&65535).astype(int)-16384
    right=(bits[:,11]>>16).astype(int)-16384
    low=(bits[:,19]>>3)&1023
    high=(bits[:,19]>>13)&1023
    accepts=(left<=px)&(px<=right)&(low<=py//4)&(py//4<=high)
    # Requirements deliberately avoid borderline near-plane/taper/precision classifications.
    good=accepts&(q<np.minimum(4.,proj[:,3]-.2))&(front>.999)&(abs(z)<3.)
    # Model-independent pre-texture carrier prefactor includes stock taper.
    u=np.clip((q-proj[:,3])/(proj[:,3]*.74-proj[:,3]),0,1)
    tau=frame["k"][ci]*front*np.linalg.norm(d)/D*np.exp(-.5*q)*u*u*(3-2*u)
    good&=tau>5.e-4
    records={int(frame["ids"][ci[k]]):dict(k=int(ci[k]),q=float(q[k]),qmax=float(proj[k,3]),
        cloud_depth=float(t[k]),sigma_to_point=float(z[k]),front_fraction=float(front[k]),
        no_texture_tau_prefactor=float(tau[k]),cloud_depth_key=int(frame["depths"][frame["ids"][ci[k]]]))
        for k in np.flatnonzero(good)}
    return dict(point_index=point_index,point_slot=int(pslot),point_depth=float(p_depth),point_q2d=float(q2d),
       point_depth_key=int(frame["depths"][pslot]),pixel=[int(px),int(py)],tile=int(tile),
       transmission=T.tolist(),direction_view=d.tolist(),clouds=records)

def pack_same(a,b,i,j):
    return all(np.array_equal(a["data"][k][i],b["data"][k][j]) for k in ("splats","residuals","weights"))

# Register first the fixed adjacent frame pairs relative to the retained S6 window.
# Select by class/strict state match and lexicographic slots, independent of rendered flux or treatment.
candidates={}
for left in range(33,38):
    right=left+1
    a,b=f[left],f[right]
    p1=a["f"]["macroCount"]+a["f"]["childCapacity"]
    p2=p1+a["f"]["baseCount"]
    assert (p1,p2)==(b["f"]["macroCount"]+b["f"]["childCapacity"], b["f"]["macroCount"]+b["f"]["childCapacity"]+b["f"]["baseCount"])
    points=np.intersect1d(a["ids"][a["point"]],b["ids"][b["point"]])
    points=points[(points>=p1)&(points<p2)]
    pairs={"cross_smooth":[],"cross_textured":[],"foreground_textured":[]}
    for point in points:
        i,j=int(np.searchsorted(a["ids"],point)),int(np.searchsorted(b["ids"],point))
        if not pack_same(a,b,i,j):continue
        aa,bb=observations(a,i),observations(b,j)
        if not aa or not bb:continue
        for cloud_slot in sorted(set(aa["clouds"])&set(bb["clouds"])):
            ca,cb=aa["clouds"][cloud_slot],bb["clouds"][cloud_slot]
            if not pack_same(a,b,ca["k"],cb["k"]):continue
            cls=int(a["arch"][ca["k"]])
            assert cls==b["arch"][cb["k"]]
            stock_a=ca["cloud_depth_key"]<aa["point_depth_key"]
            stock_b=cb["cloud_depth_key"]<bb["point_depth_key"]
            depth_a=ca["sigma_to_point"]
            depth_b=cb["sigma_to_point"]
            if stock_a!=stock_b and depth_a*depth_b<0 and min(abs(depth_a),abs(depth_b))>.04:
                key="cross_smooth" if a["smooth"][ca["k"]] and b["smooth"][cb["k"]] else "cross_textured"
            elif stock_a and stock_b and depth_a>.04 and depth_b>.04 and cls==1:
                key="foreground_textured"
            else:continue
            pairs[key].append({
              "point_slot":int(point),"point_id":int(a["data"]["splats"][i,15]),
              "cloud_slot":cloud_slot,"cloud_id":int(a["data"]["splats"][ca["k"],15]),
              "cloud_archetype":CLASS.get(cls,str(cls)),"state": [
                {**{k:v for k,v in e.items() if k!="clouds"},
                 "cloud":c,"cloud_before_point_in_sorted_order":s,"kappa":float(state["k"][c["k"]]),
                 "micro_detail":float(state["d"][c["k"]]),"frame":k}
                for e,c,s,state,k in ((aa,ca,stock_a,a,left),(bb,cb,stock_b,b,right))]})
    candidates[f"{left}–{right}"]={k:{"count":len(v),"lexicographic_first":v[0] if v else None}for k,v in pairs.items()}

selected=candidates["33–34"]["foreground_textured"]["lexicographic_first"]
assert selected is not None
hold=[]
for row in selected["state"]:
    k=row["frame"]
    d=f[k]
    t=row["tile"]
    p=row["point_slot"]
    c=selected["cloud_slot"]
    li=d["lists"][t][:,1].tolist()
    pa=d["p"][row["point_index"]]
    point_response=(0.88*1.50*np.exp(-.75*row["point_q2d"])+.12*.36*np.exp(-.18*row["point_q2d"]))
    cutoff_margin=max(row["transmission"])*row["cloud"]["no_texture_tau_prefactor"]/(3.5e-4)
    assert cutoff_margin>5 and d["no_quota"][t] and li.index(c)<li.index(p)
    px,py=row["pixel"]
    hold.append({"frame":k,"mirror":89-k,"tile_raw_demand":d["counts"][t].tolist(),
      "tile_retained":int(d["caps"][t]),"tile_cursor":int(d["cursor"][t]),
      "cloud_rank_zero_based":li.index(c),"point_rank_zero_based":li.index(p),
      "cloud_cutoff_margin_using_end_transmission_lower_bound":float(cutoff_margin),
      "cloud_v_tau_lower_bound_from_texture_clamp":row["cloud"]["no_texture_tau_prefactor"]*.02,
      "point_positive_rgb_lower_bound_using_end_transmission":[float(v) for v in pa[16:19]*point_response*row["transmission"]],
      "pixel_native_foreground_rgba":d["foreground"][py,px].view("<f4").tolist(),
      "point_words":{key:d["data"][key][row["point_index"]].tolist() for key in layouts},
      "absorber_words":{key:d["data"][key][row["cloud"]["k"]].tolist() for key in layouts}})
report={"selected_textured_foreground_witness":selected,"selected_additional_bounds":hold,
    "native_manifest_sha256":sha256((root/"result.json").read_bytes()).hexdigest(),
    "mirror_custody":mirrors,"corrected_classification":classification,"stationary_slot_candidates":candidates,
    "method":"Decoded kappa/detail as lower/upper binary16 of projected word 7; cluster and point tau branches vanish. No material modulation or deposited flux is inferred."}
Path(sys.argv[2]).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
