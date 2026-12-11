"""Packed camera-base source ledger and optically thin aperture approximation."""
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.special import erf

from annular import prevent, geometry, contrast
from factorial import read

ROOT=Path(".")
native=Path(sys.argv[1])
capture=json.loads((ROOT/"capture.json").read_text())
layout=json.loads((ROOT/"evidence/annular-layout.json").read_text())
prior=json.loads((ROOT/"evidence/factorial-results.json").read_text())
metadata=json.loads((native/"result.json").read_text())
assert (native/"result.json").read_bytes()==(ROOT/"evidence/native-result.json").read_bytes()
n=metadata["size"]
mask=np.ones((n,n),bool)
prevent(mask,prior["pressure_union"])
radius,theta,points,keep=geometry(layout,mask)
assert len(theta)==404
outer=layout["radii_eq_px"][7]
windows=[[-1,0,1],[-9,-8,-7,-6,-5,5,6,7,8,9]]
bands=["F814W","F657N","F555W"]
arms=["off","camera-only"]
body=[]
for tag in arms:
    raw=(ROOT/f"base-{tag}.f32").read_bytes()
    assert sha256(raw).hexdigest()==capture["arms"][tag]["baseHash"]
    body.append(np.frombuffer(raw,"<f4").reshape(-1,16))
a,b=body
words=a.view("<u4")
assert len(a)==26000 and np.array_equal(words[:,15],np.arange(200000,226000,dtype=np.uint32))
assert np.array_equal(words[:,3:],b.view("<u4")[:,3:])
assert np.all((words[:,3]>>20)&7==4)
moved=np.any(words[:,:3]!=b.view("<u4")[:,:3],axis=1)
assert moved.sum()==9258
donor=np.fromfile("donors.i16","<i2")
assert donor.shape==moved.shape and np.all(donor[moved]>=0)
tracers=capture["donors"]
host=np.array([tracers[i]["host"] if i>=0 else -1 for i in donor])
donor_radius=np.array([tracers[i]["r0Norm"] if i>=0 else -1 for i in donor])
age=(words[:,13]&65535).astype("<u2").view("<f2").astype(float)
metal=(words[:,13]>>16).astype("<u2").view("<f2").astype(float)
amp=np.logaddexp(0,a[:,12].astype(float))

rotation=np.array(capture["rotation"]).reshape(3,3)
assert np.array_equal(rotation,np.array(layout["rotation"]).reshape(3,3))
assert capture["camera"]["persp"]==0
zoom=capture["scale"]
base=capture["camera"]["baseScale256"]
xy=[(s[:,:3]-np.array(capture["origin"]))@rotation[:2].T*zoom+(n-1)/2 for s in body]
basis=rotation[:2]@np.array([layout["gals"][0]["e1"],layout["gals"][0]["e2"]]).T
disc=[(s-np.asarray(layout["screen_core"]))@np.linalg.inv(basis).T for s in xy]
rad=[np.linalg.norm(v,axis=1) for v in disc]
angle=[np.mod(np.arctan2(v[:,1],v[:,0]),2*np.pi) for v in disc]
assert np.max(np.abs(disc[0]@basis.T+layout["screen_core"]-xy[0]))<1.e-12

def spectral_flux():
    L=np.fromfile("lut.f32","<f4").astype(float)
    assert sha256(Path("lut.f32").read_bytes()).hexdigest()==capture["replayLutHash"]
    def indices(grid,values):
        i=np.searchsorted(grid,values,side="right").clip(1,len(grid)-1)-1
        w=np.clip((values-grid[i])/(grid[i+1]-grid[i]),0,1)
        return i,w
    i,v=indices(L[:5],metal)
    j,w=indices(L[5:27],age)
    table=L[44:484].reshape(5,22,4)[:,:,:3]
    vec=((1-v)*(1-w))[:,None]*table[i,j]+((1-v)*w)[:,None]*table[i,j+1]+(
       v*(1-w))[:,None]*table[i+1,j]+(v*w)[:,None]*table[i+1,j+1]
    flux=amp[:,None]*vec*(zoom/base)**2
    flux[a[:,12]<-16]=0
    return flux

flux=spectral_flux()
# Raster stage aperture has variance .13 px² and effective support 1.85 px for every q_Max.
# Use analytic erf as an approximation to WGSL's float32 polynomial.
cull=(flux.max(axis=1)/(2*np.pi*.20))>=.00015
sigma_scale=(2*.13)**-.5
apertures=[]
for loc in xy:
    ids=[]; cells=[]; fractions=[]
    visible=np.all((loc>=-3)&(loc<n+2),axis=1)
    floor=np.floor(loc).astype(int)
    for sx in (-1,0,1,2):
        for sy in (-1,0,1,2):
            x=floor[:,0]+sx
            y=floor[:,1]+sy
            dx=x-loc[:,0]
            dy=y-loc[:,1]
            use=visible&(x>=0)&(x<n)&(y>=0)&(y<n)&(dx*dx+dy*dy<=1.85**2)
            ids.extend(np.flatnonzero(use))
            cells.extend(y[use]*n+x[use])
            fractions.extend(.25*(erf((dx[use]+.5)*sigma_scale)-erf((dx[use]-.5)*sigma_scale))*
                                  (erf((dy[use]+.5)*sigma_scale)-erf((dy[use]-.5)*sigma_scale)))
    apertures.append(sparse.coo_matrix((fractions,(cells,ids)),shape=(n*n,len(a))).tocsr())
for location,aperture in zip(xy,apertures):
    fully_inside=np.all((location>=4)&(location<n-4),axis=1)
    summed=np.asarray(aperture.sum(axis=0)).ravel()[fully_inside]
    assert (summed>.998).all() and (summed<=1+1.e-10).all()

def footprint(p):
    x=np.floor(p[...,0]).astype(int); y=np.floor(p[...,1]).astype(int)
    dx=p[...,0]-x; dy=p[...,1]-y
    weights=((1-dx)*(1-dy),dx*(1-dy),(1-dx)*dy,dx*dy)
    row=np.tile(np.arange(x.size),4)
    col=np.concatenate([(y*n+x).ravel(),(y*n+x+1).ravel(),((y+1)*n+x).ravel(),((y+1)*n+x+1).ravel()])
    return sparse.coo_matrix((np.concatenate([w.ravel() for w in weights]),(row,col)),shape=(x.size,n*n)).tocsr()

foot=footprint(points)
integers=outer+np.array([j for w in windows for j in w])
lo=np.floor(integers).astype(int)-int(radius[0])
w=integers%1
sector=np.floor(theta*8/(2*np.pi)).astype(int)
sectors={"all":np.ones(len(theta),bool)}
sectors.update({str(s):sector==s for s in sorted(set(sector)) if np.sum(sector==s)>=12})

def window_rows(sector_mask, kind):
    ids=np.flatnonzero(sector_mask)
    selected=np.arange(3) if kind=="center" else np.arange(3,len(lo))
    low=(lo[selected,None]*len(theta)+ids).ravel()
    hi=low+len(theta)
    mix=np.broadcast_to(w[selected,None],(len(selected),len(ids))).ravel()
    data=np.r_[1-mix,mix]/len(low)
    return sparse.coo_matrix((data,(np.zeros(data.size,int),np.r_[low,hi])),
                 shape=(1,points.shape[0]*points.shape[1])).tocsr()@foot

def stats(fractions,reference,weights):
    old=fractions[0][:,None]*weights
    new=fractions[1][:,None]*weights
    d=new-old
    contributors=(fractions[0]+fractions[1])>0
    return {"old":old.sum(axis=0).tolist(),"new":new.sum(axis=0).tolist(),
      "delta":d.sum(axis=0).tolist(),"fraction_relative_to_legacy_all":np.divide(d.sum(axis=0),reference).tolist(),
      "gain":np.maximum(d,0).sum(axis=0).tolist(),"loss":np.minimum(d,0).sum(axis=0).tolist(),
      "old_sources":int(np.count_nonzero(fractions[0])),"new_sources":int(np.count_nonzero(fractions[1])),
      "contributing_moved_sources":int(np.count_nonzero(contributors&moved))}

groups={"moved_primary":moved&(host==0),"moved_companion":moved&(host==1),"static":~moved}
weights=np.column_stack([np.ones(len(a)),amp,flux*cull[:,None]])
spectral_weights=weights[:,2:]
scaled=(256/n)**2
native_frames={r["tag"]:r for r in metadata["frames"]}
images=[read(native,native_frames[tag],"raster",n).astype(float) for tag in arms]
maps=[(s@spectral_weights).reshape(n,n,3).transpose(2,0,1)*scaled for s in apertures]
report={"fixed_rays":len(theta),"windows":{"r":outer,"centre_offsets":windows[0],"shoulder_offsets":windows[1]},
        "weight_order":["unit","packed_luminosity",*bands],"native_lut_hash":capture["nativeLutHash"],
        "cpu_lut_hash":capture["replayLutHash"],"approx_pass_cull":int(cull.sum()),
        "donor_counts":{k:int(v.sum()) for k,v in groups.items()},"donor_assigned":int((donor>=0).sum()),"sector_windows":{}}
per_source={}
for label,pick in sectors.items():
    out={}
    for kind in ("center","shoulder"):
        detector=window_rows(pick,kind)
        fr=[(detector@s).toarray().ravel() for s in apertures]
        assert np.array_equal(fr[0][~moved],fr[1][~moved])
        ref=fr[0]@weights
        out[kind]={"all":stats(fr,ref,weights),
         "groups":{name:stats([k*group for k in fr],ref,weights) for name,group in groups.items()}}
        row={k:np.squeeze(detector@v.reshape(3,-1).T).tolist() for k,v in
             [("legacy_cpu",maps[0]),("relocated_cpu",maps[1]),("legacy_native",images[0]),("relocated_native",images[1])]}
        for i,k in enumerate(("legacy_cpu","relocated_cpu")):
            assert np.allclose(row[k],fr[i]@spectral_weights*scaled,rtol=1e-13,atol=1e-14)
        pick_rows=np.arange(3) if kind=="center" else np.arange(3,len(lo))
        chosen_r=integers[pick_rows]
        for i,native_name in enumerate(("legacy_native","relocated_native")):
            independent=[]
            for image in images[i]:
                raw=map_coordinates(image,[points[:,:,1],points[:,:,0]],order=1)
                interpolated=np.stack([np.interp(chosen_r,radius,raw[:,k]) for k in np.flatnonzero(pick)])
                independent.append(interpolated.mean())
            assert np.allclose(independent,row[native_name],rtol=1e-13,atol=1e-14)
        out[kind]["image_means"]=row
        if label=="all":
            per_source[kind]=fr
    report["sector_windows"][label]=out

def profile(image):
    return (foot@image.reshape(-1)).reshape(points.shape[:2])

native_delta=images[1]-images[0]
cpu_delta=maps[1]-maps[0]
loc=(radius>=outer-10)&(radius<=outer+10)
report["profile_comparison"]={}
for k,band in enumerate(bands):
    pa,pb=profile(native_delta[k])[loc],profile(cpu_delta[k])[loc]
    floor=max(np.median(images[0][k][images[0][k]>0])*1e-6,1e-30)
    native_c=[contrast(np.median(np.log(np.maximum(profile(m[k]),floor)),axis=1),outer,radius) for m in images]
    projection_c=[contrast(np.median(np.log(np.maximum(profile(m[k]),floor)),axis=1),outer,radius) for m in maps]
    report["profile_comparison"][band]={"sample_pearson":float(np.corrcoef(pa.ravel(),pb.ravel())[0,1]),
       "native_log_contrasts":native_c,"unattenuated_proxy_log_contrasts":projection_c}
    archived=prior["factorial"]["raster"][band]["all"]["outer_179p72"]
    assert np.allclose(native_c,[archived["legacy"],archived["camera_only"]],rtol=0,atol=1e-7)

fr0,fr1=per_source["center"]
rad_groups={}
for h in (0,1):
    for value in np.unique(donor_radius[moved&(host==h)]):
        cohort=moved&(host==h)&(donor_radius==value)
        rad_groups[f"host{h}@{value:.5f}"]={
           "count":int(cohort.sum()),"mean_source_dr_px":float(np.mean((rad[1]-rad[0])[cohort])),
           "centre":stats([r*cohort for r in per_source["center"]],fr0@weights,weights),
           "shoulder":stats([r*cohort for r in per_source["shoulder"]],per_source["shoulder"][0]@weights,weights)}
report["moved_donor_rings"]=rad_groups
report["weighted_rank"]={}
q=np.quantile(amp[moved],(.5,.9,.99))
for name,lo_q,hi_q in zip(("bottom_50","q50_90","q90_99","top_1"),[-np.inf,*q],[*q,np.inf]):
    cohort=moved&(amp>=lo_q)&(amp<hi_q)
    report["weighted_rank"][name]=stats([r*cohort for r in per_source["center"]],fr0@weights,weights)
report["geometric_band"]={}
geometry_members={}
for kind,band_membership in (("centre",[(abs(r-outer)<=1.5) for r in rad]),
                                 ("shoulders",[(abs(r-outer)>=4.5)&(abs(r-outer)<=9.5) for r in rad])):
    selected=[]
    for i in range(2):
        ray_idx=np.round(angle[i]*720/(2*np.pi)).astype(int)%720
        selected.append(band_membership[i]&keep[ray_idx]&moved)
    geometry_members[kind]=selected
    report["geometric_band"][kind]={
        "lost":int(np.count_nonzero(selected[0]&~selected[1])),"gained":int(np.count_nonzero(selected[1]&~selected[0])),
        "legacy":int(np.count_nonzero(selected[0])),"relocated":int(np.count_nonzero(selected[1])),
        "legacy_packed_luminosity":float(amp@selected[0]),"relocated_packed_luminosity":float(amp@selected[1])}
outside=[]
for i in range(2):
    outside.append(moved&~(geometry_members["centre"][i]|geometry_members["shoulders"][i]))
geometry_members["other"]=outside
report["matched_geometric_transitions"]={}
for name,origin in geometry_members.items():
    report["matched_geometric_transitions"][name]={}
    for dest,after in geometry_members.items():
        transition=origin[0]&after[1]
        report["matched_geometric_transitions"][name][dest]={
            "count":int(transition.sum()),"intrinsic_luminosity":float(amp@transition)}
report["moved_age_strata"]={}
for lo_age,hi_age in [(6.5,6.8),(6.8,7.1),(7.1,7.4),(7.4,7.7)]:
    selection=moved&(age>=lo_age)&(age<hi_age)
    report["moved_age_strata"][f"{lo_age}–{hi_age}"]=stats([r*selection for r in per_source["center"]],fr0@weights,weights)
ids=words[:,15]
indices=np.flatnonzero(moved&((sum(per_source["center"])+sum(per_source["shoulder"]))>0))
np.savetxt("contributors.csv",np.column_stack([ids[indices],donor[indices],host[indices],age[indices],amp[indices],
    rad[0][indices],rad[1][indices],angle[0][indices],angle[1][indices],flux[indices],
    *[x[indices] for k in ("center","shoulder") for x in per_source[k]]]),delimiter=",",
    header="id,donor,host,log10_age_yr,luminosity,legacy_radius,relocated_radius,legacy_angle_rad,relocated_angle_rad,F814W,F657N,F555W,legacy_center,relocated_center,legacy_shoulder,relocated_shoulder",
    comments="",fmt=["%d","%d","%d"]+["%.12g"]*13)
Path("ledger-results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
np.savez_compressed("profiles.npz",radius=radius,theta=theta,
    **{f"{mode}_{group}_{b}":np.mean(profile(m[k]),axis=1) for group,values in [("native",images),("projection",maps)]
       for mode,m in zip(arms,values) for k,b in enumerate(bands)})
